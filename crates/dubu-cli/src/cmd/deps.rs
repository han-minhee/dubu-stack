//! Managed runtime dependency CLI (`dubu deps`).

use std::path::Path;

use anyhow::{Result, bail};
use dubu_npu::npu::{
    DepCheck, DepStatus, DependencyKind, StackDepCleanReport, StackDepPlanReport,
    StackDepVerifyEntry, StackDepVerifyReport, StackDependencyReport, StackDepsOptions,
    StackRuntimeArtifact, clean_stack_deps, install_stack_deps, load_stack_artifacts,
    verify_stack_deps,
};
use serde::Serialize;

use crate::args::DepsAction;
use crate::cmd::info::profile_config;
use crate::output;

#[derive(Serialize)]
struct DepsStatusDoc {
    runtime_root: std::path::PathBuf,
    os: String,
    arch: String,
    auto_deps_enabled: bool,
    report: StackDependencyReport,
    managed_artifacts: StackDepVerifyReport,
}

#[derive(Serialize)]
struct DepsListDoc<'a> {
    os: &'static str,
    arch: &'static str,
    all_platforms: bool,
    artifacts: Vec<DepsListRow<'a>>,
}

#[derive(Serialize)]
struct DepsListRow<'a> {
    name: &'a str,
    kind: DependencyKind,
    os: &'a str,
    arch: &'a str,
    subdir: &'a str,
    marker_file: &'a str,
    license: &'a str,
    sha256: &'a str,
    installed: bool,
}

pub(crate) fn parse_target_filter(raw: &str) -> Result<Option<DependencyKind>> {
    DependencyKind::parse_filter(raw).map_err(|e| anyhow::anyhow!("{e}"))
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", b / GIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", b / MIB)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn dep_status_badge(status: DepStatus) -> String {
    match status {
        DepStatus::Ok => output::status_badge(output::BadgeLevel::Ok, "ok"),
        DepStatus::Warn => output::status_badge(output::BadgeLevel::Warn, "warn"),
        DepStatus::Missing => output::status_badge(output::BadgeLevel::Muted, "missing"),
    }
}

fn action_status_badge(status: &str) -> String {
    match status {
        "installed" | "ok" | "already_installed" => {
            output::status_badge(output::BadgeLevel::Ok, status)
        }
        "install" | "skipped" => output::status_badge(output::BadgeLevel::Warn, status),
        "failed" => output::status_badge(output::BadgeLevel::Error, status),
        other => other.to_owned(),
    }
}

pub(crate) fn render_plan_report(
    rep: &StackDepPlanReport,
    json: bool,
    max_width: usize,
) -> Result<String> {
    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(rep)?));
    }
    let mode = if rep.dry_run {
        "plan (dry-run)"
    } else {
        "apply"
    };
    let mut out = format!(
        "{}\n  {}  {}\n",
        output::bold(&format!("Runtime dependencies — {mode}")),
        output::dim("root"),
        rep.runtime_root.display()
    );
    if rep.actions.is_empty() {
        out.push_str("\nNo matching runtime artifacts for this platform and filter.\n");
    } else {
        let cols = [
            output::TableColumn::new("KIND", |a: &dubu_npu::npu::StackDepAction| {
                a.kind.as_str().to_owned()
            }),
            output::TableColumn::new("ARTIFACT", |a: &dubu_npu::npu::StackDepAction| {
                a.artifact.clone()
            }),
            output::TableColumn::new("STATUS", |a: &dubu_npu::npu::StackDepAction| {
                action_status_badge(&a.status)
            }),
            output::TableColumn::new("DETAIL", |a: &dubu_npu::npu::StackDepAction| {
                a.detail.clone()
            }),
        ];
        out.push('\n');
        out.push_str(&output::render_table(&rep.actions, &cols, max_width));
    }
    for w in &rep.warnings {
        out.push_str(&format!(
            "  {} {w}\n",
            output::status_badge(output::BadgeLevel::Warn, "[warn]")
        ));
    }
    Ok(out)
}

pub(crate) fn render_verify_report(
    rep: &StackDepVerifyReport,
    json: bool,
    max_width: usize,
) -> Result<String> {
    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(rep)?));
    }
    let verdict = if rep.ok {
        output::status_badge(output::BadgeLevel::Ok, "ok")
    } else {
        output::status_badge(output::BadgeLevel::Error, "mismatch")
    };
    let mut out = format!(
        "{}\n  {}  {}\n  {}  {verdict}\n",
        output::bold("Managed runtime verification"),
        output::dim("root"),
        rep.runtime_root.display(),
        output::dim("result"),
    );
    if rep.entries.is_empty() {
        out.push_str("\nNo platform-matching managed runtime artifacts defined.\n");
        return Ok(out);
    }
    let cols = [
        output::TableColumn::new("KIND", |e: &StackDepVerifyEntry| e.kind.as_str().to_owned()),
        output::TableColumn::new("ARTIFACT", |e: &StackDepVerifyEntry| e.artifact.clone()),
        output::TableColumn::new("STATUS", |e: &StackDepVerifyEntry| {
            dep_status_badge(e.status)
        }),
        output::TableColumn::new("DETAIL", |e: &StackDepVerifyEntry| e.detail.clone()),
    ];
    out.push('\n');
    out.push_str(&output::render_table(&rep.entries, &cols, max_width));
    Ok(out)
}

pub(crate) fn render_clean_report(rep: &StackDepCleanReport, json: bool) -> Result<String> {
    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(rep)?));
    }
    let verb = if rep.dry_run {
        "Would remove"
    } else {
        "Removed"
    };
    let mut out = output::render_section(
        "Runtime dependency cleanup",
        &[
            ("Root", rep.runtime_root.display().to_string()),
            ("Managed size", format_bytes(rep.managed_bytes)),
            (
                verb,
                format!(
                    "{} temp item(s) ({})",
                    rep.removed.len(),
                    format_bytes(rep.reclaimed_bytes)
                ),
            ),
        ],
    );
    for p in &rep.removed {
        out.push_str(&format!("  {}\n", p.display()));
    }
    Ok(out)
}

fn render_status_report(
    report: &StackDependencyReport,
    managed: &StackDepVerifyReport,
    json: bool,
    max_width: usize,
) -> Result<String> {
    if json {
        let doc = DepsStatusDoc {
            runtime_root: report.managed_runtime_root.clone(),
            os: report.os.clone(),
            arch: report.arch.clone(),
            auto_deps_enabled: report.auto_deps_enabled,
            report: report.clone(),
            managed_artifacts: managed.clone(),
        };
        return Ok(format!("{}\n", serde_json::to_string_pretty(&doc)?));
    }
    let mut out = output::render_section(
        "Stack Dependencies",
        &[
            ("Platform", format!("{} / {}", report.os, report.arch)),
            (
                "Runtime root",
                report.managed_runtime_root.display().to_string(),
            ),
            (
                "Auto-deps",
                if report.auto_deps_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
                .to_owned(),
            ),
        ],
    );
    let mut checks: Vec<(&'static str, &DepCheck)> = Vec::new();
    for c in &report.gpu_checks {
        checks.push(("gpu", c));
    }
    for c in &report.host_checks {
        checks.push(("host", c));
    }
    for c in &report.npu.checks {
        checks.push(("npu", c));
    }
    for c in &report.media_checks {
        checks.push(("media", c));
    }
    if !checks.is_empty() {
        out.push('\n');
        let cols = [
            output::TableColumn::new("GROUP", |(g, _): &(&'static str, &DepCheck)| {
                (*g).to_owned()
            }),
            output::TableColumn::new("CHECK", |(_, c): &(&'static str, &DepCheck)| c.name.clone()),
            output::TableColumn::new("STATUS", |(_, c): &(&'static str, &DepCheck)| {
                dep_status_badge(c.status)
            }),
            output::TableColumn::new("DETAIL", |(_, c): &(&'static str, &DepCheck)| {
                match &c.hint {
                    Some(h) if c.status != DepStatus::Ok => format!("{} — {h}", c.detail),
                    _ => c.detail.clone(),
                }
            }),
        ];
        out.push_str(&output::bold("Probed Checks\n"));
        out.push_str(&output::render_table(&checks, &cols, max_width));
    }
    if !managed.entries.is_empty() {
        out.push('\n');
        let cols = [
            output::TableColumn::new("KIND", |e: &StackDepVerifyEntry| e.kind.as_str().to_owned()),
            output::TableColumn::new("ARTIFACT", |e: &StackDepVerifyEntry| e.artifact.clone()),
            output::TableColumn::new("STATUS", |e: &StackDepVerifyEntry| {
                dep_status_badge(e.status)
            }),
            output::TableColumn::new("MARKER", |e: &StackDepVerifyEntry| e.marker_file.clone()),
        ];
        out.push_str(&output::bold("Managed Artifacts\n"));
        out.push_str(&output::render_table(&managed.entries, &cols, max_width));
    }
    out.push_str(&format!(
        "\n{}\n",
        output::dim(
            "Install verified runtimes with `dubu deps install [all|npu|dxc|rdma]` or check integrity with `dubu deps verify`."
        )
    ));
    Ok(out)
}

fn render_list_report(
    artifacts: &[StackRuntimeArtifact],
    runtime_root: &Path,
    all_platforms: bool,
    json: bool,
    max_width: usize,
) -> Result<String> {
    let rows: Vec<DepsListRow<'_>> = artifacts
        .iter()
        .filter(|a| {
            all_platforms || (a.os == std::env::consts::OS && a.arch == std::env::consts::ARCH)
        })
        .map(|a| DepsListRow {
            name: &a.name,
            kind: a.kind,
            os: &a.os,
            arch: &a.arch,
            subdir: &a.subdir,
            marker_file: &a.marker_file,
            license: &a.license,
            sha256: &a.sha256,
            installed: runtime_root.join(&a.subdir).join(&a.marker_file).is_file(),
        })
        .collect();
    if json {
        let doc = DepsListDoc {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            all_platforms,
            artifacts: rows,
        };
        return Ok(format!("{}\n", serde_json::to_string_pretty(&doc)?));
    }
    if rows.is_empty() {
        return Ok("No matching runtime artifacts.\n".to_owned());
    }
    let cols = [
        output::TableColumn::new("KIND", |r: &DepsListRow<'_>| r.kind.as_str().to_owned()),
        output::TableColumn::new("ARTIFACT", |r: &DepsListRow<'_>| r.name.to_owned()),
        output::TableColumn::new("PLATFORM", |r: &DepsListRow<'_>| {
            format!("{}/{}", r.os, r.arch)
        }),
        output::TableColumn::new("STATE", |r: &DepsListRow<'_>| {
            if r.installed {
                output::status_badge(output::BadgeLevel::Ok, "installed")
            } else {
                output::status_badge(output::BadgeLevel::Muted, "available")
            }
        }),
        output::TableColumn::new("LICENSE", |r: &DepsListRow<'_>| r.license.to_owned()),
        output::TableColumn::new("SHA256", |r: &DepsListRow<'_>| {
            let short = r.sha256.get(..12).unwrap_or(r.sha256);
            format!("{short}..")
        }),
    ];
    let mut out = format!("{} ({})\n", output::bold("Runtime artifacts"), rows.len());
    out.push_str(&output::render_table(&rows, &cols, max_width));
    Ok(out)
}

pub(crate) fn cmd_deps(
    action: Option<DepsAction>,
    config_path: Option<&Path>,
    sets: &[String],
    json: bool,
) -> Result<()> {
    let width = output::terminal_width();
    match action.unwrap_or(DepsAction::Status { manifest: None }) {
        DepsAction::Status { manifest } => {
            let media_enabled = profile_config(config_path, sets)
                .map(|c| c.media.enabled)
                .unwrap_or(false);
            let report = dubu_npu::npu::check_stack_dependencies(media_enabled);
            let managed =
                verify_stack_deps(manifest.as_deref()).map_err(|e| anyhow::anyhow!("{e}"))?;
            print!("{}", render_status_report(&report, &managed, json, width)?);
            Ok(())
        }
        DepsAction::List { manifest, all } => {
            let arts =
                load_stack_artifacts(manifest.as_deref()).map_err(|e| anyhow::anyhow!("{e}"))?;
            let root = dubu_npu::npu::managed_npu_runtime_root();
            print!("{}", render_list_report(&arts, &root, all, json, width)?);
            Ok(())
        }
        DepsAction::Install {
            target,
            dry_run,
            force,
            mirror,
            manifest,
        } => {
            let filter = parse_target_filter(&target)?;
            let opts = StackDepsOptions {
                filter,
                vendor: None,
                force,
                dry_run,
                mirror_base_url: mirror,
                manifest_path: manifest,
            };
            let rep = install_stack_deps(&opts).map_err(|e| anyhow::anyhow!("{e}"))?;
            print!("{}", render_plan_report(&rep, json, width)?);
            let failed = rep.actions.iter().filter(|a| a.status == "failed").count();
            if !rep.dry_run && failed > 0 {
                bail!("{failed} dependency install action(s) failed");
            }
            Ok(())
        }
        DepsAction::Verify { manifest } => {
            let rep = verify_stack_deps(manifest.as_deref()).map_err(|e| anyhow::anyhow!("{e}"))?;
            print!("{}", render_verify_report(&rep, json, width)?);
            if !rep.ok {
                bail!(
                    "dependency verification failed: one or more installed artifacts do not match the pinned SHA-256 manifest"
                );
            }
            Ok(())
        }
        DepsAction::Clean { dry_run } => {
            let rep = clean_stack_deps(dry_run).map_err(|e| anyhow::anyhow!("{e}"))?;
            print!("{}", render_clean_report(&rep, json)?);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_npu::npu::{StackDepAction, StackDepVerifyEntry};
    use std::path::PathBuf;

    #[test]
    fn parse_target_filter_accepts_known_and_rejects_unknown() {
        assert_eq!(parse_target_filter("all").unwrap(), None);
        assert_eq!(
            parse_target_filter("npu").unwrap(),
            Some(DependencyKind::Npu)
        );
        assert_eq!(
            parse_target_filter("dxc").unwrap(),
            Some(DependencyKind::Dxc)
        );
        assert_eq!(
            parse_target_filter("rdma").unwrap(),
            Some(DependencyKind::Rdma)
        );
        assert!(parse_target_filter("bogus").is_err());
    }

    #[test]
    fn plan_and_verify_render_table_and_single_doc_json() -> Result<()> {
        let plan = StackDepPlanReport {
            runtime_root: PathBuf::from("/tmp/dubu-rt"),
            dry_run: true,
            actions: vec![StackDepAction {
                kind: DependencyKind::Dxc,
                vendor: "none".to_owned(),
                artifact: "dxc-1.10.2611-win-x64".to_owned(),
                target_dir: PathBuf::from("/tmp/dubu-rt/dxc"),
                status: "install".to_owned(),
                detail: "https://example.invalid/dxc.zip (NCSA/Apache-2.0)".to_owned(),
            }],
            warnings: vec!["run elevated ndprov_install.exe".to_owned()],
        };
        let table = output::strip_ansi(&render_plan_report(&plan, false, 160)?);
        assert!(table.contains("dxc-1.10.2611-win-x64"));
        assert!(table.contains("run elevated ndprov_install.exe"));
        let parsed: serde_json::Value =
            serde_json::from_str(&render_plan_report(&plan, true, 160)?)?;
        assert_eq!(parsed["dry_run"], true);
        assert_eq!(parsed["actions"][0]["kind"], "dxc");

        let verify = StackDepVerifyReport {
            runtime_root: PathBuf::from("/tmp/dubu-rt"),
            ok: false,
            entries: vec![StackDepVerifyEntry {
                kind: DependencyKind::Rdma,
                artifact: "windows-usb4-rdma-0.1.1-win-x64".to_owned(),
                target_dir: PathBuf::from("/tmp/dubu-rt/rdma"),
                marker_file: "ndprov.dll".to_owned(),
                status: DepStatus::Warn,
                detail: "SHA-256 mismatch".to_owned(),
            }],
        };
        let vtable = output::strip_ansi(&render_verify_report(&verify, false, 160)?);
        assert!(vtable.contains("mismatch"));
        assert!(vtable.contains("windows-usb4-rdma-0.1.1-win-x64"));
        let vjson: serde_json::Value =
            serde_json::from_str(&render_verify_report(&verify, true, 160)?)?;
        assert_eq!(vjson["ok"], false);
        assert_eq!(vjson["entries"][0]["status"], "warn");

        let clean = StackDepCleanReport {
            runtime_root: PathBuf::from("/tmp/dubu-rt"),
            dry_run: true,
            removed: vec![PathBuf::from("/tmp/dubu-rt/dxc/foo.part")],
            reclaimed_bytes: 2048,
            managed_bytes: 1024 * 1024 * 10,
        };
        let ctable = output::strip_ansi(&render_clean_report(&clean, false)?);
        assert!(ctable.contains("2.0 KiB"));
        assert!(ctable.contains("foo.part"));
        let cjson: serde_json::Value = serde_json::from_str(&render_clean_report(&clean, true)?)?;
        assert_eq!(cjson["reclaimed_bytes"], 2048);
        Ok(())
    }
}
