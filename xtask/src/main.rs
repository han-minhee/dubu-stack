mod release;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::Value;

const GPU_CRATES: &[&str] = &[
    "dubu-kernels",
    "dubu-dist",
    "dubu-kv",
    "dubu-npu",
    "dubu-models",
    "dubu-engine",
    "dubu-bench",
    "dubu-quant",
    "dubu",
];

#[derive(Parser)]
#[command(
    name = "xtask",
    about = "Cross-platform workspace checks, packaging, and CI runner for dubu-stack"
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run fmt, clippy, fast tests, catalog check, and release metadata verification
    Check {
        /// Use the hardware-independent test allowlist for local development.
        #[arg(long)]
        host_only: bool,
    },
    /// Run workspace tests by tier
    Test {
        #[arg(long, value_enum, default_value_t = TestTier::Fast)]
        tier: TestTier,
        #[arg(short = 'p', long)]
        package: Option<String>,
    },
    /// Run verification tasks (crates, compose, site, release)
    Verify {
        #[command(subcommand)]
        target: VerifyTarget,
    },
    /// Run the full local CI matrix (check + verify crates/compose/site)
    Ci {
        #[arg(long, default_value_t = false)]
        allow_dirty: bool,
    },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum TestTier {
    /// Allowlisted tests with no accelerator discovery.
    Host,
    Fast,
    Gpu,
    Full,
}

#[derive(Subcommand)]
enum VerifyTarget {
    /// Dry-run publish and verify packaged .crate archives
    Crates {
        #[arg(long, default_value_t = false)]
        allow_dirty: bool,
    },
    /// Validate Docker Compose configs and SELinux overlays
    Compose,
    /// Build and verify the Astro documentation site
    Site,
    /// Verify a signed Linux container release image
    Release { runtime_ref: String },
}

fn repo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn run_cmd(mut cmd: Command, desc: &str) -> Result<()> {
    eprintln!("==> {desc}");
    let status = cmd
        .status()
        .with_context(|| format!("failed to run {desc}"))?;
    ensure!(status.success(), "{desc} failed with exit code {status}");
    Ok(())
}

fn run_cargo(root: &Path, args: &[&str], desc: &str) -> Result<()> {
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root).args(args);
    run_cmd(cmd, desc)
}

fn git_output(root: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .with_context(|| format!("git {}", args.join(" ")))?;
    ensure!(out.status.success(), "git {} failed", args.join(" "));
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn cmd_test(root: &Path, tier: TestTier, package: Option<&str>) -> Result<()> {
    if let Some(pkg) = package {
        ensure!(
            !matches!(tier, TestTier::Host),
            "host suite does not accept package overrides"
        );
        return run_cargo(
            root,
            &["test", "--locked", "-p", pkg],
            &format!("cargo test -p {pkg}"),
        );
    }
    match tier {
        TestTier::Host => {
            for args in [
                &["-p", "dubu-core", "--lib"][..],
                &["-p", "dubu-tokenizer", "--lib"][..],
                &[
                    "-p",
                    "dubu-catalog",
                    "--lib",
                    "--",
                    "hub::tests::",
                    "setup::tests::",
                ][..],
                &["-p", "dubu-catalog", "--test", "catalog_ops_tests"][..],
                &[
                    "-p",
                    "dubu-cli",
                    "--bin",
                    "dubu",
                    "--",
                    "launch_tests::",
                    "onboarding::tests::",
                    "server_client::tests::",
                    "tui::",
                ],
                &[
                    "-p",
                    "dubu-server",
                    "--lib",
                    "--",
                    "gateway::tests::",
                    "supervisor::distributed_appliance",
                ],
                &[
                    "-p",
                    "dubu-server",
                    "--test",
                    "media_media_tests",
                    "--test",
                    "media_stress_chaos",
                ],
            ] {
                let mut cmd = vec!["test", "--locked"];
                cmd.extend_from_slice(args);
                run_cargo(root, &cmd, "host-only tests")?;
            }
            Ok(())
        }
        TestTier::Fast => {
            for pkg in [
                "dubu-core",
                "dubu-tokenizer",
                "dubu-catalog",
                "dubu-server",
                "dubu-cli",
                "xtask",
            ] {
                run_cargo(
                    root,
                    &["test", "--locked", "-p", pkg],
                    &format!("{pkg} host tests"),
                )?;
            }
            run_cargo(
                root,
                &[
                    "test",
                    "--locked",
                    "-p",
                    "dubu-bench",
                    "--test",
                    "bench_pipeline_tests",
                    "--test",
                    "host_safety_invariants",
                    "--test",
                    "parity_invariants",
                ],
                "dubu-bench host tests",
            )?;
            run_cargo(
                root,
                &["test", "--locked", "-p", "dubu", "--doc"],
                "runtime documentation tests",
            )
        }
        TestTier::Gpu => {
            let mut args = vec!["test", "--locked"];
            for gpu_crate in GPU_CRATES {
                args.push("-p");
                args.push(gpu_crate);
            }
            run_cargo(root, &args, "GPU crate tests")
        }
        TestTier::Full => run_cargo(
            root,
            &["test", "--workspace", "--locked"],
            "full workspace tests",
        ),
    }
}

fn cmd_check(root: &Path, tier: TestTier) -> Result<()> {
    run_cargo(root, &["fmt", "--all", "--check"], "cargo fmt --check")?;
    run_cargo(
        root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--locked",
            "--no-deps",
            "--",
            "-D",
            "warnings",
        ],
        "cargo clippy -D warnings",
    )?;
    if cfg!(target_os = "linux") {
        run_cargo(
            root,
            &[
                "check",
                "--locked",
                "-p",
                "dubu-dist",
                "-p",
                "dubu",
                "--features",
                "usb4-rdma",
                "--all-targets",
            ],
            "dubu-dist and dubu usb4-rdma check",
        )?;
    }
    cmd_test(root, tier, None)?;
    let report = release::check_release_readiness(root)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.ok {
        bail!("release/catalog check failed: {}", report.errors.join("; "));
    }
    Ok(())
}

fn read_tar_member(archive: &Path, member: &str) -> Result<Vec<u8>> {
    let out = Command::new("tar")
        .args(["-xOzf"])
        .arg(archive)
        .arg(member)
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("tar -xOzf {} {member}", archive.display()))?;
    ensure!(
        out.status.success(),
        "failed to read {member} from {}: {}",
        archive.display(),
        String::from_utf8_lossy(&out.stderr).trim()
    );
    Ok(out.stdout)
}

fn normalize_lf(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().copied().filter(|&b| b != b'\r').collect()
}

fn resolve_cargo_home() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("CARGO_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(home));
    }
    #[cfg(windows)]
    let base = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    #[cfg(not(windows))]
    let base = std::env::var_os("HOME");
    base.filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".cargo"))
}

fn extract_tmp_registry_dirs(dep_text: &str, reg_src: &Path, out: &mut BTreeSet<PathBuf>) {
    let mut prefix = reg_src.to_string_lossy().replace('\\', "/");
    while prefix.ends_with('/') {
        prefix.pop();
    }
    prefix.push_str("/-");

    let norm = dep_text.replace('\\', "/");
    let mut rest = norm.as_str();
    while let Some(idx) = rest.find(&prefix) {
        let after = &rest[idx + prefix.len()..];
        let seg_len = after
            .find(|c: char| c == '/' || c.is_whitespace() || c == ':')
            .unwrap_or(after.len());
        let seg = &after[..seg_len];
        if !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_hexdigit()) {
            out.insert(reg_src.join(format!("-{seg}")));
        }
        rest = &after[seg_len..];
    }
}

fn scan_dep_files(dir: &Path, reg_src: &Path, out: &mut BTreeSet<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("d")
            && let Ok(text) = fs::read_to_string(&path)
        {
            extract_tmp_registry_dirs(&text, reg_src, out);
        }
    }
}

fn clean_stale_tmp_registry_caches(target_dir: &Path, publishable: &[&str]) -> Result<()> {
    let Some(cargo_home) = resolve_cargo_home() else {
        return Ok(());
    };
    let reg_src = cargo_home.join("registry").join("src");
    if !reg_src.is_dir() {
        return Ok(());
    }

    let mut stale_dirs = BTreeSet::new();
    let build_root = target_dir.join("debug").join("build");
    for pkg in publishable {
        let pkg_build = build_root.join(pkg);
        let Ok(hashes) = fs::read_dir(&pkg_build) else {
            continue;
        };
        for hash in hashes.flatten() {
            let hash_dir = hash.path();
            if hash_dir.is_dir() {
                scan_dep_files(&hash_dir, &reg_src, &mut stale_dirs);
                scan_dep_files(&hash_dir.join("out"), &reg_src, &mut stale_dirs);
            }
        }
    }
    scan_dep_files(
        &target_dir.join("debug").join("deps"),
        &reg_src,
        &mut stale_dirs,
    );

    for dir in stale_dirs {
        match fs::remove_dir_all(&dir) {
            Ok(()) => eprintln!("==> removed stale tmp-registry cache {}", dir.display()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).with_context(|| format!("remove {}", dir.display())),
        }
    }
    Ok(())
}

fn cmd_verify_crates(root: &Path, allow_dirty: bool) -> Result<()> {
    if !allow_dirty {
        let dirty = git_output(root, &["status", "--porcelain"])?;
        ensure!(
            dirty.is_empty(),
            "run `cargo xtask verify crates` from a clean checkout (or pass --allow-dirty)"
        );
    }

    let meta_out = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(root)
        .args(["metadata", "--locked", "--no-deps", "--format-version", "1"])
        .output()?;
    ensure!(meta_out.status.success(), "cargo metadata failed");
    let metadata: Value = serde_json::from_slice(&meta_out.stdout)?;
    let target_dir = PathBuf::from(
        metadata["target_directory"]
            .as_str()
            .context("cargo metadata missing target_directory")?,
    );
    let pkg_dir = target_dir.join("package");
    let workspace: BTreeSet<&str> = metadata["workspace_members"]
        .as_array()
        .context("missing workspace_members")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut publishable_pkgs: Vec<(String, String)> = Vec::new();
    for pkg in metadata["packages"]
        .as_array()
        .context("missing packages")?
    {
        let id = pkg["id"].as_str().unwrap_or("");
        if !workspace.contains(id) {
            continue;
        }
        if pkg
            .get("publish")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            continue;
        }
        let name = pkg["name"].as_str().context("package missing name")?;
        let version = pkg["version"].as_str().context("package missing version")?;
        publishable_pkgs.push((name.to_owned(), version.to_owned()));
    }
    let publishable_names: Vec<&str> = publishable_pkgs
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();

    // Work around Cargo reusing unpacked tmp-registry sources and compiled
    // .rlib artifacts across dry-runs when workspace versions remain unchanged.
    clean_stale_tmp_registry_caches(&target_dir, &publishable_names)?;
    if pkg_dir.exists() {
        fs::remove_dir_all(&pkg_dir).with_context(|| format!("remove {}", pkg_dir.display()))?;
    }
    if !publishable_names.is_empty() {
        let mut clean_args = vec!["clean", "--locked"];
        for name in &publishable_names {
            clean_args.push("-p");
            clean_args.push(name);
        }
        run_cargo(root, &clean_args, "cargo clean publishable crates")?;
    }

    let mut publish_args = vec![
        "publish",
        "--dry-run",
        "--workspace",
        "--locked",
        "--registry",
        "crates-io",
    ];
    let mut pkg_args = vec!["package", "--workspace", "--locked", "--no-verify"];
    if allow_dirty {
        publish_args.push("--allow-dirty");
        pkg_args.push("--allow-dirty");
    }
    run_cargo(root, &publish_args, "cargo publish --dry-run")?;
    run_cargo(root, &pkg_args, "cargo package --no-verify")?;

    let revision = git_output(root, &["rev-parse", "HEAD"])?;
    let expected_readme = normalize_lf(&fs::read(root.join("crates/README.md"))?);

    for (name, version) in &publishable_pkgs {
        let release = format!("{name}-{version}");
        let archive = pkg_dir.join(format!("{release}.crate"));
        ensure!(archive.is_file(), "missing archive {}", archive.display());

        let archived_readme =
            normalize_lf(&read_tar_member(&archive, &format!("{release}/README.md"))?);
        ensure!(
            archived_readme == expected_readme,
            "{}: README.md differs from crates/README.md",
            archive.display()
        );
        if name == "dubu-cli" {
            let lock = read_tar_member(&archive, &format!("{release}/Cargo.lock"))?;
            ensure!(
                !lock.is_empty(),
                "{}: Cargo.lock is empty",
                archive.display()
            );
        }
        if !allow_dirty {
            let vcs_raw = read_tar_member(&archive, &format!("{release}/.cargo_vcs_info.json"))?;
            let vcs: Value = serde_json::from_slice(&vcs_raw)?;
            let sha = vcs["git"]["sha1"].as_str().unwrap_or("");
            let dirty = vcs["git"]
                .get("dirty")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            ensure!(
                sha == revision && !dirty,
                "{}: VCS revision '{sha}' (dirty={dirty}) differs from HEAD '{revision}'",
                archive.display()
            );
        }
        println!(
            "Verified {}",
            archive.file_name().unwrap_or_default().to_string_lossy()
        );
    }
    Ok(())
}

fn cmd_verify_compose(root: &Path) -> Result<()> {
    let mut base = Command::new("docker");
    base.current_dir(root)
        .env("DUBU_IMAGE", "dubu:check")
        .env("DUBU_WORKER_MODEL", "/models/check.gguf")
        .env("KFD_GID", "109")
        .env("RENDER_GID", "110")
        .args([
            "compose",
            "-f",
            "deploy/compose/compose.yaml",
            "--profile",
            "head",
            "--profile",
            "worker",
            "config",
            "--quiet",
        ]);
    run_cmd(base, "docker compose base config")?;

    let mut overlay = Command::new("docker");
    overlay
        .current_dir(root)
        .env("DUBU_IMAGE", "dubu:check")
        .env("DUBU_WORKER_MODEL", "/models/check.gguf")
        .env("KFD_GID", "109")
        .env("RENDER_GID", "110")
        .env("USB4_SOCKET_DIR", "/tmp/dubu-check")
        .env("DUBU_USB4_SELINUX_LEVEL", "s0:c100,c200")
        .args([
            "compose",
            "-f",
            "deploy/compose/compose.yaml",
            "-f",
            "deploy/compose/compose.usb4.yaml",
            "-f",
            "deploy/compose/compose.gpu-groups.yaml",
            "-f",
            "deploy/compose/compose.usb4.selinux.yaml",
            "--profile",
            "head",
            "--profile",
            "worker",
            "config",
            "--format",
            "json",
        ]);
    eprintln!("==> docker compose usb4 + selinux overlay check");
    let out = overlay.output().context("docker compose overlay config")?;
    ensure!(
        out.status.success(),
        "docker compose overlay failed: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    );
    let doc: Value = serde_json::from_slice(&out.stdout)?;
    for svc in ["head", "worker"] {
        let mut opts: Vec<String> = doc["services"][svc]["security_opt"]
            .as_array()
            .with_context(|| format!("missing services.{svc}.security_opt"))?
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        opts.sort();
        ensure!(
            opts == ["label=level:s0:c100,c200", "no-new-privileges:true"],
            "unexpected security_opt for {svc}: {opts:?}"
        );
    }
    println!("Verified Compose base and USB4/SELinux overlays");
    Ok(())
}

fn cmd_verify_site(root: &Path) -> Result<()> {
    let npm = if cfg!(windows) { "npm.cmd" } else { "npm" };
    let mut cmd = Command::new(npm);
    cmd.current_dir(root.join("site")).args(["run", "check"]);
    run_cmd(cmd, "site npm run check")
}

fn cmd_verify_release(root: &Path, runtime_ref: &str) -> Result<()> {
    ensure!(
        cfg!(all(target_os = "linux", target_arch = "x86_64")),
        "verify release requires Linux x86_64"
    );
    let dirty = git_output(root, &["status", "--porcelain"])?;
    ensure!(dirty.is_empty(), "working tree must be clean");
    let (_, digest) = runtime_ref
        .split_once("@sha256:")
        .context("runtime_ref must end with @sha256:<64-hex>")?;
    ensure!(
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid SHA-256 digest in runtime_ref"
    );

    let mut crane = Command::new("crane");
    crane.args(["digest", runtime_ref]);
    let crane_out = crane.output().context("crane digest")?;
    ensure!(crane_out.status.success(), "crane digest failed");
    ensure!(
        String::from_utf8_lossy(&crane_out.stdout).trim() == format!("sha256:{digest}"),
        "crane digest mismatch"
    );

    let mut cosign = Command::new("cosign");
    cosign
        .current_dir(root)
        .args(["verify", "--key", "keys/cosign.pub", runtime_ref]);
    run_cmd(cosign, "cosign verify")?;

    cmd_check(root, TestTier::Fast)?;
    cmd_verify_compose(root)?;

    let mut pull = Command::new("docker");
    pull.args(["pull", runtime_ref]);
    run_cmd(pull, "docker pull runtime image")?;

    let mount = format!(
        "{}:/tmp/smoke.toml:ro",
        root.join("deploy/examples/local.toml").display()
    );
    for (desc, args) in [
        (
            "dubu --help smoke",
            vec![
                "run",
                "--rm",
                "--network",
                "none",
                "--entrypoint",
                "/opt/dubu/bin/dubu",
                "-v",
                &mount,
                runtime_ref,
                "--config",
                "/tmp/smoke.toml",
                "--help",
            ],
        ),
        (
            "models verify smoke",
            vec![
                "run",
                "--rm",
                "--network",
                "none",
                "--entrypoint",
                "/opt/dubu/bin/dubu",
                "-v",
                &mount,
                runtime_ref,
                "--config",
                "/tmp/smoke.toml",
                "models",
                "verify",
                "--root",
                "/opt/dubu",
            ],
        ),
    ] {
        let mut c = Command::new("docker");
        c.args(args);
        run_cmd(c, desc)?;
    }

    let expected_key = fs::read(root.join("keys/cosign.pub"))?;
    let key_out = Command::new("docker")
        .args([
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "/bin/cat",
            runtime_ref,
            "/opt/dubu/keys/cosign.pub",
        ])
        .output()?;
    ensure!(
        key_out.status.success() && key_out.stdout == expected_key,
        "image cosign.pub differs from repository key"
    );

    let rev = git_output(root, &["rev-parse", "HEAD"])?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema": 1,
            "source_commit": rev,
            "runtime_digest": format!("sha256:{digest}"),
            "source_checks": true,
            "runtime_smoke": true,
        }))?
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let root = repo_root();
    match cli.command {
        Cmd::Check { host_only } => cmd_check(
            &root,
            if host_only {
                TestTier::Host
            } else {
                TestTier::Fast
            },
        ),
        Cmd::Test { tier, package } => cmd_test(&root, tier, package.as_deref()),
        Cmd::Verify { target } => match target {
            VerifyTarget::Crates { allow_dirty } => cmd_verify_crates(&root, allow_dirty),
            VerifyTarget::Compose => cmd_verify_compose(&root),
            VerifyTarget::Site => cmd_verify_site(&root),
            VerifyTarget::Release { runtime_ref } => cmd_verify_release(&root, &runtime_ref),
        },
        Cmd::Ci { allow_dirty } => {
            cmd_check(&root, TestTier::Fast)?;
            cmd_verify_crates(&root, allow_dirty)?;
            cmd_verify_compose(&root)?;
            cmd_verify_site(&root)?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_tmp_registry_dirs_matches_hex_only_on_windows_and_unix() {
        let win_reg = Path::new(r"C:\Users\dev\.cargo\registry\src");
        let win_dep = concat!(
            r"out.rlib: C:\Users\dev\.cargo\registry\src\-99647c068cbf13e3\dubu-server-0.0.1\src\lib.rs ",
            r"C:\Users\dev\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\serde-1.0.0\src\lib.rs ",
            r"C:\Users\dev\.cargo\registry\src\-nothex\foo\src\lib.rs",
        );
        let mut out = BTreeSet::new();
        extract_tmp_registry_dirs(win_dep, win_reg, &mut out);
        assert_eq!(out, BTreeSet::from([win_reg.join("-99647c068cbf13e3")]));

        let unix_reg = Path::new("/home/dev/.cargo/registry/src");
        let unix_dep = concat!(
            "/home/dev/.cargo/registry/src/-deadbeef01234567/dubu-server-0.0.1/src/lib.rs: ",
            "/home/dev/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/tokio-1.0.0/src/lib.rs ",
            "/home/dev/.cargo/registry/src/-0123xyz/bar/src/lib.rs",
        );
        let mut unix_out = BTreeSet::new();
        extract_tmp_registry_dirs(unix_dep, unix_reg, &mut unix_out);
        assert_eq!(
            unix_out,
            BTreeSet::from([unix_reg.join("-deadbeef01234567")])
        );
    }
}
