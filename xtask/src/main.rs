mod catalog_check;
mod release;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::Value;

const GPU_CRATES: &[&str] = &["dubu-kernels", "dubu-models", "dubu-engine"];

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
    Check,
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
        return run_cargo(
            root,
            &["test", "--locked", "-p", pkg],
            &format!("cargo test -p {pkg}"),
        );
    }
    match tier {
        TestTier::Fast => {
            let mut args = vec!["test", "--workspace", "--locked"];
            for excluded in GPU_CRATES {
                args.push("--exclude");
                args.push(excluded);
            }
            eprintln!(
                "==> Test tier: fast (excludes GPU crates: {}; run `cargo xtask test --tier gpu` for GPU parity)",
                GPU_CRATES.join(", ")
            );
            run_cargo(root, &args, "fast workspace tests")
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

fn cmd_check(root: &Path) -> Result<()> {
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
                "--features",
                "usb4-rdma",
                "--all-targets",
            ],
            "dubu-dist usb4-rdma check",
        )?;
    }
    cmd_test(root, TestTier::Fast, None)?;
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

fn cmd_verify_crates(root: &Path, allow_dirty: bool) -> Result<()> {
    if !allow_dirty {
        let dirty = git_output(root, &["status", "--porcelain"])?;
        ensure!(
            dirty.is_empty(),
            "run `cargo xtask verify crates` from a clean checkout (or pass --allow-dirty)"
        );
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

    let meta_out = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(root)
        .args(["metadata", "--locked", "--no-deps", "--format-version", "1"])
        .output()?;
    ensure!(meta_out.status.success(), "cargo metadata failed");
    let metadata: Value = serde_json::from_slice(&meta_out.stdout)?;
    let revision = git_output(root, &["rev-parse", "HEAD"])?;
    let pkg_dir = PathBuf::from(
        metadata["target_directory"]
            .as_str()
            .context("cargo metadata missing target_directory")?,
    )
    .join("package");
    let workspace: BTreeSet<&str> = metadata["workspace_members"]
        .as_array()
        .context("missing workspace_members")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let expected_readme = normalize_lf(&fs::read(root.join("crates/README.md"))?);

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

    cmd_check(root)?;
    cmd_verify_compose(root)?;

    let mut pull = Command::new("docker");
    pull.args(["pull", runtime_ref]);
    run_cmd(pull, "docker pull runtime image")?;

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
                runtime_ref,
                "--help",
            ],
        ),
        (
            "catalog verify smoke",
            vec![
                "run",
                "--rm",
                "--network",
                "none",
                "--entrypoint",
                "/opt/dubu/bin/dubu",
                runtime_ref,
                "catalog",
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
        Cmd::Check => cmd_check(&root),
        Cmd::Test { tier, package } => cmd_test(&root, tier, package.as_deref()),
        Cmd::Verify { target } => match target {
            VerifyTarget::Crates { allow_dirty } => cmd_verify_crates(&root, allow_dirty),
            VerifyTarget::Compose => cmd_verify_compose(&root),
            VerifyTarget::Site => cmd_verify_site(&root),
            VerifyTarget::Release { runtime_ref } => cmd_verify_release(&root, &runtime_ref),
        },
        Cmd::Ci { allow_dirty } => {
            cmd_check(&root)?;
            cmd_verify_crates(&root, allow_dirty)?;
            cmd_verify_compose(&root)?;
            cmd_verify_site(&root)?;
            Ok(())
        }
    }
}
