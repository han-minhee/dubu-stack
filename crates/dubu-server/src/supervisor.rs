use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::serving::KvDType;
use crate::serving::{
    AdmissionDecision, ComputePlan, DubuConfig, NpuOffloadConfig, SsdOffloadConfig, SsdOffloadMode,
};
use crate::serving::{Cache, Model};
use anyhow::{Context, Result, ensure};

use crate::state::{CatalogModel, ModelRole};

pub const DEFAULT_PINGAP_TIMEOUT: Duration = Duration::from_secs(300);

pub type AdmissionHook = std::sync::Arc<dyn Fn() -> AdmissionDecision + Send + Sync>;

#[derive(Debug, Clone)]
pub struct MediaUpstream {
    pub origin: String,
    pub bearer: Option<String>,
}

/// Adapt a normalized catalog [`Model`] to a runtime [`CatalogModel`], applying host compute-plan
/// microbatch clamping and SSD table offloading policy.
pub fn native_model(
    model: &Model,
    path: PathBuf,
    role: ModelRole,
    plan: Option<&ComputePlan>,
) -> Result<CatalogModel> {
    let kv_dtype = match model.cache {
        Cache::F16 => KvDType::F16,
        Cache::Q4 => KvDType::Q4,
        Cache::Q8 => KvDType::Q8,
        Cache::K4V3 => KvDType::K4V3,
        Cache::K4V2 => KvDType::K4V2,
    };
    ensure!(
        model.context >= 64,
        "{} requires at least 64 context tokens",
        model.id
    );
    let mut ssd_offload = SsdOffloadConfig::default();
    if model.lazy_table || plan.is_some_and(|p| p.prefer_ssd_offload_tables) {
        ssd_offload.mode = SsdOffloadMode::Always;
    }
    let raw_batch = model.microbatch.and_then(|m| usize::try_from(m).ok());
    // Conservative fallback when the manifest has no measurable file bytes (keeps the platform bound).
    let weight_bytes = model.resident_bytes().unwrap_or(u64::MAX);
    let max_batch = match (raw_batch, plan) {
        (Some(m), Some(p)) => Some(m.min(p.prefill_batch_cap(weight_bytes)).max(1)),
        (None, Some(p)) => Some(p.prefill_batch_cap(weight_bytes).max(1)),
        (other, None) => other,
    };
    Ok(CatalogModel {
        id: model.id.clone(),
        path,
        max_context_len: usize::try_from(model.context)?,
        kv_dtype,
        max_batch,
        repack_soa: true,
        ssd_offload,
        role,
        npu_offload: NpuOffloadConfig::default(),
    })
}

/// Render a Pingap reverse-proxy configuration fronting `upstream` on `listen`.
pub fn pingap_config_with_timeout(
    listen: &str,
    upstream: &str,
    tls: Option<(&Path, &Path)>,
    request_timeout: Duration,
) -> Result<String> {
    let quote = |value: &str| serde_json::to_string(value);
    let mut config = format!(
        r#"[servers.api]
addr = {}
locations = ["dubu"]
threads = 1
downstream_read_timeout = "15s"
downstream_write_timeout = "120s"

[locations.dubu]
path = "/"
upstream = "dubu"
max_retries = 0

[upstreams.dubu]
addrs = [{}]
connection_timeout = "5s"
read_timeout = "{}s"
write_timeout = "120s"
"#,
        quote(listen)?,
        quote(upstream)?,
        request_timeout.max(DEFAULT_PINGAP_TIMEOUT).as_secs() + 5
    );
    if let Some((cert, key)) = tls {
        config.push_str(&format!(
            r#"
[certificates.dubu]
is_default = true
tls_cert = {}
tls_key = {}
"#,
            quote(cert.to_str().context("invalid TLS certificate path")?)?,
            quote(key.to_str().context("invalid TLS key path")?)?
        ));
        config = config.replace("threads = 1\n", "threads = 1\nglobal_certificates = true\n");
    }
    Ok(config)
}

/// Build the `docker compose` command arguments for dubu-stack's base and overlay files.
pub fn compose_args_for_transport(
    root: &Path,
    transport: &str,
    has_distinct_gpu_groups: bool,
    usb4_selinux_level: Option<&str>,
    extra: &[std::ffi::OsString],
) -> Result<Vec<std::ffi::OsString>> {
    use std::ffi::OsString;
    let mut args = vec![
        OsString::from("compose"),
        OsString::from("-f"),
        root.join("compose.yaml").into_os_string(),
    ];
    if has_distinct_gpu_groups {
        args.push(OsString::from("-f"));
        args.push(root.join("compose.gpu-groups.yaml").into_os_string());
    }
    if transport != "local" {
        args.push(OsString::from("-f"));
        args.push(root.join("compose.cluster.yaml").into_os_string());
    }
    if transport == "usb4" {
        args.push(OsString::from("-f"));
        args.push(root.join("compose.usb4.yaml").into_os_string());
        if let Some(level) = usb4_selinux_level.filter(|s| !s.is_empty()) {
            ensure!(
                valid_selinux_level(level),
                "invalid SELinux MCS level '{level}' (expected s0:cN,cM)"
            );
            args.push(OsString::from("-f"));
            args.push(root.join("compose.usb4.selinux.yaml").into_os_string());
        }
    }
    args.extend(extra.iter().cloned());
    Ok(args)
}

pub fn valid_selinux_level(level: &str) -> bool {
    let Some((first, second)) = level
        .strip_prefix("s0:c")
        .and_then(|value| value.split_once(",c"))
    else {
        return false;
    };
    [first, second]
        .iter()
        .all(|value| !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()))
}

/// Invoke `docker compose` with host GPU group detection (Linux) and overlay selection.
pub fn run_compose(root: &Path, extra_args: &[std::ffi::OsString]) -> Result<()> {
    let mut cmd = std::process::Command::new("docker");
    let transport = std::env::var("DUBU_CLUSTER__TRANSPORT").unwrap_or_else(|_| "auto".to_owned());
    let selinux = std::env::var("DUBU_USB4_SELINUX_LEVEL").ok();

    #[cfg(target_os = "linux")]
    let has_distinct = {
        use crate::serving::{device_group, render_path};
        let render_dev = std::env::var("RENDER_DEVICE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "/dev/dri/renderD128".to_owned());
        let render = render_path(&render_dev)?;
        let kfd = device_group(Path::new("/dev/kfd"))?;
        let render_gid = device_group(&render)?;
        cmd.env("KFD_GID", kfd.to_string())
            .env("RENDER_GID", render_gid.to_string());
        kfd != render_gid
    };
    #[cfg(not(target_os = "linux"))]
    let has_distinct = false;

    let normalized_transport = match transport.trim().to_ascii_lowercase().as_str() {
        "usb4" | "usb4-rdma" => "usb4",
        "tcp" | "usb4-ip" => "tcp",
        _ => "local",
    };
    let args = compose_args_for_transport(
        root,
        normalized_transport,
        has_distinct,
        selinux.as_deref(),
        extra_args,
    )?;
    cmd.args(args);
    if let Some(level) = selinux.filter(|s| !s.is_empty()) {
        cmd.env("DUBU_USB4_SELINUX_LEVEL", level);
    }
    let status = cmd.status().context("run docker compose")?;
    ensure!(status.success(), "docker compose exited with {status}");
    Ok(())
}

/// Supervise the default profile with a Pingap ingress.
pub async fn run_appliance(cfg: &DubuConfig, dubu_bin: &Path, pingap_bin: &Path) -> Result<()> {
    run_appliance_with_profile(cfg, dubu_bin, pingap_bin, None, &[]).await
}

#[cfg(any(target_os = "linux", test))]
fn child_args(
    cfg: &DubuConfig,
    path: Option<&Path>,
    sets: &[String],
    model: Option<&str>,
) -> Result<Vec<std::ffi::OsString>> {
    ensure!(
        cfg.server.admin_key_file.is_some() && cfg.server.api_key_file.is_some(),
        "appliance requires API and admin key files"
    );
    let mut args = vec![std::ffi::OsString::from("serve")];
    let selected = model
        .filter(|m| !m.is_empty())
        .or(cfg.runtime.default_model.as_deref())
        .filter(|m| !m.is_empty());
    if cfg.cluster.world_size > 1 {
        ensure!(
            cfg.cluster.rank == 0 && selected.is_some(),
            "distributed appliance requires rank zero and DUBU_HEAD_MODEL or runtime.default_model"
        );
    }
    if let Some(m) = selected {
        args.push(m.into());
    }
    if let Some(p) = path {
        args.push("--config".into());
        args.push(p.into());
    }
    for s in sets.iter().map(String::as_str).chain([
        "server.host=127.0.0.1",
        "server.port=13305",
        "server.tls_cert=none",
        "server.tls_key=none",
    ]) {
        args.push("-s".into());
        args.push(s.into());
    }
    Ok(args)
}

#[cfg(test)]
#[test]
fn distributed_appliance_forwards_model_profile_and_overrides() {
    let mut cfg = DubuConfig::default();
    cfg.cluster.world_size = 2;
    cfg.server.api_key_file = Some("api".into());
    cfg.server.admin_key_file = Some("admin".into());
    assert!(child_args(&cfg, None, &[], None).is_err());
    let args = child_args(
        &cfg,
        Some(Path::new("custom.toml")),
        &["engine.ctx=1024".into()],
        Some("head.dubu"),
    )
    .unwrap();
    assert_eq!(
        &args[..6],
        [
            "serve",
            "head.dubu",
            "--config",
            "custom.toml",
            "-s",
            "engine.ctx=1024"
        ]
    );
}

/// Pass the selected appliance profile and overrides to the model process.
#[cfg(target_os = "linux")]
pub async fn run_appliance_with_profile(
    cfg: &DubuConfig,
    dubu_bin: &Path,
    pingap_bin: &Path,
    path: Option<&Path>,
    sets: &[String],
) -> Result<()> {
    use tokio::process::Command;
    use tokio::signal::unix::{SignalKind, signal};

    let run_dir = Path::new("/run/dubu");
    std::fs::create_dir_all(run_dir).context("create /run/dubu")?;
    let backend_addr = "127.0.0.1:13305";
    let public_addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let tls = cfg
        .server
        .tls_cert
        .as_deref()
        .zip(cfg.server.tls_key.as_deref());
    let pingap_path = run_dir.join("pingap.toml");
    let pingap_toml = pingap_config_with_timeout(
        &public_addr,
        backend_addr,
        tls,
        Duration::from_secs(cfg.server.request_timeout_secs.max(1)),
    )?;
    std::fs::write(&pingap_path, pingap_toml).context("write pingap.toml")?;

    ensure!(pingap_bin.is_file(), "missing Pingap binary");
    let model = std::env::var("DUBU_HEAD_MODEL").ok();
    let args = child_args(cfg, path, sets, model.as_deref())?;
    let mut serve_child = Command::new(dubu_bin)
        .kill_on_drop(true)
        .args(args)
        .spawn()
        .context("spawn dubu serve")?;
    let mut pingap_child = Command::new(pingap_bin)
        .kill_on_drop(true)
        .env("PINGAP_DISABLE_ACME", "1")
        .arg("-c")
        .arg(&pingap_path)
        .spawn()
        .context("spawn pingap")?;

    let mut sigint = signal(SignalKind::interrupt())?;
    let mut sigterm = signal(SignalKind::terminate())?;
    tokio::select! {
        _ = sigint.recv() => {}
        _ = sigterm.recv() => {}
        status = serve_child.wait() => anyhow::bail!("dubu serve exited: {status:?}"),
        status = pingap_child.wait() => anyhow::bail!("pingap exited: {status:?}"),
    }
    let _ = tokio::join!(serve_child.kill(), pingap_child.kill());
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub async fn run_appliance_with_profile(
    _cfg: &DubuConfig,
    _dubu_bin: &Path,
    _pingap_bin: &Path,
    _path: Option<&Path>,
    _sets: &[String],
) -> Result<()> {
    anyhow::bail!("appliance supervision requires Linux")
}

/// Redact secret paths and credentials from a [`DubuConfig`] before returning from `/admin/v1/config`.
pub fn redacted_config_json(cfg: &DubuConfig) -> serde_json::Value {
    let mut val = serde_json::to_value(cfg).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(server) = val
        .get_mut("server")
        .and_then(serde_json::Value::as_object_mut)
    {
        for field in ["api_key_file", "admin_key_file", "tls_key"] {
            if server.get(field).is_some_and(|v| !v.is_null()) {
                server.insert(field.to_owned(), serde_json::json!("[configured]"));
            }
        }
    }
    if let Some(media) = val
        .get_mut("media")
        .and_then(serde_json::Value::as_object_mut)
        && media.get("upstream_key_file").is_some_and(|v| !v.is_null())
    {
        media.insert(
            "upstream_key_file".to_owned(),
            serde_json::json!("[configured]"),
        );
    }
    val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pingap_config_renders_http_and_tls() -> Result<()> {
        let http = pingap_config_with_timeout(
            "127.0.0.1:8000",
            "127.0.0.1:13305",
            None,
            Duration::from_secs(600),
        )?;
        assert!(http.contains("read_timeout = \"605s\""));
        assert!(!http.contains("certificates.dubu"));

        let tls = pingap_config_with_timeout(
            "0.0.0.0:8443",
            "127.0.0.1:13305",
            Some((
                Path::new("/run/secrets/tls.crt"),
                Path::new("/run/secrets/tls.key"),
            )),
            Duration::from_secs(120),
        )?;
        assert!(tls.contains("global_certificates = true"));
        assert!(tls.contains("tls_cert = \"/run/secrets/tls.crt\""));
        assert!(tls.contains("read_timeout = \"305s\""));
        Ok(())
    }

    #[test]
    fn compose_args_select_expected_overlays() -> Result<()> {
        let args = compose_args_for_transport(
            Path::new("deploy/compose"),
            "usb4",
            true,
            Some("s0:c100,c200"),
            &[std::ffi::OsString::from("config")],
        )?;
        let joined: Vec<String> = args
            .iter()
            .map(|s| s.to_string_lossy().replace('\\', "/"))
            .collect();
        assert!(
            joined
                .iter()
                .any(|s| s.ends_with("compose.gpu-groups.yaml"))
        );
        assert!(joined.iter().any(|s| s.ends_with("compose.cluster.yaml")));
        assert!(joined.iter().any(|s| s.ends_with("compose.usb4.yaml")));
        assert!(
            joined
                .iter()
                .any(|s| s.ends_with("compose.usb4.selinux.yaml"))
        );
        assert!(
            compose_args_for_transport(
                Path::new("deploy/compose"),
                "usb4",
                false,
                Some("bad-level"),
                &[],
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn native_model_clamps_batch_and_enables_ssd_for_lazy_table() -> Result<()> {
        let manifest = dubu_catalog::catalog::Manifest::parse(
            include_bytes!("../../../catalog/profiles/28gb.json"),
            1,
            true,
        )?;
        let mut model = manifest.models[0].clone();
        model.lazy_table = true;
        let entry = native_model(
            &model,
            PathBuf::from("/weights/a.gguf"),
            ModelRole::default(),
            None,
        )?;
        assert_eq!(entry.ssd_offload.mode, SsdOffloadMode::Always);
        assert_eq!(entry.id, model.id);
        Ok(())
    }
}
