use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::hub::{
    CatalogModelEntry, DEFAULT_HF_REPO, DEFAULT_HF_REVISION, DEFAULT_STARTER_MODEL, DubuPaths,
};

const DEFAULT_APPLIANCE_MANIFEST: &str = include_str!("../assets/qwen3-1-node.json");
const DEFAULT_APPLIANCE_IMAGE: &str = "dubu:local";
const DEFAULT_COMFY_IMAGE: &str = "dubu-image-comfy:gfx1151";

pub const DEFAULT_SERVER_HOST: &str = "0.0.0.0";
pub const DEFAULT_SERVER_PORT: u16 = 13828;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SetupMode {
    Local,
    Appliance,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HardwareSummary {
    pub adapter: String,
    pub backend: String,
    pub family: String,
    pub total_ram_gib: f64,
    pub allocatable_gib: f64,
    pub npu_summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SetupState {
    pub schema: u32,
    pub mode: SetupMode,
    pub hf_repo: String,
    pub hf_revision: String,
    pub model_dir: PathBuf,
    pub config_path: PathBuf,
    pub default_model: String,
    pub host: String,
    pub port: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appliance_dir: Option<PathBuf>,
}

impl SetupState {
    pub fn load(path: &Path) -> Result<Option<Self>> {
        match fs::read(path) {
            Ok(raw) => {
                Ok(Some(serde_json::from_slice(&raw).with_context(|| {
                    format!("parse setup state {}", path.display())
                })?))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err).with_context(|| format!("read {}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let parent = path.parent().context("setup state path missing parent")?;
        fs::create_dir_all(parent)?;
        let json = serde_json::to_vec_pretty(self)?;
        let mut content = json;
        content.push(b'\n');
        fs::write(path, content).with_context(|| format!("write {}", path.display()))
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModelRecommendation {
    pub starter: String,
    pub recommended: String,
    pub reason: String,
}

pub fn recommend_model(allocatable_gib: f64, catalog: &[CatalogModelEntry]) -> ModelRecommendation {
    let has = |id: &str| catalog.iter().any(|e| e.id == id);
    let starter = if has(DEFAULT_STARTER_MODEL) {
        DEFAULT_STARTER_MODEL.to_owned()
    } else {
        catalog
            .iter()
            .find(|e| e.kind == "generation")
            .or_else(|| catalog.first())
            .map(|e| e.id.clone())
            .unwrap_or_else(|| DEFAULT_STARTER_MODEL.to_owned())
    };

    let (recommended, reason) = if allocatable_gib >= 96.0 && has("deepseek-4-1-flash") {
        (
            "deepseek-4-1-flash".to_owned(),
            format!(
                "{allocatable_gib:.1} GiB allocatable fits flagship MoE weights and extended context"
            ),
        )
    } else if allocatable_gib >= 64.0 && has("mistral-5-nano") {
        (
            "mistral-5-nano".to_owned(),
            format!("{allocatable_gib:.1} GiB allocatable fits MXFP4 MoE weights with headroom"),
        )
    } else if allocatable_gib >= 48.0 && has("gemma-4-31b") {
        (
            "gemma-4-31b".to_owned(),
            format!(
                "{allocatable_gib:.1} GiB allocatable fits 18+ GiB weights and 32K Q8 KV cache"
            ),
        )
    } else if allocatable_gib >= 48.0 && has("qwen4-35b-a3b") {
        (
            "qwen4-35b-a3b".to_owned(),
            format!("{allocatable_gib:.1} GiB allocatable fits 35B MoE weights comfortably"),
        )
    } else if allocatable_gib >= 24.0 && has("gemma-4-31b") {
        (
            "gemma-4-31b".to_owned(),
            format!("{allocatable_gib:.1} GiB allocatable fits Q4_K_M weights (~18 GiB)"),
        )
    } else if allocatable_gib >= 24.0 && has("qwen4-35b-a3b") {
        (
            "qwen4-35b-a3b".to_owned(),
            format!("{allocatable_gib:.1} GiB allocatable fits 35B MoE with lazy table offload"),
        )
    } else {
        let label = if starter == DEFAULT_STARTER_MODEL {
            "fast verified starter model (0.6 GiB)".to_owned()
        } else {
            format!("catalog starter fallback ({starter})")
        };
        (
            starter.clone(),
            format!("{allocatable_gib:.1} GiB allocatable: {label}"),
        )
    };

    ModelRecommendation {
        starter,
        recommended,
        reason,
    }
}

#[derive(Debug, Clone)]
pub struct LocalInitOptions {
    pub hf_repo: String,
    pub hf_revision: String,
    pub default_model: String,
    pub host: String,
    pub port: u16,
    pub force: bool,
}

impl Default for LocalInitOptions {
    fn default() -> Self {
        Self {
            hf_repo: DEFAULT_HF_REPO.to_owned(),
            hf_revision: DEFAULT_HF_REVISION.to_owned(),
            default_model: DEFAULT_STARTER_MODEL.to_owned(),
            host: DEFAULT_SERVER_HOST.to_owned(),
            port: DEFAULT_SERVER_PORT,
            force: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalInitReport {
    pub home_dir: PathBuf,
    pub model_dir: PathBuf,
    pub config_path: PathBuf,
    pub state_path: PathBuf,
    pub config_written: bool,
    pub default_model: String,
    pub hf_repo: String,
    pub hf_revision: String,
}

pub fn init_local(
    paths: &DubuPaths,
    opts: &LocalInitOptions,
    stack_config_json: &Value,
) -> Result<LocalInitReport> {
    fs::create_dir_all(&paths.home_dir)?;
    fs::create_dir_all(&paths.model_dir)?;

    let config_written = if !paths.config_path.exists() || opts.force {
        if let Some(parent) = paths.config_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut bytes = serde_json::to_vec_pretty(stack_config_json)?;
        bytes.push(b'\n');
        fs::write(&paths.config_path, bytes)
            .with_context(|| format!("write {}", paths.config_path.display()))?;
        true
    } else {
        false
    };

    let state = SetupState {
        schema: 1,
        mode: SetupMode::Local,
        hf_repo: opts.hf_repo.clone(),
        hf_revision: opts.hf_revision.clone(),
        model_dir: paths.model_dir.clone(),
        config_path: paths.config_path.clone(),
        default_model: opts.default_model.clone(),
        host: opts.host.clone(),
        port: opts.port,
        appliance_dir: None,
    };
    state.save(&paths.state_path)?;

    Ok(LocalInitReport {
        home_dir: paths.home_dir.clone(),
        model_dir: paths.model_dir.clone(),
        config_path: paths.config_path.clone(),
        state_path: paths.state_path.clone(),
        config_written,
        default_model: opts.default_model.clone(),
        hf_repo: opts.hf_repo.clone(),
        hf_revision: opts.hf_revision.clone(),
    })
}

#[derive(Debug, Clone)]
pub struct ApplianceInitOptions {
    pub dir: PathBuf,
    pub hf_repo: String,
    pub hf_revision: String,
    pub manifest: Option<PathBuf>,
    pub image: String,
    pub bind_ip: String,
    pub port: u16,
    pub with_media: bool,
    pub tls: bool,
    pub self_signed_tls: bool,
    pub print_key: bool,
    pub force: bool,
}

impl Default for ApplianceInitOptions {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("./dubu-appliance"),
            hf_repo: DEFAULT_HF_REPO.to_owned(),
            hf_revision: DEFAULT_HF_REVISION.to_owned(),
            manifest: None,
            image: DEFAULT_APPLIANCE_IMAGE.to_owned(),
            bind_ip: "127.0.0.1".to_owned(),
            port: 8000,
            with_media: false,
            tls: true,
            self_signed_tls: true,
            print_key: false,
            force: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ApplianceInitReport {
    pub dir: PathBuf,
    pub env_file: PathBuf,
    pub secrets_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub api_key_path: PathBuf,
    pub api_key_generated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_preview: Option<String>,
    pub tls_enabled: bool,
    pub tls_cert_generated: bool,
    pub with_media: bool,
    pub warnings: Vec<String>,
    pub next_steps: Vec<String>,
}

pub fn init_appliance(opts: &ApplianceInitOptions) -> Result<ApplianceInitReport> {
    let base = if opts.dir.is_absolute() {
        opts.dir.clone()
    } else {
        std::env::current_dir()?.join(&opts.dir)
    };
    let secrets_dir = base.join("secrets");
    let cache_dir = base.join("head-cache");
    let models_cache = cache_dir.join("models");
    let media_state = base.join("media-state").join("comfy");
    let media_models = base.join("media-models");

    create_dir_restricted(&base, false)?;
    create_dir_restricted(&secrets_dir, true)?;
    fs::create_dir_all(&models_cache)?;
    if opts.with_media {
        fs::create_dir_all(&media_state)?;
        fs::create_dir_all(&media_models)?;
    }

    let api_key_path = secrets_dir.join("api_key");
    let mut api_key_generated = false;
    let api_key_value = if !api_key_path.exists() || opts.force {
        let generated = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        write_secret_file(&api_key_path, &format!("{generated}\n"))?;
        api_key_generated = true;
        generated
    } else {
        fs::read_to_string(&api_key_path)
            .with_context(|| format!("read existing {}", api_key_path.display()))?
            .trim()
            .to_owned()
    };

    let manifest_path = secrets_dir.join("model.json");
    if !manifest_path.exists() || opts.force {
        let manifest_bytes = if let Some(src) = &opts.manifest {
            let raw = fs::read(src).with_context(|| format!("read manifest {}", src.display()))?;
            let _: Value = serde_json::from_slice(&raw)
                .with_context(|| format!("validate JSON in {}", src.display()))?;
            raw
        } else {
            DEFAULT_APPLIANCE_MANIFEST.as_bytes().to_vec()
        };
        fs::write(&manifest_path, manifest_bytes)?;
    }

    let mut warnings = Vec::new();
    let mut tls_enabled = opts.tls;
    let mut tls_cert_generated = false;
    if opts.tls {
        let crt = secrets_dir.join("tls.crt");
        let key = secrets_dir.join("tls.key");
        if crt.is_file() && key.is_file() && !opts.force {
            tls_enabled = true;
        } else if opts.self_signed_tls {
            match generate_self_signed_cert(&crt, &key) {
                Ok(()) => tls_cert_generated = true,
                Err(err) => {
                    tls_enabled = false;
                    warnings.push(format!(
                        "Could not generate self-signed TLS certificate ({err:#}); wrote DUBU_TLS=0 in .env. Add tls.crt/tls.key to {} and set DUBU_TLS=1 before exposing beyond loopback.",
                        secrets_dir.display()
                    ));
                }
            }
        } else {
            warnings.push(format!(
                "Place tls.crt and tls.key in {} before starting with DUBU_TLS=1.",
                secrets_dir.display()
            ));
        }
    }

    let env_file = base.join(".env");
    if !env_file.exists() || opts.force {
        let env_body = render_appliance_env(
            opts,
            &secrets_dir,
            &cache_dir,
            &media_models,
            &base.join("media-state"),
            tls_enabled,
        );
        fs::write(&env_file, env_body).with_context(|| format!("write {}", env_file.display()))?;
    }

    let profile = if opts.with_media { "full" } else { "head" };
    let target_service = if opts.with_media {
        "head comfy"
    } else {
        "head"
    };
    let next_steps = vec![
        "dubu-deploy host-setup".to_owned(),
        format!(
            "docker build -t {} -f deploy/docker/appliance.Dockerfile .",
            opts.image
        ),
        format!(
            "dubu-deploy compose --root deploy/compose --env-file {} --profile {profile} up -d {target_service}",
            env_file.display()
        ),
    ];

    Ok(ApplianceInitReport {
        dir: base,
        env_file,
        secrets_dir,
        cache_dir,
        manifest_path,
        api_key_path,
        api_key_generated,
        api_key_preview: opts.print_key.then_some(api_key_value),
        tls_enabled,
        tls_cert_generated,
        with_media: opts.with_media,
        warnings,
        next_steps,
    })
}

fn render_appliance_env(
    opts: &ApplianceInitOptions,
    secrets_dir: &Path,
    cache_dir: &Path,
    media_models: &Path,
    media_state: &Path,
    tls_enabled: bool,
) -> String {
    let mut lines = vec![
        "# Generated by `dubu init --mode appliance`".to_owned(),
        "# Point HF_REPO (and optionally HF_REVISION) to your Hugging Face catalog repository when hosting weights remotely.".to_owned(),
        format!("DUBU_IMAGE={}", opts.image),
        format!("HF_REPO={}", opts.hf_repo),
        format!("HF_REVISION={}", opts.hf_revision),
        format!("DUBU_SECRETS_DIR={}", secrets_dir.display()),
        format!("HEAD_CACHE_DIR={}", cache_dir.display()),
        "DUBU_MANIFEST_FILE=/run/secrets/model.json".to_owned(),
        "DUBU_ALLOW_CANDIDATE=1".to_owned(),
        "DUBU_OFFLINE=0".to_owned(),
        format!("DUBU_TLS={}", if tls_enabled { 1 } else { 0 }),
        format!("API_BIND_IP={}", opts.bind_ip),
        format!("API_PORT={}", opts.port),
    ];
    if opts.with_media {
        lines.push(format!("DUBU_IMAGE_COMFY_IMAGE={DEFAULT_COMFY_IMAGE}"));
        lines.push("DUBU_COMFY_URL=http://comfy:8188".to_owned());
        lines.push(format!("DUBU_IMAGE_MODELS={}", media_models.display()));
        lines.push(format!("DUBU_IMAGE_STATE={}", media_state.display()));
    }
    lines.push(String::new());
    lines.join("\n")
}

fn generate_self_signed_cert(crt: &Path, key: &Path) -> Result<()> {
    let status = Command::new("openssl")
        .args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout"])
        .arg(key)
        .arg("-out")
        .arg(crt)
        .args([
            "-days",
            "365",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ])
        .status()
        .context("run openssl")?;
    ensure!(status.success(), "openssl exited with {status}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(key, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn create_dir_restricted(path: &Path, private: bool) -> Result<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    let _ = private;
    Ok(())
}

fn write_secret_file(path: &Path, contents: &str) -> Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .with_context(|| format!("create secret {}", path.display()))?;
    file.write_all(contents.as_bytes())?;
    file.sync_all()?;
    Ok(())
}

pub fn validate_non_empty_bind(ip: &str) -> Result<()> {
    ensure!(!ip.trim().is_empty(), "bind IP cannot be empty");
    if ip.trim() != "127.0.0.1" && ip.trim() != "localhost" && ip.trim() != "::1" {
        bail!(
            "non-loopback binds should be configured deliberately; start with 127.0.0.1 first or pass --force"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::built_in_starter_entry;

    #[test]
    fn init_local_creates_and_preserves_files() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let paths = DubuPaths::from_home(tmp.path().to_path_buf());
        let cfg = serde_json::json!({"engine": {"default_context_len": 8192}});
        let opts = LocalInitOptions::default();

        let first = init_local(&paths, &opts, &cfg)?;
        assert!(first.config_written);
        assert!(paths.config_path.is_file());
        assert!(paths.state_path.is_file());

        let second_cfg = serde_json::json!({"engine": {"default_context_len": 4096}});
        let second = init_local(&paths, &opts, &second_cfg)?;
        assert!(!second.config_written);
        let parsed: Value = serde_json::from_slice(&fs::read(&paths.config_path)?)?;
        assert_eq!(parsed["engine"]["default_context_len"], 8192);

        let forced = init_local(
            &paths,
            &LocalInitOptions {
                force: true,
                ..opts
            },
            &second_cfg,
        )?;
        assert!(forced.config_written);
        let parsed2: Value = serde_json::from_slice(&fs::read(&paths.config_path)?)?;
        assert_eq!(parsed2["engine"]["default_context_len"], 4096);
        Ok(())
    }

    #[test]
    fn init_appliance_generates_secrets_manifest_and_env() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().join("appliance");
        let opts = ApplianceInitOptions {
            dir: dir.clone(),
            tls: false,
            self_signed_tls: false,
            with_media: true,
            ..ApplianceInitOptions::default()
        };

        let report = init_appliance(&opts)?;
        assert!(report.api_key_generated);
        assert!(report.api_key_preview.is_none());
        let key = fs::read_to_string(&report.api_key_path)?;
        let trimmed = key.trim();
        assert_eq!(trimmed.len(), 64);
        assert!(trimmed.bytes().all(|b| b.is_ascii_hexdigit()));

        let manifest: Value = serde_json::from_slice(&fs::read(&report.manifest_path)?)?;
        assert_eq!(manifest["schema"], 1);

        let env_text = fs::read_to_string(&report.env_file)?;
        assert!(env_text.contains("HF_REPO=dubu-stack/catalog"));
        assert!(env_text.contains("DUBU_TLS=0"));
        assert!(env_text.contains("DUBU_COMFY_URL=http://comfy:8188"));

        let second = init_appliance(&opts)?;
        assert!(!second.api_key_generated);
        assert_eq!(fs::read_to_string(&second.api_key_path)?, key);
        Ok(())
    }

    #[test]
    fn recommend_model_scales_with_memory() {
        let mut catalog = vec![built_in_starter_entry()];
        catalog.push(CatalogModelEntry {
            id: "gemma-4-31b".to_owned(),
            kind: "generation".to_owned(),
            context: Some(32768),
            approx_gib: Some(17.1),
            source: "test".to_owned(),
            files: vec![],
        });
        catalog.push(CatalogModelEntry {
            id: "mistral-5-nano".to_owned(),
            kind: "generation".to_owned(),
            context: Some(32768),
            approx_gib: Some(55.8),
            source: "test".to_owned(),
            files: vec![],
        });

        assert_eq!(recommend_model(8.0, &catalog).recommended, "qwen3-0.6b");
        assert_eq!(recommend_model(28.0, &catalog).recommended, "gemma-4-31b");
        assert_eq!(
            recommend_model(110.0, &catalog).recommended,
            "mistral-5-nano"
        );
        let fallback = recommend_model(8.0, &catalog[1..]);
        assert_eq!(fallback.recommended, "gemma-4-31b");
        assert!(!fallback.reason.contains("0.6 GiB"));
    }

    #[test]
    fn default_bind_options_match_local_and_appliance_contracts() {
        let local = LocalInitOptions::default();
        assert_eq!(local.host, "0.0.0.0");
        assert_eq!(local.port, 13828);

        let appliance = ApplianceInitOptions::default();
        assert_eq!(appliance.bind_ip, "127.0.0.1");
        assert_eq!(appliance.port, 8000);
    }
}
