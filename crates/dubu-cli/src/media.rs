use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use dubu_media::{
    DEFAULT_LOCK_PATH, DEFAULT_WORKFLOWS_DIR, MediaConfig, MediaService, build_router, load_lock,
    verify_model_root,
};
use tokio::net::TcpListener;

#[derive(Subcommand, Debug)]
pub enum MediaAction {
    /// Verify staged ComfyUI model and LoRA SHA-256 digests against lock.json
    ModelsVerify {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value = DEFAULT_LOCK_PATH)]
        lock: PathBuf,
        #[arg(long = "model")]
        models: Vec<String>,
        /// Filter verification to a single modality (`image`, `video`, `tts`, `stt`)
        #[arg(long)]
        modality: Option<String>,
    },
    /// List locked media and audio models by modality
    ModelsList {
        #[arg(long, default_value = DEFAULT_LOCK_PATH)]
        lock: PathBuf,
        /// Filter output to a single modality (`image`, `video`, `tts`, `stt`)
        #[arg(long)]
        modality: Option<String>,
    },
    /// Start the ComfyUI media HTTP gateway and async job worker
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8100)]
        port: u16,
        #[arg(long, default_value = "http://127.0.0.1:8188")]
        comfy_url: String,
        /// Optional OpenAI-compatible TTS upstream URL
        #[arg(long)]
        tts_url: Option<String>,
        /// Optional OpenAI-compatible STT upstream URL
        #[arg(long)]
        stt_url: Option<String>,
        #[arg(long)]
        state_dir: PathBuf,
        #[arg(long)]
        model_root: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_LOCK_PATH)]
        lock: PathBuf,
        #[arg(long, default_value = DEFAULT_WORKFLOWS_DIR)]
        workflows_dir: PathBuf,
        #[arg(long)]
        token_file: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        allow_unauthenticated_loopback: bool,
        #[arg(long = "disable-model")]
        disable_models: Vec<String>,
        #[arg(long, default_value = "/dev/dri/renderD128")]
        render_device: String,
    },
}

fn read_bearer_token(token_file: Option<&PathBuf>) -> Result<Option<String>> {
    if let Some(path) = token_file {
        let token = std::fs::read_to_string(path)
            .with_context(|| format!("read token file {}", path.display()))?
            .trim()
            .to_owned();
        return Ok((!token.is_empty()).then_some(token));
    }
    let env_tok = std::env::var("DUBU_MEDIA_API_KEY").unwrap_or_default();
    let trimmed = env_tok.trim().to_owned();
    Ok((!trimmed.is_empty()).then_some(trimmed))
}

pub async fn run_media_command(action: MediaAction) -> Result<()> {
    match action {
        MediaAction::ModelsVerify {
            root,
            lock,
            models,
            modality,
        } => {
            let lock_data = load_lock(&lock)?;
            let selected: Vec<String> = if let Some(mod_filter) = modality.as_deref() {
                lock_data
                    .models
                    .iter()
                    .filter(|(id, entry)| {
                        entry.modality_str() == mod_filter
                            && (models.is_empty() || models.contains(id))
                    })
                    .map(|(id, _)| id.clone())
                    .collect()
            } else {
                models
            };
            let filter = (!selected.is_empty()).then_some(selected.as_slice());
            let report = verify_model_root(&root, &lock_data, filter)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!(
                    "{} media artifact verification failures",
                    report.failure_count
                );
            }
            Ok(())
        }
        MediaAction::ModelsList { lock, modality } => {
            let lock_data = load_lock(&lock)?;
            let mut items: Vec<_> = lock_data
                .models
                .iter()
                .filter(|(_, entry)| {
                    modality
                        .as_deref()
                        .is_none_or(|m| entry.modality_str() == m)
                })
                .map(|(id, entry)| {
                    serde_json::json!({
                        "id": id,
                        "modality": entry.modality_str(),
                        "license": entry.license,
                        "files": entry.files.len(),
                        "loras": entry.loras.len(),
                    })
                })
                .collect();
            items.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
            println!("{}", serde_json::to_string_pretty(&items)?);
            Ok(())
        }
        MediaAction::Serve {
            host,
            port,
            comfy_url,
            tts_url,
            stt_url,
            state_dir,
            model_root,
            lock,
            workflows_dir,
            token_file,
            allow_unauthenticated_loopback,
            disable_models,
            render_device,
        } => {
            let token = read_bearer_token(token_file.as_ref())?;
            let mut cfg = MediaConfig::new(comfy_url, state_dir, lock, workflows_dir);
            cfg.model_root = model_root;
            cfg.render_device = render_device;
            cfg.tts_url = tts_url
                .or_else(|| std::env::var("DUBU_TTS_URL").ok())
                .filter(|s| !s.trim().is_empty());
            cfg.stt_url = stt_url
                .or_else(|| std::env::var("DUBU_STT_URL").ok())
                .filter(|s| !s.trim().is_empty());
            for m in disable_models {
                let trimmed = m.trim();
                if !trimmed.is_empty() {
                    cfg.disabled_models.insert(trimmed.to_owned());
                }
            }
            let service = MediaService::new(cfg, None, None)?;
            let router = build_router(
                Arc::clone(&service),
                token.as_deref(),
                allow_unauthenticated_loopback,
                &host,
            )?;
            let listener = TcpListener::bind(format!("{host}:{port}")).await?;
            tracing::info!("dubu-media listening on http://{host}:{port}");
            let res = axum::serve(listener, router).await;
            service.shutdown();
            res?;
            Ok(())
        }
    }
}
