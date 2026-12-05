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
    },
    /// Start the ComfyUI media HTTP gateway and async job worker
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8100)]
        port: u16,
        #[arg(long, default_value = "http://127.0.0.1:8188")]
        comfy_url: String,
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
        MediaAction::ModelsVerify { root, lock, models } => {
            let lock_data = load_lock(&lock)?;
            let filter = (!models.is_empty()).then_some(models.as_slice());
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
        MediaAction::Serve {
            host,
            port,
            comfy_url,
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
