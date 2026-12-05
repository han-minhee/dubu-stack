use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Subcommand;
use dubu_ops::{check_release_readiness, prepare_heretic_study, verify_catalog};

#[derive(Subcommand, Debug)]
pub enum OpsAction {
    /// Prepare a deterministic Heretic study directory from OR-Bench Hard
    HereticPrep {
        output: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Verify checked-in recipes, profiles, media locks, and Heretic config
    CatalogVerify {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Verify unified workspace crate versions, cosign public key, and catalog
    ReleaseCheck {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
}

pub fn run_ops_command(action: OpsAction) -> Result<()> {
    match action {
        OpsAction::HereticPrep {
            output,
            seed,
            csv,
            config,
        } => {
            let receipt = prepare_heretic_study(&output, seed, csv.as_deref(), config.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(())
        }
        OpsAction::CatalogVerify { root } => {
            let report = verify_catalog(&root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!("catalog verification failed: {}", report.errors.join("; "));
            }
            Ok(())
        }
        OpsAction::ReleaseCheck { root } => {
            let report = check_release_readiness(&root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!(
                    "release readiness check failed: {}",
                    report.errors.join("; ")
                );
            }
            Ok(())
        }
    }
}
