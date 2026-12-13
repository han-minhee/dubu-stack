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
    /// Inspect local USB4 / Thunderbolt P2P IP interfaces and heterogeneous cluster readiness
    NetCheck {
        /// Optional explicit USB4/Thunderbolt IPv4 override (or `DUBU_USB4_IP`)
        #[arg(long)]
        usb4_addr: Option<String>,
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
        OpsAction::NetCheck { usb4_addr } => {
            let ifaces =
                dubu_dist::net::discover_usb4_interfaces_with_override(usb4_addr.as_deref());
            let hostname = dubu_dist::net::local_hostname("unknown");
            let mut advisories: Vec<String> =
                ifaces.iter().filter_map(|i| i.advisory.clone()).collect();
            if ifaces.is_empty() {
                advisories.push(
                    "No active USB4/Thunderbolt P2P IPv4 interface found; heterogeneous runs will use LAN TCP unless --usb4-addr or DUBU_USB4_IP is set".to_owned(),
                );
            } else if cfg!(target_os = "windows") {
                advisories.push(
                    "If hosting rank 0 directly on the Windows USB4NET IP, allow dubu.exe through Windows Defender Firewall (Public/Private), or bootstrap over LAN (--transport auto) for automatic bidirectional USB4-IP upgrade".to_owned(),
                );
            }
            let sample_ip = ifaces
                .first()
                .map(|i| i.ipv4.to_string())
                .unwrap_or_else(|| "<HEAD_IP>".to_owned());
            let report = serde_json::json!({
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "hostname": hostname,
                "usb4_interfaces": ifaces,
                "default_usb4_stripes": dubu_dist::net::default_stripe_count(true),
                "advisories": advisories,
                "example_head": format!("dubu serve --model model.gguf --dist-mode auto --transport auto --layer-split auto --world-size 2 --rank 0 --bootstrap {sample_ip}:42100"),
                "example_worker": format!("dubu worker --model model.gguf --dist-mode auto --transport auto --layer-split auto --world-size 2 --rank 1 --bootstrap {sample_ip}:42100"),
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}
