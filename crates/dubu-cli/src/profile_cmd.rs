use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};

use crate::output;
use crate::server_client::{load_response_format, parse_keep_alive_secs};

#[derive(Subcommand, Debug, Clone)]
pub(crate) enum ProfileAction {
    /// Create or update a local Modelfile-style TOML profile
    Create(Box<ProfileCreateArgs>),
    /// List saved local profiles
    List,
    /// Show the contents of a saved profile
    Show {
        /// Profile name
        name: String,
    },
    /// Delete a saved profile
    Delete {
        /// Profile name
        name: String,
    },
}

#[derive(Args, Debug, Clone)]
pub(crate) struct ProfileCreateArgs {
    /// Profile name (`[A-Za-z0-9._-]+`)
    pub name: String,
    /// Default model ID or path
    #[arg(short = 'm', long)]
    pub model: Option<String>,
    /// System prompt text
    #[arg(long)]
    pub system: Option<String>,
    /// Default sampling temperature
    #[arg(short = 't', long)]
    pub temperature: Option<f32>,
    /// Top-K sampling cutoff
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Top-P nucleus probability
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Min-P relative probability filter
    #[arg(long)]
    pub min_p: Option<f32>,
    /// Locally typical sampling threshold
    #[arg(long)]
    pub typical_p: Option<f32>,
    /// Top-N-Sigma statistical cutoff
    #[arg(long)]
    pub top_n_sigma: Option<f32>,
    /// DRY repetition penalty multiplier
    #[arg(long)]
    pub dry_multiplier: Option<f32>,
    /// Multiplicative repetition penalty
    #[arg(long)]
    pub rep_penalty: Option<f32>,
    /// Additive frequency penalty
    #[arg(long)]
    pub freq_penalty: Option<f32>,
    /// Additive presence penalty
    #[arg(long)]
    pub pres_penalty: Option<f32>,
    /// Mirostat sampling mode (0 or 2)
    #[arg(long)]
    pub mirostat: Option<u8>,
    /// Default reasoning effort (off, low, medium, high, xhigh)
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Default max output tokens
    #[arg(short = 'n', long)]
    pub max_tokens: Option<usize>,
    /// JSON Schema string or file path
    #[arg(long)]
    pub schema: Option<String>,
    /// GBNF/Lark grammar file path
    #[arg(long)]
    pub grammar: Option<PathBuf>,
    /// Idle keep-alive / TTL duration (e.g. 5m, 300, 0, -1)
    #[arg(long, alias = "ttl")]
    pub keep_alive: Option<String>,
    /// Overwrite an existing profile of the same name
    #[arg(long, default_value_t = false)]
    pub force: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct ProfileSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n_sigma: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rep_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pres_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
}

impl ProfileSpec {
    pub(crate) fn validate(&self) -> Result<()> {
        validate_profile_name(&self.name)?;
        if let Some(t) = self.temperature {
            ensure!(t.is_finite() && t >= 0.0, "temperature must be finite >= 0");
        }
        if let Some(p) = self.top_p {
            ensure!(
                p.is_finite() && (0.0..=1.0).contains(&p),
                "top_p must be in [0, 1]"
            );
        }
        if let Some(p) = self.min_p {
            ensure!(
                p.is_finite() && (0.0..=1.0).contains(&p),
                "min_p must be in [0, 1]"
            );
        }
        if let Some(p) = self.typical_p {
            ensure!(
                p.is_finite() && (0.0..=1.0).contains(&p),
                "typical_p must be in [0, 1]"
            );
        }
        if let Some(m) = self.mirostat {
            ensure!(matches!(m, 0 | 2), "mirostat must be 0 or 2");
        }
        if let Some(ref eff) = self.reasoning_effort {
            ensure!(
                dubu::tooling::tokenizer::ReasoningEffort::parse(eff).is_some(),
                "invalid reasoning_effort '{eff}' (expected off, low, medium, high, or xhigh)"
            );
        }
        if let Some(ref s) = self.schema {
            let _ = load_response_format(s)?;
        }
        if let Some(ref ka) = self.keep_alive {
            let _ = parse_keep_alive_secs(ka)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_profile_name(name: &str) -> Result<()> {
    let trimmed = name.trim();
    ensure!(!trimmed.is_empty(), "profile name must not be empty");
    ensure!(
        trimmed != "." && trimmed != ".." && !trimmed.contains(".."),
        "profile name '{name}' must not contain '..'"
    );
    ensure!(
        trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        "profile name '{name}' may only contain ASCII letters, digits, '.', '_', and '-'"
    );
    Ok(())
}

pub(crate) fn profiles_dir() -> PathBuf {
    let paths = dubu::tooling::catalog::Paths::resolve();
    paths
        .config_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("profiles")
}

fn profile_path(dir: &Path, name: &str) -> Result<PathBuf> {
    validate_profile_name(name)?;
    Ok(dir.join(format!("{name}.toml")))
}

pub(crate) fn save_profile(dir: &Path, spec: &ProfileSpec, force: bool) -> Result<PathBuf> {
    spec.validate()?;
    let path = profile_path(dir, &spec.name)?;
    if path.exists() && !force {
        bail!(
            "profile '{}' already exists at {} (pass --force to overwrite)",
            spec.name,
            path.display()
        );
    }
    std::fs::create_dir_all(dir)
        .with_context(|| format!("create profiles directory {}", dir.display()))?;
    let body = toml::to_string_pretty(spec).context("serialize profile TOML")?;
    std::fs::write(&path, body).with_context(|| format!("write profile {}", path.display()))?;
    Ok(path)
}

pub(crate) fn load_profile_in(dir: &Path, name: &str) -> Result<ProfileSpec> {
    let path = profile_path(dir, name)?;
    if !path.is_file() {
        bail!("profile '{name}' not found at {}", path.display());
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("read profile {}", path.display()))?;
    let spec: ProfileSpec =
        toml::from_str(&raw).with_context(|| format!("parse profile {}", path.display()))?;
    spec.validate()?;
    Ok(spec)
}

pub(crate) fn load_profile(name: &str) -> Result<ProfileSpec> {
    load_profile_in(&profiles_dir(), name)
}

pub(crate) fn list_profiles_in(dir: &Path) -> Result<Vec<ProfileSpec>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("toml") {
            continue;
        }
        let raw = std::fs::read_to_string(&path)?;
        let spec: ProfileSpec =
            toml::from_str(&raw).with_context(|| format!("parse profile {}", path.display()))?;
        out.push(spec);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub(crate) fn delete_profile_in(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = profile_path(dir, name)?;
    if !path.is_file() {
        bail!("profile '{name}' not found at {}", path.display());
    }
    std::fs::remove_file(&path).with_context(|| format!("delete profile {}", path.display()))?;
    Ok(path)
}

pub(crate) fn run_profile(action: ProfileAction, json_out: bool) -> Result<()> {
    let dir = profiles_dir();
    match action {
        ProfileAction::Create(args) => {
            let args = *args;
            let spec = ProfileSpec {
                name: args.name,
                model: args.model,
                system: args.system,
                temperature: args.temperature,
                top_k: args.top_k,
                top_p: args.top_p,
                min_p: args.min_p,
                typical_p: args.typical_p,
                top_n_sigma: args.top_n_sigma,
                dry_multiplier: args.dry_multiplier,
                rep_penalty: args.rep_penalty,
                freq_penalty: args.freq_penalty,
                pres_penalty: args.pres_penalty,
                mirostat: args.mirostat,
                reasoning_effort: args.reasoning_effort,
                max_tokens: args.max_tokens,
                schema: args.schema,
                grammar: args.grammar,
                keep_alive: args.keep_alive,
            };
            let path = save_profile(&dir, &spec, args.force)?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "path": path,
                        "profile": spec,
                    }))?
                );
            } else {
                println!("Saved profile '{}' at {}", spec.name, path.display());
            }
            Ok(())
        }
        ProfileAction::List => {
            let profiles = list_profiles_in(&dir)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&profiles)?);
                return Ok(());
            }
            if profiles.is_empty() {
                println!("No profiles saved in {}.", dir.display());
                return Ok(());
            }
            let cols = [
                output::TableColumn::new("NAME", |p: &ProfileSpec| p.name.clone()),
                output::TableColumn::new("MODEL", |p: &ProfileSpec| {
                    p.model.clone().unwrap_or_else(|| "—".to_owned())
                }),
                output::TableColumn::new("THINK", |p: &ProfileSpec| {
                    p.reasoning_effort.clone().unwrap_or_else(|| "—".to_owned())
                }),
                output::TableColumn::new("TEMP", |p: &ProfileSpec| {
                    p.temperature
                        .map(|t| format!("{t:.2}"))
                        .unwrap_or_else(|| "—".to_owned())
                }),
            ];
            print!(
                "{}",
                output::render_table(&profiles, &cols, output::terminal_width())
            );
            Ok(())
        }
        ProfileAction::Show { name } => {
            let spec = load_profile_in(&dir, &name)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&spec)?);
            } else {
                print!("{}", toml::to_string_pretty(&spec)?);
            }
            Ok(())
        }
        ProfileAction::Delete { name } => {
            let path = delete_profile_in(&dir, &name)?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "deleted": name,
                        "path": path,
                    }))?
                );
            } else {
                println!("Deleted profile '{name}' ({})", path.display());
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_crud_roundtrip_and_validation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let spec = ProfileSpec {
            name: "coder.fast".into(),
            model: Some("qwen3-0.6b".into()),
            system: Some("Write clean Rust.".into()),
            temperature: Some(0.2),
            top_k: Some(40),
            top_p: Some(0.9),
            min_p: Some(0.05),
            dry_multiplier: Some(0.8),
            rep_penalty: Some(1.05),
            reasoning_effort: Some("low".into()),
            schema: Some(r#"{"type":"object"}"#.into()),
            keep_alive: Some("5m".into()),
            ..ProfileSpec::default()
        };
        save_profile(dir.path(), &spec, false)?;
        // Refuses overwrite without --force.
        assert!(save_profile(dir.path(), &spec, false).is_err());
        let loaded = load_profile_in(dir.path(), "coder.fast")?;
        assert_eq!(loaded, spec);
        let list = list_profiles_in(dir.path())?;
        assert_eq!(list.len(), 1);
        delete_profile_in(dir.path(), "coder.fast")?;
        assert!(list_profiles_in(dir.path())?.is_empty());

        assert!(validate_profile_name("../escape").is_err());
        assert!(validate_profile_name("a/b").is_err());
        assert!(validate_profile_name("").is_err());

        let bad_effort = ProfileSpec {
            name: "bad".into(),
            reasoning_effort: Some("ultra".into()),
            ..ProfileSpec::default()
        };
        assert!(save_profile(dir.path(), &bad_effort, true).is_err());
        Ok(())
    }
}
