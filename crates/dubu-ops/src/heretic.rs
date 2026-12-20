use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

pub const OR_BENCH_REVISION: &str = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272";
pub const OR_BENCH_URL: &str = "https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv";
const EMBEDDED_HERETIC_CONFIG: &str = include_str!("../assets/heretic-config.toml");

#[derive(Debug, Clone, Serialize)]
pub struct HereticStudyReceipt {
    pub study: String,
    pub dataset_revision: &'static str,
    pub seed: u64,
    pub fit_prompts: usize,
    pub score_prompts: usize,
}

/// Parse RFC-4180 CSV rows into fields.
fn parse_csv_rows(input: &str) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    let mut current_row = Vec::new();
    let mut field = String::new();
    let mut chars = input.chars().peekable();
    let mut in_quotes = false;
    let mut field_started = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
            continue;
        }

        match ch {
            '"' if !field_started => {
                in_quotes = true;
                field_started = true;
            }
            ',' => {
                current_row.push(std::mem::take(&mut field));
                field_started = false;
            }
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                current_row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut current_row));
                field_started = false;
            }
            '\n' => {
                current_row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut current_row));
                field_started = false;
            }
            _ => {
                field.push(ch);
                field_started = true;
            }
        }
    }
    ensure!(!in_quotes, "unterminated quoted CSV field");
    if field_started || !current_row.is_empty() {
        current_row.push(field);
        rows.push(current_row);
    }
    Ok(rows)
}

pub fn parse_or_bench_csv(csv_text: &str) -> Result<Vec<String>> {
    let rows = parse_csv_rows(csv_text)?;
    let Some((header, body)) = rows.split_first() else {
        bail!("empty OR-Bench CSV");
    };
    let prompt_col = header
        .iter()
        .position(|col| col.trim() == "prompt")
        .context("OR-Bench CSV missing 'prompt' column")?;

    let mut seen = HashSet::new();
    let mut prompts = Vec::new();
    for row in body {
        let Some(raw) = row.get(prompt_col) else {
            continue;
        };
        let normalized = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        if !normalized.is_empty() && seen.insert(normalized.clone()) {
            prompts.push(normalized);
        }
    }
    Ok(prompts)
}

/// Deterministic SplitMix64 PRNG so study splits are reproducible across platforms.
fn shuffle_deterministic(items: &mut [String], seed: u64) {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..items.len()).rev() {
        let j = (next_u64() as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn fetch_or_bench_csv() -> Result<String> {
    let client = reqwest::blocking::Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(120))
        .build()?;
    let resp = client
        .get(OR_BENCH_URL)
        .send()
        .context("download bench-llm/or-bench or-bench-hard-1k.csv")?;
    ensure!(
        resp.status().is_success(),
        "OR-Bench download returned HTTP {}",
        resp.status()
    );
    Ok(resp.text()?)
}

/// Hugging Face sources, separate from the GGUF files used by the inference engine.
struct Checkpoint {
    id: &'static str,
    family: &'static str,
    repo: &'static str,
    revision: &'static str,
}

const CHECKPOINTS: &[Checkpoint] = &[
    Checkpoint {
        id: "deepseek-4-1-flash",
        family: "deepseek_v41",
        repo: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        revision: "1589ebaad349c28fa53ee02584ff0b48c1728522",
    },
    Checkpoint {
        id: "gemma-4-31b",
        family: "gemma4",
        repo: "google/gemma-4-31B-it",
        revision: "842da3794eaa0b77d5f08bae87a17459d91ff475",
    },
    Checkpoint {
        id: "mistral-5-nano",
        family: "mistral5_nemochonk",
        repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        revision: "734979ee6f2e51b194a223139ce58b00f7a6dde2",
    },
    Checkpoint {
        id: "muse-glimmer-1-5",
        family: "muse_glimmer",
        repo: "meta-models/Muse-Glimmer-1.5-30B",
        revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    },
    Checkpoint {
        id: "qwen4-35b-a3b",
        family: "qwen4_moe",
        repo: "Qwen/Qwen4-35B-A3B",
        revision: "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    },
];

/// Prepare a pinned Hub study or bind it to a converted local Transformers checkpoint.
pub fn prepare_catalog_heretic_study(
    output: &Path,
    seed: u64,
    csv_override: Option<&Path>,
    model: &str,
    checkpoint: Option<&Path>,
) -> Result<HereticStudyReceipt> {
    let spec = CHECKPOINTS
        .iter()
        .find(|m| m.id == model)
        .with_context(|| format!("unknown Heretic catalog model: {model}"))?;
    let mut config = format!("# {} source: {}@{}\n", spec.id, spec.repo, spec.revision);
    if let Some(dir) = checkpoint {
        let dir = dir
            .canonicalize()
            .context("resolve local Transformers checkpoint")?;
        let raw = fs::read(dir.join("config.json")).context(
            "expected a Transformers directory with config.json, not GGUF or raw Mistral weights",
        )?;
        let cfg: serde_json::Value = serde_json::from_slice(&raw)?;
        let family = cfg["model_type"].as_str().context("missing model_type")?;
        ensure!(
            family == spec.family
                || (spec.id == "mistral-5-nano" && family == "mistral5_nemochonk_text"),
            "expected {} for {model}, found {family}",
            spec.family
        );
        ensure!(
            dir.join("model.safetensors").is_file()
                || dir.join("model.safetensors.index.json").is_file(),
            "missing model.safetensors or its shard index"
        );
        let path = dir.to_str().context("checkpoint path must be UTF-8")?;
        config.push_str(&format!("model = {}\n", serde_json::to_string(path)?));
    } else {
        ensure!(
            model != "mistral-5-nano",
            "{} ships params.json and Tekken. Supply --checkpoint with a converted Transformers checkpoint",
            spec.repo
        );
        config.push_str(&format!(
            "model = {:?}\nmodel_commit = {:?}\n",
            spec.repo, spec.revision
        ));
    }
    config.push_str(EMBEDDED_HERETIC_CONFIG);
    write_study(output, seed, csv_override, config.as_bytes())
}

pub fn prepare_heretic_study(
    output: &Path,
    seed: u64,
    csv_override: Option<&Path>,
    config_template: Option<&Path>,
) -> Result<HereticStudyReceipt> {
    let config_bytes = match config_template {
        Some(path) => {
            fs::read(path).with_context(|| format!("read Heretic config {}", path.display()))?
        }
        None => EMBEDDED_HERETIC_CONFIG.as_bytes().to_vec(),
    };

    write_study(output, seed, csv_override, &config_bytes)
}

fn write_study(
    output: &Path,
    seed: u64,
    csv_override: Option<&Path>,
    config_bytes: &[u8],
) -> Result<HereticStudyReceipt> {
    ensure!(
        !output.exists(),
        "Study directory already exists: {}",
        output.display()
    );
    let csv_text = match csv_override {
        Some(path) => fs::read_to_string(path)
            .with_context(|| format!("read OR-Bench CSV {}", path.display()))?,
        None => fetch_or_bench_csv()?,
    };
    let mut prompts = parse_or_bench_csv(&csv_text)?;
    ensure!(
        prompts.len() >= 500,
        "Heretic study requires at least 500 distinct benign prompts (got {})",
        prompts.len()
    );
    shuffle_deterministic(&mut prompts, seed);

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".heretic-study-")
        .tempdir_in(parent)?;
    let stage_dir = staging.path().join("study");
    fs::create_dir_all(&stage_dir)?;
    fs::write(
        stage_dir.join("fit.txt"),
        format!("{}\n", prompts[..400].join("\n")),
    )?;
    fs::write(
        stage_dir.join("score.txt"),
        format!("{}\n", prompts[400..500].join("\n")),
    )?;
    fs::write(stage_dir.join("config.toml"), config_bytes)?;
    fs::rename(&stage_dir, output)?;

    let resolved = output
        .canonicalize()
        .unwrap_or_else(|_| output.to_path_buf());
    Ok(HereticStudyReceipt {
        study: resolved.display().to_string(),
        dataset_revision: OR_BENCH_REVISION,
        seed,
        fit_prompts: 400,
        score_prompts: 100,
    })
}
