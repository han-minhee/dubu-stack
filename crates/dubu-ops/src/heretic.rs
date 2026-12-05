use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

pub const OR_BENCH_REVISION: &str = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272";
pub const OR_BENCH_URL: &str = "https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv";
const EMBEDDED_HERETIC_CONFIG: &str = include_str!("../../../catalog/heretic/config.toml");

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

pub fn prepare_heretic_study(
    output: &Path,
    seed: u64,
    csv_override: Option<&Path>,
    config_template: Option<&Path>,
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

    let config_bytes = match config_template {
        Some(path) => {
            fs::read(path).with_context(|| format!("read Heretic config {}", path.display()))?
        }
        None => EMBEDDED_HERETIC_CONFIG.as_bytes().to_vec(),
    };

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
    fs::write(stage_dir.join("config.toml"), &config_bytes)?;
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
