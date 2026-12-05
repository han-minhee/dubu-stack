use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::catalog::{Kind, Model, Placement};

pub fn write_preset(
    output: &mut String,
    file: &Path,
    model: &Model,
    peers: &[String],
    split: &[u64],
    native_logs: bool,
) -> Result<()> {
    let path = file.to_str().context("model path must be UTF-8")?;
    ensure!(
        !path
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, ';' | '#'))
            && path.trim() == path,
        "model path cannot be represented safely in a llama.cpp preset"
    );
    let context = model
        .context
        .checked_mul(model.slots)
        .context("context exceeds range")?;
    let cache = model.cache.name();
    let load_mode = model.load_mode.unwrap_or_default().name();
    writeln!(
        output,
        "[{}]\nmodel = {path}\nctx-size = {context}\nparallel = {}",
        model.id, model.slots
    )?;
    writeln!(
        output,
        "fit = off\ngpu-layers = all\nload-mode = {load_mode}\nflash-attn = on\ncache-type-k = {cache}\ncache-type-v = {cache}\nkv-unified = {}",
        if model.kv_unified { "true" } else { "false" }
    )?;

    let mut devices = vec!["ROCm0".to_owned()];
    if model.kind == Kind::Generation && model.placement == Placement::Pooled && !peers.is_empty() {
        devices.extend((0..peers.len()).map(|rank| format!("RPC{rank}")));
        let shares = model.tensor_split.as_deref().unwrap_or(split);
        ensure!(
            shares.len() == devices.len(),
            "tensor split must match active devices"
        );
        let split = shares
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            output,
            "rpc = {}\nsplit-mode = layer\ntensor-split = {split}",
            peers.join(",")
        )?;
    }
    writeln!(output, "device = {}", devices.join(","))?;
    if native_logs {
        writeln!(output, "verbosity = 5")?;
    }

    if model.lazy_table {
        writeln!(output, "lazy-mode = on")?;
    }
    if let Some(cache) = model.prompt_cache_ram_mib {
        ensure!(
            model.kind == Kind::Generation && cache == 0,
            "invalid prompt cache setting"
        );
        writeln!(output, "cache-ram = 0")?;
    }
    if model.kind == Kind::Embedding {
        let context = model.context;
        writeln!(
            output,
            "embeddings = true\npooling = last\nbatch-size = {context}\nubatch-size = {context}\nembd-normalize = 2"
        )?;
    } else {
        let default = if model.id == "gemma-4-31b" {
            "off"
        } else {
            "auto"
        };
        writeln!(
            output,
            "ubatch-size = {}\nreasoning = {}",
            model.microbatch.unwrap_or(256),
            model.reasoning.as_deref().unwrap_or(default)
        )?;
        if let Some(tokens) = model.reasoning_budget_tokens {
            writeln!(output, "reasoning-budget = {tokens}")?;
        }
    }
    writeln!(output)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Manifest;

    #[test]
    fn pins_generation_and_embedding_placement() -> Result<()> {
        let manifest = Manifest::parse(
            include_bytes!("../../src/dubu_llm/_assets/configs/2-node.json"),
            2,
            true,
        )?;
        let mut model = manifest.models[0].clone();
        let mut head = String::new();
        write_preset(
            &mut head,
            Path::new("/weights/head.gguf"),
            &model,
            &["127.0.0.1:50052".into()],
            &[64, 67],
            false,
        )?;
        assert!(head.contains("device = ROCm0\n"));
        assert!(head.contains("load-mode = none\n"));
        assert!(!head.contains("rpc = ") && !head.contains("tensor-split = "));
        model.placement = Placement::Pooled;
        model.prompt_cache_ram_mib = Some(0);
        model.reasoning_budget_tokens = Some(96);
        let mut preset = String::new();
        write_preset(
            &mut preset,
            Path::new("/weights/generation.gguf"),
            &model,
            &["10.0.0.2:50052".into()],
            &[64, 67],
            true,
        )?;
        assert!(preset.contains("device = ROCm0,RPC0\n"));
        assert!(preset.contains("tensor-split = 64,67\n"));
        assert!(preset.contains("cache-ram = 0\n"));
        assert!(preset.contains("reasoning-budget = 96\n"));
        assert!(preset.contains("verbosity = 5\n"));
        model.microbatch = Some(128);
        model.load_mode = Some(crate::catalog::LoadMode::Dio);
        model.tensor_split = Some(vec![30, 31]);
        let mut tuned = String::new();
        write_preset(
            &mut tuned,
            Path::new("/weights/generation.gguf"),
            &model,
            &["10.0.0.2:50052".into()],
            &[64, 67],
            false,
        )?;
        assert!(tuned.contains("tensor-split = 30,31\n"));
        assert!(tuned.contains("ubatch-size = 128\n"));
        assert!(tuned.contains("load-mode = dio\n"));
        let embedding = manifest
            .models
            .iter()
            .find(|item| item.kind == crate::catalog::Kind::Embedding)
            .expect("embedding model in 2-node manifest");
        let mut preset = String::new();
        write_preset(
            &mut preset,
            Path::new("/weights/embed.gguf"),
            embedding,
            &[],
            &[],
            false,
        )?;
        assert!(preset.contains("device = ROCm0\n"));
        assert!(preset.contains("pooling = last\n"));
        assert!(!preset.contains("verbosity"));
        assert!(
            write_preset(&mut preset, Path::new("bad\npath"), &model, &[], &[], false).is_err()
        );
        assert!(head.contains("kv-unified = false\n"));
        model.kv_unified = true;
        let mut unified = String::new();
        write_preset(
            &mut unified,
            Path::new("/weights/generation.gguf"),
            &model,
            &[],
            &[],
            false,
        )?;
        assert!(unified.contains("kv-unified = true\n"));
        Ok(())
    }
}
