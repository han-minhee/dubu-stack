use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use crate::gguf::{GgufHeaderValue, ggml_row_bytes, inspect_gguf_header_file};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use crate::catalog::profile::{Cache, Kind, Model, SHARD};

const LAZY_TABLE: &str = "per_layer_token_embd.weight";
type Fields = HashMap<String, Value>;

fn row(columns: u128, kind: u32) -> Result<u128> {
    ggml_row_bytes(columns, kind).map_err(|err| anyhow::anyhow!(err))
}

fn header_value_to_json(val: GgufHeaderValue) -> Value {
    match val {
        GgufHeaderValue::U8(v) => json!(v),
        GgufHeaderValue::I8(v) => json!(v),
        GgufHeaderValue::U16(v) => json!(v),
        GgufHeaderValue::I16(v) => json!(v),
        GgufHeaderValue::U32(v) => json!(v),
        GgufHeaderValue::I32(v) => json!(v),
        GgufHeaderValue::F32(v) => json!(v),
        GgufHeaderValue::Bool(v) => json!(v),
        GgufHeaderValue::String(v) => json!(v),
        GgufHeaderValue::U64(v) => json!(v),
        GgufHeaderValue::I64(v) => json!(v),
        GgufHeaderValue::F64(v) => json!(v),
        GgufHeaderValue::Array(items) => {
            Value::Array(items.into_iter().map(header_value_to_json).collect())
        }
        GgufHeaderValue::Skipped => Value::Null,
    }
}

fn retain_geometry_field(key: &str) -> bool {
    !key.starts_with("tokenizer.")
        && !matches!(
            key,
            "deepseek41.engram.token_map" | "hy_v4_flash.engram.token_map"
        )
}

pub(crate) fn inspect(model: &Model, directory: &Path) -> Result<u64> {
    let mut first = None;
    let mut tensors = HashSet::new();
    let mut lazy_bytes = None;
    let count = model.files.len() as u64;
    for (index, artifact) in model.files.iter().enumerate() {
        let file = File::open(directory.join(artifact.name()))?;
        ensure!(
            file.metadata()?.len() == artifact.bytes,
            "{}: size mismatch",
            artifact.name()
        );
        let header = inspect_gguf_header_file(file, artifact.bytes, retain_geometry_field)
            .with_context(|| artifact.name().to_owned())?;
        let fields: Fields = header
            .fields
            .into_iter()
            .map(|(k, v)| (k, header_value_to_json(v)))
            .collect();
        if count > 1 {
            ensure!(
                uint(&fields, "split.no") == Some(index as u64)
                    && uint(&fields, "split.count") == Some(count),
                "GGUF split metadata mismatch"
            );
        } else {
            ensure!(
                !SHARD.is_match(artifact.name()) || uint(&fields, "split.count") == Some(1),
                "GGUF split metadata mismatch"
            );
        }
        let arch = first
            .as_ref()
            .unwrap_or(&fields)
            .get("general.architecture")
            .and_then(Value::as_str);
        for (name, tensor) in header.tensors {
            ensure!(
                arch != Some("minimax-m3")
                    || !matches!(tensor.ggml_type, 10 | 16 | 17 | 19 | 22 | 29 | 34 | 35 | 42),
                "{}: MiniMax weights must use Q3 or higher",
                artifact.name()
            );
            if name == LAZY_TABLE {
                lazy_bytes = Some(tensor.byte_len);
            }
            ensure!(tensors.insert(name), "duplicate tensor across shards");
        }
        if first.is_none() {
            first = Some(fields);
        }
    }
    let fields = first.context("missing GGUF shard")?;
    if count > 1 {
        ensure!(
            uint(&fields, "split.tensors.count") == Some(tensors.len() as u64),
            "GGUF shard tensor count mismatch"
        );
    }
    if model.lazy_table {
        ensure!(
            matches!(
                fields.get("general.architecture").and_then(Value::as_str),
                Some("qwen4exp" | "deepseek41" | "hy_v4_flash")
            ) && lazy_bytes == model.lazy_table_bytes,
            "lazy lookup table size or architecture mismatch"
        );
    }
    kv_bytes(model, &fields)
}

fn uint(fields: &Fields, key: &str) -> Option<u64> {
    fields.get(key).and_then(Value::as_u64)
}

fn unsigned(fields: &Fields, key: &str, default: u64) -> Result<u64> {
    fields.get(key).map_or(Ok(default), |v| {
        v.as_u64().with_context(|| format!("invalid {key}"))
    })
}

fn positive(fields: &Fields, key: &str) -> Result<u64> {
    uint(fields, key)
        .filter(|&n| n > 0)
        .with_context(|| format!("invalid {key}"))
}

fn mask(value: &Value, layers: usize, scalar: bool) -> Result<Vec<bool>> {
    if scalar && let Some(flag) = value.as_bool() {
        return Ok(vec![flag; layers]);
    }
    let items = value
        .as_array()
        .filter(|items| items.len() == layers)
        .context("invalid layer mask")?;
    items
        .iter()
        .map(|item| item.as_bool().context("invalid layer mask value"))
        .collect()
}

fn heads(value: &Value, layers: usize) -> Result<Vec<&Value>> {
    if value.as_u64().is_some_and(|n| n > 0) {
        return Ok(vec![value; layers]);
    }
    let items = value
        .as_array()
        .filter(|items| items.len() == layers)
        .context("invalid KV heads")?;
    Ok(items.iter().collect())
}

struct Geometry<'a> {
    fields: &'a Fields,
    prefix: String,
    layers: usize,
    context: u128,
    slots: u128,
    microbatch: u128,
    kind: u32,
}

impl Geometry<'_> {
    fn key(&self, field: &str) -> String {
        format!("{}{field}", self.prefix)
    }

    fn pos(&self, field: &str) -> Result<u64> {
        positive(self.fields, &self.key(field))
    }

    fn number(&self, field: &str, default: u64) -> Result<u64> {
        unsigned(self.fields, &self.key(field), default)
    }

    fn as_usize(&self, field: &str, default: u64) -> Result<usize> {
        Ok(usize::try_from(self.number(field, default)?)?)
    }

    fn get(&self, field: &str) -> &Value {
        self.fields.get(&self.key(field)).unwrap_or(&Value::Null)
    }

    fn cache_row(&self, k: u64, v: u64, heads: u64) -> Result<u128> {
        let k = row(u128::from(k) * u128::from(heads), self.kind)?;
        let v = row(u128::from(v) * u128::from(heads), self.kind)?;
        k.checked_add(v).context("KV row overflow")
    }

    fn sum_layers(&self, values: impl IntoIterator<Item = Result<u128>>) -> Result<u128> {
        values.into_iter().try_fold(0u128, |sum, value| {
            sum.checked_add(value?).context("KV size overflow")
        })
    }

    fn repeated(&self, bytes: u128, cells: u128, count: u128) -> Result<u128> {
        bytes
            .checked_mul(cells)
            .and_then(|size| size.checked_mul(count))
            .context("KV size overflow")
    }

    fn windows(&self, gemma: bool) -> Result<Vec<u128>> {
        let flags = mask(
            self.get("attention.sliding_window_pattern"),
            self.layers,
            false,
        )?;
        let heads = heads(self.get("attention.head_count_kv"), self.layers)?;
        let window = u128::from(self.pos("attention.sliding_window")?);
        let window_plus_batch = window
            .checked_add(self.microbatch)
            .context("KV size overflow")?;
        let sliding_cells = self.context.min(window_plus_batch).div_ceil(256) * 256;
        if gemma {
            let shared = self.as_usize("attention.shared_kv_layers", 0)?;
            ensure!(
                self.layers >= 2 && shared <= self.layers - 2,
                "invalid Gemma 4 shared KV layers"
            );
            ensure!(
                heads.iter().all(|h| h.as_u64().is_some_and(|n| n > 0)),
                "invalid sliding KV heads"
            );
            return flags
                .into_iter()
                .zip(heads)
                .take(self.layers - shared)
                .map(|(sliding, head)| {
                    let suffix = if sliding { "_swa" } else { "" };
                    let k = self.pos(&format!("attention.key_length{suffix}"))?;
                    let v = self.pos(&format!("attention.value_length{suffix}"))?;
                    let h = head.as_u64().context("invalid sliding KV heads")?;
                    self.repeated(
                        self.cache_row(k, v, h)?,
                        if sliding { sliding_cells } else { self.context },
                        1,
                    )
                })
                .collect();
        }
        let k = self.pos("attention.key_length")?;
        let v = self.pos("attention.value_length")?;
        let k_swa = self.number("attention.key_length_swa", k)?;
        let v_swa = self.number("attention.value_length_swa", v)?;
        ensure!(
            k_swa != 0 && v_swa != 0,
            "invalid Inkling sliding head dimensions"
        );
        flags
            .into_iter()
            .zip(heads)
            .map(|(sliding, head)| {
                let h = head
                    .as_u64()
                    .filter(|&n| n > 0)
                    .context("invalid sliding KV heads")?;
                let (k, v, cells) = if sliding {
                    (k_swa, v_swa, sliding_cells)
                } else {
                    (k, v, self.context)
                };
                self.repeated(self.cache_row(k, v, h)?, cells, 1)
            })
            .collect()
    }

    fn inkling(&self) -> Result<u128> {
        let start = usize::try_from(self.pos("loop.start")?)?;
        let end = usize::try_from(self.pos("loop.end")?)?;
        let passes = usize::try_from(self.pos("loop.count")?)?;
        let block = usize::try_from(self.pos("attn_res.block_size")?)?;
        self.pos("loop.gate_rank")?;
        let varying = self
            .fields
            .get(&self.key("loop.varying"))
            .map_or(Some(false), Value::as_bool)
            .context("invalid Inkling loop mode")?;
        let effective_layers = passes
            .checked_sub(1)
            .and_then(|extra| {
                end.checked_sub(start)
                    .and_then(|span| extra.checked_mul(span))
            })
            .and_then(|added| self.layers.checked_add(added));
        ensure!(
            (varying || passes >= 2)
                && start < end
                && end <= self.layers
                && start.is_multiple_of(block)
                && end.is_multiple_of(block)
                && effective_layers.is_some_and(|total| total <= 512)
                && self.number("nextn_predict_layers", 0)? == 0,
            "invalid Inkling loop geometry"
        );
        let per_layer = self.windows(false)?;
        let base = self.sum_layers(per_layer.iter().copied().map(Ok))?;
        let loop_bytes = self.sum_layers(per_layer[start..end].iter().copied().map(Ok))?;
        base.checked_add(self.repeated(loop_bytes, (passes - 1) as u128, 1)?)
            .context("KV size overflow")
    }

    fn standard_cache(&self) -> Result<()> {
        ensure!(
            self.number("attention.sliding_window", 0)? == 0
                && self.number("attention.kv_lora_rank", 0)? == 0,
            "cache variant requires explicit KV geometry"
        );
        Ok(())
    }

    fn hy4_flash(&self) -> Result<u128> {
        let nextn = self.as_usize("nextn_predict_layers", 0)?;
        ensure!(nextn < self.layers, "invalid Hy4 Flash draft layer count");
        let trunk = self.layers - nextn;
        let sliding = mask(
            self.get("attention.sliding_window_pattern"),
            self.layers,
            false,
        )?;
        let indexed = mask(self.get("attention.indexer.types"), trunk, true)?;
        let heads = heads(self.get("attention.head_count_kv"), self.layers)?;
        let windows = sliding[..trunk].iter().filter(|&&flag| flag).count();
        let indexes = indexed.iter().filter(|&&flag| flag).count();
        ensure!(
            windows > 0
                && indexes > 0
                && sliding[..trunk]
                    .iter()
                    .zip(&indexed)
                    .all(|(&swa, &index)| !(swa && index)),
            "invalid Hy4 Flash cache masks"
        );
        ensure!(
            heads[..trunk].iter().all(|head| head.as_u64() == Some(1))
                && self.number("attention.indexer.kpool", 0)? >= 2,
            "invalid Hy4 Flash MLA geometry"
        );
        let key = self.pos("attention.key_length")?;
        let key_swa = self.number("attention.key_length_swa", key)?;
        ensure!(key_swa > 0, "invalid Hy4 Flash sliding key width");
        let index = u128::from(self.pos("attention.indexer.key_length")?) * 2;
        let full = self.repeated(self.context, self.slots, 1)?;
        let window = u128::from(self.pos("attention.sliding_window")?);
        let swa_raw = self
            .repeated(window, self.slots, 1)?
            .checked_add(self.microbatch)
            .context("KV size overflow")?;
        let swa = full.min(swa_raw).div_ceil(256) * 256;
        self.sum_layers([
            self.repeated(row(u128::from(key_swa), self.kind)?, swa, windows as u128),
            self.repeated(
                row(u128::from(key), self.kind)?,
                full,
                (trunk - windows) as u128,
            ),
            self.repeated(row(index, self.kind)?, full, indexes as u128),
        ])
    }

    fn ernie_ratios(&self) -> Result<&[Value]> {
        let ratios = self
            .get("attention.compress_ratios")
            .as_array()
            .filter(|v| {
                v.len() == self.layers && v.iter().all(|v| matches!(v.as_u64(), Some(0 | 128)))
            })
            .context("invalid ERNIE 5.5 compression ratios")?;
        ensure!(
            self.kind == 1 || ratios.iter().all(|v| v.as_u64() != Some(0)),
            "ERNIE 5.5 MLA requires an F16 cache"
        );
        Ok(ratios)
    }

    fn ernie(&self, ratios: &[Value]) -> Result<u128> {
        let draft = self.as_usize("nextn_predict_layers", 0)?;
        let heads = heads(self.get("attention.head_count_kv"), self.layers)?;
        ensure!(
            draft < self.layers && heads.iter().all(|head| head.as_u64() == Some(1)),
            "invalid ERNIE 5.5 KV geometry"
        );
        let trunk = &ratios[..self.layers - draft];
        let mla = trunk
            .iter()
            .filter(|ratio| ratio.as_u64() == Some(0))
            .count();
        let hca = trunk.len() - mla;
        let mla_width = u128::from(self.pos("attention.kv_lora_rank")?)
            + u128::from(self.pos("rope.dimension_count")?)
            + u128::from(self.pos("attention.indexer.key_length")?);
        let hca_width = u128::from(self.pos("attention.key_length_swa")?);
        let window = u128::from(self.pos("attention.sliding_window")?);
        let sliding = self.context.min(window + self.microbatch).div_ceil(256) * 256;
        let compressed = self.context.div_ceil(128).div_ceil(256) * 256;
        let per_slot = self.sum_layers([
            self.repeated(row(mla_width, self.kind)?, self.context, mla as u128),
            self.repeated(
                row(hca_width, self.kind)?,
                sliding + compressed,
                hca as u128,
            ),
        ])?;
        self.repeated(per_slot, self.slots, 1)
    }

    fn minimax(&self) -> Result<u128> {
        self.standard_cache()?;
        let heads = heads(self.get("attention.head_count_kv"), self.layers)?;
        let k = self.pos("attention.key_length")?;
        let v = self.pos("attention.value_length")?;
        let width = self.pos("attention.indexer.key_length")?;
        let sparse = if self.get("attention.indexer.types").is_null() {
            let dense = self.as_usize("leading_dense_block_count", 0)?;
            ensure!(dense <= self.layers, "invalid MiniMax layer count");
            self.layers - dense
        } else {
            mask(self.get("attention.indexer.types"), self.layers, true)?
                .into_iter()
                .filter(|&x| x)
                .count()
        };
        let main = self.sum_layers(heads.into_iter().map(|h| {
            self.cache_row(
                k,
                v,
                h.as_u64()
                    .filter(|&n| n > 0)
                    .context("invalid MiniMax KV heads")?,
            )
        }))?;
        main.checked_add(self.repeated(self.cache_row(width, v, 1)?, sparse as u128, 1)?)
            .context("KV size overflow")
    }

    fn qwen_hybrid(&self, flash: bool) -> Result<u128> {
        let draft = self.as_usize("nextn_predict_layers", 0)?;
        ensure!(draft < self.layers, "invalid Qwen draft layer count");
        let recurrent = if self.get("attention.recurrent_layers").is_null() {
            let interval = self.as_usize("full_attention_interval", 4)?;
            ensure!(interval > 0, "invalid Qwen full-attention interval");
            (1..=self.layers)
                .map(|layer| !layer.is_multiple_of(interval))
                .collect()
        } else {
            mask(self.get("attention.recurrent_layers"), self.layers, true)?
        };
        let heads = heads(self.get("attention.head_count_kv"), self.layers)?;
        let k = self.pos("attention.key_length")?;
        let v = self.pos("attention.value_length")?;
        let dense = recurrent
            .into_iter()
            .zip(heads)
            .take(self.layers - draft)
            .filter_map(|(recurrent, h)| (!recurrent).then_some(h))
            .collect::<Vec<_>>();
        let main = self.sum_layers(dense.iter().map(|h| {
            self.cache_row(
                k,
                v,
                h.as_u64()
                    .filter(|&n| n > 0)
                    .context("invalid Qwen KV heads")?,
            )
        }))?;
        if !flash {
            return Ok(main);
        }
        self.standard_cache()?;
        let width = self.pos("attention.indexer.key_length")?;
        let mut compressed = false;
        if let Some(value) = self.fields.get(&self.key("attention.compress_ratios")) {
            let ratios = value
                .as_array()
                .filter(|items| items.len() == self.layers)
                .context("invalid compression ratios")?;
            for ratio in ratios {
                compressed |= ratio.as_u64().context("invalid compression ratio")? > 0;
            }
        }
        let index = row(
            u128::from(width) * if compressed { 2 } else { 1 },
            self.kind,
        )?;
        main.checked_add(self.repeated(index, dense.len() as u128, 1)?)
            .context("KV size overflow")
    }

    fn deepseek41(&self) -> Result<u128> {
        let draft = self.as_usize("nextn_predict_layers", 0)?;
        ensure!(
            draft < self.layers,
            "invalid DeepSeek 4.1 draft layer count"
        );
        let trunk = self.layers - draft;
        let kv_rank = self.number("attention.kv_lora_rank", 0)?;
        let base_width = if kv_rank > 0 {
            kv_rank
        } else {
            self.pos("attention.key_length")?
        };
        let kv_width = u128::from(base_width) + u128::from(self.pos("rope.dimension_count")?);
        let index_width = u128::from(self.pos("attention.indexer.key_length")?);
        let per_layer = row(kv_width, self.kind)?
            .checked_add(row(index_width, self.kind)?)
            .context("KV row overflow")?;
        self.repeated(per_layer, self.context, self.slots * trunk as u128)
    }

    fn nemochonk(&self) -> Result<u128> {
        let nextn = self.as_usize("nextn_predict_layers", 0)?;
        ensure!(nextn < self.layers, "invalid NemoChonk draft layer count");
        let trunk = self.layers - nextn;
        let kv_heads = heads(self.get("attention.head_count_kv"), self.layers)?;
        let mut mqa_layers = 0usize;
        for head in &kv_heads[..trunk] {
            match head.as_u64() {
                Some(0) => {}
                Some(1) => mqa_layers += 1,
                _ => bail!("invalid NemoChonk head_count_kv entry"),
            }
        }
        ensure!(mqa_layers > 0, "NemoChonk requires at least one MQA layer");
        let k = self.pos("attention.key_length")?;
        let v = self.pos("attention.value_length")?;
        let idx_k = self.pos("attention.indexer.key_length")?;
        let per_layer = self
            .cache_row(k, v, 1)?
            .checked_add(row(u128::from(idx_k), self.kind)?)
            .context("KV row overflow")?;
        self.repeated(per_layer, self.context, self.slots * mqa_layers as u128)
    }
}

fn kv_bytes(model: &Model, fields: &Fields) -> Result<u64> {
    let arch = fields
        .get("general.architecture")
        .and_then(Value::as_str)
        .filter(|a| !a.is_empty())
        .context("GGUF architecture missing")?;
    if model.kind == Kind::Embedding {
        ensure!(
            arch == "qwen3" && uint(fields, "qwen3.embedding_length") == model.dimensions,
            "invalid Qwen3 embedding dimension"
        );
        let output = unsigned(fields, "qwen3.embedding_length_out", 0)?;
        ensure!(
            (output == 0 || Some(output) == model.dimensions)
                && uint(fields, "qwen3.pooling_type") == Some(3)
                && fields
                    .get("qwen3.attention.causal")
                    .is_none_or(|v| v.as_bool() == Some(true)),
            "expected causal Qwen3 LAST pooling and matching output dimensions"
        );
    }
    let prefix = format!("{arch}.");
    let layers = usize::try_from(positive(fields, &format!("{prefix}block_count"))?)?;
    ensure!(
        layers <= 200_000 && model.context <= positive(fields, &format!("{prefix}context_length"))?,
        "invalid GGUF layer or context geometry"
    );
    let geometry = Geometry {
        fields,
        prefix,
        layers,
        context: model.context.into(),
        slots: model.slots.into(),
        microbatch: model.microbatch.unwrap_or(256).into(),
        kind: match model.cache {
            Cache::F16 => 1,
            Cache::Q4 | Cache::K4V3 | Cache::K4V2 => 39,
            Cache::Q8 => 8,
        },
    };
    let ernie_ratios = if arch == "ernie5_5" {
        Some(geometry.ernie_ratios()?)
    } else {
        None
    };
    let bytes = if let Some(layout) = &model.kv_layout {
        ensure!(
            !layout.is_empty() && layout.len() <= layers,
            "invalid explicit KV layout"
        );
        let mut seen = HashSet::new();
        geometry.sum_layers(layout.iter().map(|entry| {
            ensure!(
                entry.layer < layers as u64
                    && seen.insert(entry.layer)
                    && entry.cells > 0
                    && (entry.k != 0 || entry.v != 0),
                "invalid KV layer"
            );
            geometry.repeated(
                geometry.cache_row(entry.k, entry.v, 1)?,
                entry.cells.into(),
                1,
            )
        }))?
    } else {
        match arch {
            "gemma4" => geometry.repeated(
                geometry.sum_layers(geometry.windows(true)?.into_iter().map(Ok))?,
                geometry.slots,
                1,
            )?,
            "inkling2" => geometry.repeated(
                geometry.sum_layers(geometry.windows(false)?.into_iter().map(Ok))?,
                geometry.slots,
                1,
            )?,
            "inkling2_loop" => geometry.repeated(geometry.inkling()?, geometry.slots, 1)?,
            "hy_v4_flash" => geometry.hy4_flash()?,
            "ernie5_5" => geometry.ernie(ernie_ratios.context("missing ERNIE 5.5 ratios")?)?,
            "minimax-m3" => {
                geometry.repeated(geometry.minimax()?, geometry.context, geometry.slots)?
            }
            "qwen35" | "qwen4exp" => geometry.repeated(
                geometry.qwen_hybrid(arch == "qwen4exp")?,
                geometry.context,
                geometry.slots,
            )?,
            "deepseek41" => geometry.deepseek41()?,
            "nemochonk" => geometry.nemochonk()?,
            "llama" | "qwen2" | "qwen3" | "qwen3moe" => {
                geometry.standard_cache()?;
                let heads = geometry.pos("attention.head_count")?;
                let kv = geometry.number("attention.head_count_kv", heads)?;
                let size = geometry.pos("embedding_length")?;
                ensure!(kv > 0 && size.is_multiple_of(heads), "invalid GQA geometry");
                let k = geometry.number("attention.key_length", size / heads)?;
                let v = geometry.number("attention.value_length", size / heads)?;
                geometry.repeated(
                    geometry.cache_row(k, v, kv)?,
                    geometry.context,
                    geometry.slots * layers as u128,
                )?
            }
            _ => bail!("architecture requires explicit KV geometry"),
        }
    };
    Ok(u64::try_from(bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_small_kv_bytes_accounts_for_swa_and_full_layers() -> Result<()> {
        let model: Model = serde_json::from_value(json!({
            "id": "inkling-2-small",
            "kind": "generation",
            "context": 32768,
            "slots": 1,
            "cache": "q8",
            "microbatch": 256,
            "files": []
        }))?;
        let sw_pattern: Vec<bool> = (0..48).map(|l| (l % 6) != 5).collect();
        let mut fields = Fields::new();
        fields.insert("general.architecture".into(), json!("inkling2"));
        fields.insert("inkling2.block_count".into(), json!(48));
        fields.insert("inkling2.context_length".into(), json!(1_048_576));
        fields.insert("inkling2.attention.head_count_kv".into(), json!(8));
        fields.insert("inkling2.attention.key_length".into(), json!(128));
        fields.insert("inkling2.attention.value_length".into(), json!(128));
        fields.insert("inkling2.attention.sliding_window".into(), json!(1024));
        fields.insert(
            "inkling2.attention.sliding_window_pattern".into(),
            json!(sw_pattern),
        );
        let bytes = kv_bytes(&model, &fields)?;
        assert_eq!(bytes, 681_836_544);
        Ok(())
    }

    #[test]
    fn deepseek41_kv_bytes_accounts_for_mla_and_indexer() -> Result<()> {
        let model: Model = serde_json::from_value(json!({
            "id": "deepseek-4-1-flash",
            "kind": "generation",
            "context": 32768,
            "slots": 1,
            "cache": "q8",
            "microbatch": 256,
            "files": []
        }))?;
        let mut fields = Fields::new();
        fields.insert("general.architecture".into(), json!("deepseek41"));
        fields.insert("deepseek41.block_count".into(), json!(40));
        fields.insert("deepseek41.context_length".into(), json!(131_072));
        fields.insert("deepseek41.attention.key_length".into(), json!(512));
        fields.insert("deepseek41.rope.dimension_count".into(), json!(64));
        fields.insert("deepseek41.attention.indexer.key_length".into(), json!(128));
        let bytes = kv_bytes(&model, &fields)?;
        assert_eq!(bytes, 980_418_560);
        Ok(())
    }

    #[test]
    fn nemochonk_kv_bytes_accounts_for_mqa_and_indexer() -> Result<()> {
        let model: Model = serde_json::from_value(json!({
            "id": "nemochonk-nano-95b-a7b-preview",
            "kind": "generation",
            "context": 32768,
            "slots": 1,
            "cache": "q8",
            "microbatch": 256,
            "files": []
        }))?;
        let mut head_count_kv = vec![0u32; 41];
        for idx in [3usize, 7, 12, 17, 22, 27, 32, 36, 40] {
            head_count_kv[idx] = 1;
        }
        let mut fields = Fields::new();
        fields.insert("general.architecture".into(), json!("nemochonk"));
        fields.insert("nemochonk.block_count".into(), json!(41));
        fields.insert("nemochonk.nextn_predict_layers".into(), json!(1));
        fields.insert("nemochonk.context_length".into(), json!(1_048_576));
        fields.insert(
            "nemochonk.attention.head_count_kv".into(),
            json!(head_count_kv),
        );
        fields.insert("nemochonk.attention.key_length".into(), json!(256));
        fields.insert("nemochonk.attention.value_length".into(), json!(256));
        fields.insert("nemochonk.attention.indexer.key_length".into(), json!(128));
        let bytes = kv_bytes(&model, &fields)?;
        assert_eq!(bytes, 178_257_920);
        Ok(())
    }

    #[test]
    fn nemochonk_flash_kv_bytes_accounts_for_mqa_and_indexer() -> Result<()> {
        let model: Model = serde_json::from_value(json!({
            "id": "nemochonk-flash-422b-a24b-preview",
            "kind": "generation",
            "context": 32768,
            "slots": 1,
            "cache": "q8",
            "microbatch": 256,
            "files": []
        }))?;
        let mut head_count_kv = vec![0u32; 52];
        for idx in [3usize, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48] {
            head_count_kv[idx] = 1;
        }
        let mut fields = Fields::new();
        fields.insert("general.architecture".into(), json!("nemochonk"));
        fields.insert("nemochonk.block_count".into(), json!(52));
        fields.insert("nemochonk.nextn_predict_layers".into(), json!(0));
        fields.insert("nemochonk.context_length".into(), json!(1_048_576));
        fields.insert(
            "nemochonk.attention.head_count_kv".into(),
            json!(head_count_kv),
        );
        fields.insert("nemochonk.attention.key_length".into(), json!(256));
        fields.insert("nemochonk.attention.value_length".into(), json!(256));
        fields.insert("nemochonk.attention.indexer.key_length".into(), json!(128));
        let bytes = kv_bytes(&model, &fields)?;
        // 12 trunk MQA+DSA layers * 32768 cells * (272 + 272 + 136) B = 267,386,880 B
        assert_eq!(bytes, 267_386_880);
        Ok(())
    }
}
