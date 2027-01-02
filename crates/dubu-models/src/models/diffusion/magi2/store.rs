use super::cpu::sinkhorn_knopp_into;
use super::*;

/// Checkpoint schema flavor detected from safetensors keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2CheckpointSchema {
    /// Release `sand-ai/MAGI-2` (`mhc_attn.{proj.weight,bias}`, `W_gate_up`, `router.weight`).
    Release,
    /// Preview `sand-ai/MAGI-2-preview` (`mhc_alpha_*`, `W_gate`/`W_up`, `moe_mlp.gate`).
    Preview,
}

/// Memory residency tier for MoE expert shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2ExpertTier {
    /// Resident in GPU / UMA memory.
    UmaResident,
    /// Pinned/paged in host RAM.
    HostPaged,
    /// Streamed on demand from local NVMe/SSD.
    SsdStreamed,
}

/// Placement plan for a single MoE layer's expert weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2LayerTierPlan {
    pub layer_idx: usize,
    pub tier: Magi2ExpertTier,
    pub estimated_bytes: u64,
}

/// Sharded safetensors weight store supporting `model.safetensors.index.json` inspection,
/// release vs preview schema detection, and UMA/host/SSD tiered expert placement.
#[derive(Debug, Clone)]
pub struct Magi2WeightStore {
    pub root: PathBuf,
    pub schema: Magi2CheckpointSchema,
    pub shard_files: Vec<String>,
    pub weight_map: BTreeMap<String, String>,
    pub layer_count: usize,
    pub moe_layers: Vec<usize>,
    header_cache: BTreeMap<String, (u64, BTreeMap<String, StTensorMeta>)>,
}

impl Magi2WeightStore {
    /// Inspect a checkpoint directory containing `model.safetensors.index.json`
    /// (or a single `model.safetensors`). Reads only JSON headers.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut weight_map = BTreeMap::new();
        let mut shard_set = BTreeSet::new();

        if index_path.is_file() {
            let raw = std::fs::read_to_string(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            let wm = val
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .context("missing weight_map in safetensors index")?;
            for (k, v) in wm {
                if let Some(shard) = v.as_str() {
                    weight_map.insert(k.clone(), shard.to_owned());
                    shard_set.insert(shard.to_owned());
                }
            }
        } else {
            let single = dir.join("model.safetensors");
            ensure!(
                single.is_file(),
                "neither model.safetensors.index.json nor model.safetensors found in {}",
                dir.display()
            );
            let (_, tensors) = read_safetensors_header(&single)?;
            for k in tensors.keys() {
                weight_map.insert(k.clone(), "model.safetensors".to_owned());
            }
            shard_set.insert("model.safetensors".to_owned());
        }

        let schema = if weight_map.keys().any(|k| k.contains("mhc_alpha_pre_attn")) {
            Magi2CheckpointSchema::Preview
        } else {
            Magi2CheckpointSchema::Release
        };

        let mut layers = BTreeSet::new();
        let mut moe_set = BTreeSet::new();
        for key in weight_map.keys() {
            if let Some(rest) = key.strip_prefix("block.layers.")
                && let Some((idx_s, tail)) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                layers.insert(idx);
                if tail.contains("moe_mlp.") {
                    moe_set.insert(idx);
                }
            }
        }

        Ok(Self {
            root: dir.to_path_buf(),
            schema,
            shard_files: shard_set.into_iter().collect(),
            weight_map,
            layer_count: layers.len(),
            moe_layers: moe_set.into_iter().collect(),
            header_cache: BTreeMap::new(),
        })
    }

    pub fn shard_for(&self, tensor_name: &str) -> Option<&str> {
        self.weight_map.get(tensor_name).map(String::as_str)
    }

    /// Read and cache the header of the shard holding `tensor_name`.
    pub fn tensor_meta(&mut self, tensor_name: &str) -> Result<(PathBuf, u64, StTensorMeta)> {
        let shard = self
            .weight_map
            .get(tensor_name)
            .with_context(|| format!("missing tensor '{tensor_name}' in MAGI-2 weight map"))?
            .clone();
        let shard_path = self.root.join(&shard);
        if !self.header_cache.contains_key(&shard) {
            let parsed = read_safetensors_header(&shard_path)?;
            self.header_cache.insert(shard.clone(), parsed);
        }
        let (base, map) = self
            .header_cache
            .get(&shard)
            .with_context(|| format!("missing cached header for {shard}"))?;
        let meta = map
            .get(tensor_name)
            .with_context(|| format!("missing '{tensor_name}' inside shard {shard}"))?
            .clone();
        Ok((shard_path, *base, meta))
    }

    /// Compute a tiered residency plan for MoE layers across UMA, host RAM, and SSD.
    pub fn plan_expert_tiers(
        &self,
        uma_budget_bytes: u64,
        host_budget_bytes: u64,
        bytes_per_moe_layer: u64,
    ) -> Vec<Magi2LayerTierPlan> {
        let mut uma_used = 0u64;
        let mut host_used = 0u64;
        let mut plans = Vec::with_capacity(self.moe_layers.len());
        for &layer_idx in &self.moe_layers {
            let tier = if uma_used.saturating_add(bytes_per_moe_layer) <= uma_budget_bytes {
                uma_used = uma_used.saturating_add(bytes_per_moe_layer);
                Magi2ExpertTier::UmaResident
            } else if host_used.saturating_add(bytes_per_moe_layer) <= host_budget_bytes {
                host_used = host_used.saturating_add(bytes_per_moe_layer);
                Magi2ExpertTier::HostPaged
            } else {
                Magi2ExpertTier::SsdStreamed
            };
            plans.push(Magi2LayerTierPlan {
                layer_idx,
                tier,
                estimated_bytes: bytes_per_moe_layer,
            });
        }
        plans
    }

    /// Read a tensor's raw bytes from disk using its indexed shard offset.
    pub fn read_raw(&mut self, tensor_name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (path, base, meta) = self.tensor_meta(tensor_name)?;
        let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let raw = crate::models::diffusion::gpu_ops::read_st_raw_bytes(&mut f, base, &meta)?;
        Ok((meta, raw))
    }
}

#[derive(Debug, Clone)]
pub struct Magi2MhcWeights {
    pub num_stream: usize,
    pub proj: GroupedLinear,
    pub bias: Vec<f32>,
}

impl Magi2MhcWeights {
    pub fn pre(
        &self,
        streams: &[f32],
        rows: usize,
        c: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let n = self.num_stream;
        let width = n * c;
        let normed = magi2_rms_norm_cpu(streams, rows, width, None, sizes, MAGI2_NORM_EPS)?;
        let h_raw = self.proj.forward(&normed, rows, sizes)?;
        let h_dim = 2 * n + n * n;
        ensure!(
            self.bias.len() == h_dim,
            "mHC bias len mismatch ({} != {h_dim})",
            self.bias.len()
        );
        ensure!(
            h_raw.len() == rows.checked_mul(h_dim).context("mHC h_raw size overflow")?,
            "mHC h_raw len mismatch"
        );
        let mut h_post = vec![0.0f32; rows * n];
        let mut h_res = vec![0.0f32; rows * n * n];
        let mut mixed = vec![0.0f32; rows * c];
        let mut pre_s = vec![0.0f32; n];
        let mut res_logits = vec![0.0f32; n * n];
        let mut m = vec![0.0f32; n * n];

        for t in 0..rows {
            let row = &h_raw[t * h_dim..(t + 1) * h_dim];
            for i in 0..n {
                pre_s[i] = sigmoid(row[i] + self.bias[i]);
                h_post[t * n + i] = 2.0 * sigmoid(row[n + i] + self.bias[n + i]);
            }
            for i in 0..n * n {
                res_logits[i] = row[2 * n + i] + self.bias[2 * n + i];
            }
            sinkhorn_knopp_into(&res_logits, &mut m, n, SINKHORN_ITERS)?;
            h_res[t * n * n..(t + 1) * n * n].copy_from_slice(&m);
            for j in 0..c {
                let mut acc = 0.0f32;
                for i in 0..n {
                    acc += pre_s[i] * streams[(t * n + i) * c + j];
                }
                mixed[t * c + j] = acc;
            }
        }
        Ok((h_post, h_res, mixed))
    }

    pub fn post(
        streams: &[f32],
        branch_out: &[f32],
        h_post: &[f32],
        h_res: &[f32],
        rows: usize,
        n: usize,
        c: usize,
    ) -> Vec<f32> {
        let mut next = vec![0.0f32; rows * n * c];
        for t in 0..rows {
            let m = &h_res[t * n * n..(t + 1) * n * n];
            for i in 0..n {
                let hp = h_post[t * n + i];
                for j in 0..c {
                    let mut acc = hp * branch_out[t * c + j];
                    for k in 0..n {
                        acc += m[i * n + k] * streams[(t * n + k) * c + j];
                    }
                    next[(t * n + i) * c + j] = acc;
                }
            }
        }
        next
    }
}

#[derive(Debug, Clone)]
pub struct Magi2AttentionWeights {
    pub pre_norm: Vec<f32>,
    pub linear_g: GroupedLinear,
    pub linear_qkv: GroupedLinear,
    pub linear_proj: GroupedLinear,
    pub sinks: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Magi2DenseMlpWeights {
    pub pre_norm: Vec<f32>,
    pub gate_up_proj: GroupedLinear,
    pub down_proj: GroupedLinear,
}

#[derive(Debug, Clone)]
pub struct Magi2MoeLayerWeights {
    pub pre_norm: Vec<f32>,
    pub split_linear: GroupedLinear,
    pub merge_linear: GroupedLinear,
    /// `[num_heads * num_experts, d_head]`
    pub router_weight: Vec<f32>,
    /// `[num_heads * num_experts]`
    pub expert_bias: Vec<f32>,
    /// `[num_heads * num_experts, 2 * d_expert, d_head]` (gate rows then up rows).
    pub w_gate_up: Vec<f32>,
    /// `[num_heads * num_experts, d_head, d_expert]`
    pub w_down: Vec<f32>,
    pub shared_gate_up_proj: GroupedLinear,
    pub shared_down_proj: GroupedLinear,
    pub modality_gate_up_proj: GroupedLinear,
    pub modality_down_proj: GroupedLinear,
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Magi2MlpWeights {
    Dense(Magi2DenseMlpWeights),
    Moe(Magi2MoeLayerWeights),
}

#[derive(Debug, Clone)]
pub struct Magi2LayerWeights {
    pub attention: Magi2AttentionWeights,
    pub mlp: Magi2MlpWeights,
    pub mhc_attn: Magi2MhcWeights,
    pub mhc_mlp: Magi2MhcWeights,
}

#[derive(Debug, Clone)]
pub struct Magi2Weights {
    pub video_embedder_w: Vec<f32>,
    pub video_embedder_b: Vec<f32>,
    pub audio_embedder_w: Vec<f32>,
    pub audio_embedder_b: Vec<f32>,
    pub text_embedder_w: Vec<f32>,
    pub text_embedder_b: Vec<f32>,
    pub final_linear_video: Vec<f32>,
    pub final_linear_audio: Vec<f32>,
    pub layers: Vec<Magi2LayerWeights>,
}
