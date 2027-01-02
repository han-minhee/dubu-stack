use super::TransformerModel;
#[cfg(feature = "model-nemochonk")]
use crate::models::arch::nemochonk::{NemoChonkAttnWeights, NemoChonkFfnWeights};
#[cfg(feature = "model-qwen4")]
use crate::models::arch::qwen4::Qwen4AttnWeights;
use crate::models::config::{ModelError, Result};
use crate::models::lora::HostLoraPair;
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{FfnWeights, ModelWeightsVariant};
use serde::{Deserialize, Serialize};

/// Description of one modifiable linear projection exposed to Heretic (ARA / MPOA).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HereticTargetSpec {
    pub layer_idx: usize,
    pub component: String,
    pub tensor_name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    #[serde(default)]
    pub tp_col_sharded: bool,
}

fn push_target(
    out: &mut Vec<HereticTargetSpec>,
    layer_idx: usize,
    component: &str,
    tensor_name: String,
    mat: &WeightMatrix,
    tp_col_sharded: bool,
) {
    out.push(HereticTargetSpec {
        layer_idx,
        component: component.to_owned(),
        tensor_name,
        in_dim: mat.cols(),
        out_dim: mat.rows(),
        tp_col_sharded,
    });
}

impl TransformerModel {
    /// Whether `tensor_name` is column-sharded (row-parallel) across active TP ranks.
    pub fn is_heretic_target_tp_col_sharded(&self, tensor_name: &str) -> bool {
        let Some(d) = self.dist.as_ref() else {
            return false;
        };
        if !d.is_tp() || d.world_size() <= 1 {
            return false;
        }
        if tensor_name.ends_with(".ffn_latent_up.weight") {
            return false;
        }
        tensor_name.ends_with(".attn_output.weight")
            || tensor_name.ends_with(".ffn_down.weight")
            || tensor_name.ends_with(".ffn_down_shexp.weight")
            || tensor_name.ends_with(".ssm_out.weight")
    }

    /// Slice a full unsharded [`HostLoraPair`] along `in_dim` for this rank when row-parallel under TP.
    pub fn slice_host_lora_pair_for_tp(&self, pair: &HostLoraPair) -> Result<HostLoraPair> {
        if !self.is_heretic_target_tp_col_sharded(&pair.target) {
            return Ok(pair.clone());
        }
        let d = self
            .dist
            .as_ref()
            .expect("checked in is_heretic_target_tp_col_sharded");
        let rank = d.rank();
        let ws = d.world_size();
        if !pair.in_dim.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "LoRA target {} in_dim={} not divisible by TP world_size={ws}",
                pair.target, pair.in_dim
            )));
        }
        let local_in = pair.in_dim / ws;
        let col0 = rank * local_in;
        let mut a_local = Vec::with_capacity(pair.r * local_in);
        for row in 0..pair.r {
            let start = row * pair.in_dim + col0;
            a_local.extend_from_slice(&pair.a_f32[start..start + local_in]);
        }
        Ok(HostLoraPair {
            target: pair.target.clone(),
            r: pair.r,
            in_dim: local_in,
            out_dim: pair.out_dim,
            alpha: pair.alpha,
            use_rslora: pair.use_rslora,
            a_f32: a_local,
            b_f32: pair.b_f32.clone(),
        })
    }

    /// Enumerate all Heretic-modifiable linear projections (`attn.o_proj`, `mlp.down_proj`).
    pub fn heretic_targets(&self) -> Vec<HereticTargetSpec> {
        let mut out = Vec::new();
        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                for (local_l, layer) in self.weights.layers.iter().enumerate() {
                    let l = self.weights.layer_offset + local_l;
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(
                        &mut out,
                        l,
                        "attn.o_proj",
                        wo_name,
                        &layer.o_proj,
                        wo_sharded,
                    );
                    if let FfnWeights::Dense { down, .. } = &layer.ffn {
                        let dn_name = format!("blk.{l}.ffn_down.weight");
                        let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                        push_target(&mut out, l, "mlp.down_proj", dn_name, down, dn_sharded);
                    }
                }
            }
            #[cfg(feature = "model-muse-glimmer")]
            ModelWeightsVariant::MuseGlimmer(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(&mut out, l, "attn.o_proj", wo_name, &layer.wo, wo_sharded);
                    let dn_name = format!("blk.{l}.ffn_down.weight");
                    let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                    push_target(
                        &mut out,
                        l,
                        "mlp.down_proj",
                        dn_name,
                        &layer.ffn_down,
                        dn_sharded,
                    );
                }
            }
            #[cfg(feature = "model-nemochonk")]
            ModelWeightsVariant::NemoChonk(w) => {
                for layer in &w.layers {
                    let l = layer.global_layer_idx;
                    let wo = match &layer.attn {
                        NemoChonkAttnWeights::Gdp { wo, .. }
                        | NemoChonkAttnWeights::Mqa { wo, .. } => wo,
                    };
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(&mut out, l, "attn.o_proj", wo_name, wo, wo_sharded);
                    match &layer.ffn {
                        Some(NemoChonkFfnWeights::Dense { down, .. }) => {
                            let dn_name = format!("blk.{l}.ffn_down.weight");
                            let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                            push_target(&mut out, l, "mlp.down_proj", dn_name, down, dn_sharded);
                        }
                        Some(NemoChonkFfnWeights::LatentMoe {
                            shexp_down,
                            latent_up,
                            ..
                        }) => {
                            let sh_name = format!("blk.{l}.ffn_down_shexp.weight");
                            let sh_sharded = self.is_heretic_target_tp_col_sharded(&sh_name);
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                sh_name,
                                shexp_down,
                                sh_sharded,
                            );
                            let up_name = format!("blk.{l}.ffn_latent_up.weight");
                            let up_sharded = self.is_heretic_target_tp_col_sharded(&up_name);
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                up_name,
                                latent_up,
                                up_sharded,
                            );
                        }
                        None => {}
                    }
                }
            }
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    match &layer.attn {
                        Qwen4AttnWeights::Linear { ssm_out, .. } => {
                            let name = format!("blk.{l}.ssm_out.weight");
                            let sharded = self.is_heretic_target_tp_col_sharded(&name);
                            push_target(&mut out, l, "attn.o_proj", name, ssm_out, sharded);
                        }
                        Qwen4AttnWeights::Qsa { wo, .. } => {
                            let name = format!("blk.{l}.attn_output.weight");
                            let sharded = self.is_heretic_target_tp_col_sharded(&name);
                            push_target(&mut out, l, "attn.o_proj", name, wo, sharded);
                        }
                    }
                    if let Some(sh) = &layer.ffn.shared {
                        let name = format!("blk.{l}.ffn_down_shexp.weight");
                        let sharded = self.is_heretic_target_tp_col_sharded(&name);
                        push_target(&mut out, l, "mlp.down_proj", name, &sh.down, sharded);
                    }
                }
            }
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(&mut out, l, "attn.o_proj", wo_name, &layer.wo, wo_sharded);
                    if let Some((_, _, dd)) = &layer.ffn_dense_mlp {
                        let dn_name = format!("blk.{l}.ffn_down.weight");
                        let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                        push_target(&mut out, l, "mlp.down_proj", dn_name, dd, dn_sharded);
                    }
                }
            }
            #[cfg(feature = "model-ling3")]
            ModelWeightsVariant::Ling3(w) => {
                let layer_offset = self
                    .dist
                    .as_ref()
                    .filter(|d| d.is_pp())
                    .map_or(0, |d| d.layer_range.start);
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = layer_offset + local_l;
                    let wo = match &layer.attn {
                        crate::models::arch::ling3::Ling3AttnWeights::Kda(k) => &k.wo,
                        crate::models::arch::ling3::Ling3AttnWeights::Csa(c) => &c.wo,
                    };
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(&mut out, l, "attn.o_proj", wo_name, wo, wo_sharded);
                    match &layer.ffn {
                        crate::models::arch::ling3::Ling3FfnWeights::Dense { down, .. } => {
                            let dn_name = format!("blk.{l}.ffn_down.weight");
                            let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                            push_target(&mut out, l, "mlp.down_proj", dn_name, down, dn_sharded);
                        }
                        crate::models::arch::ling3::Ling3FfnWeights::Moe {
                            shexp_down: Some(sd),
                            ..
                        } => {
                            let sh_name = format!("blk.{l}.ffn_down_shexp.weight");
                            let sh_sharded = self.is_heretic_target_tp_col_sharded(&sh_name);
                            push_target(&mut out, l, "mlp.down_proj", sh_name, sd, sh_sharded);
                        }
                        _ => {}
                    }
                }
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        out
    }

    /// Whether `forward_decode_batch_logits_gpu_with_lora` applies runtime LoRA for this arch.
    pub fn supports_decode_batch_lora(&self) -> bool {
        match self.weights.variant {
            ModelWeightsVariant::Standard => true,
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(_) => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    fn find_heretic_weight(&self, tensor_name: &str) -> Option<&WeightMatrix> {
        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                for (local_l, layer) in self.weights.layers.iter().enumerate() {
                    let l = self.weights.layer_offset + local_l;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(&layer.o_proj);
                    }
                    if let FfnWeights::Dense { down, .. } = &layer.ffn
                        && tensor_name == format!("blk.{l}.ffn_down.weight")
                    {
                        return Some(down);
                    }
                }
            }
            #[cfg(feature = "model-muse-glimmer")]
            ModelWeightsVariant::MuseGlimmer(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(&layer.wo);
                    }
                    if tensor_name == format!("blk.{l}.ffn_down.weight") {
                        return Some(&layer.ffn_down);
                    }
                }
            }
            #[cfg(feature = "model-nemochonk")]
            ModelWeightsVariant::NemoChonk(w) => {
                for layer in &w.layers {
                    let l = layer.global_layer_idx;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(match &layer.attn {
                            NemoChonkAttnWeights::Gdp { wo, .. }
                            | NemoChonkAttnWeights::Mqa { wo, .. } => wo,
                        });
                    }
                    match &layer.ffn {
                        Some(NemoChonkFfnWeights::Dense { down, .. })
                            if tensor_name == format!("blk.{l}.ffn_down.weight") =>
                        {
                            return Some(down);
                        }
                        Some(NemoChonkFfnWeights::LatentMoe {
                            shexp_down,
                            latent_up,
                            ..
                        }) => {
                            if tensor_name == format!("blk.{l}.ffn_down_shexp.weight") {
                                return Some(shexp_down);
                            }
                            if tensor_name == format!("blk.{l}.ffn_latent_up.weight") {
                                return Some(latent_up);
                            }
                        }
                        _ => {}
                    }
                }
            }
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    match &layer.attn {
                        Qwen4AttnWeights::Linear { ssm_out, .. }
                            if tensor_name == format!("blk.{l}.ssm_out.weight") =>
                        {
                            return Some(ssm_out);
                        }
                        Qwen4AttnWeights::Qsa { wo, .. }
                            if tensor_name == format!("blk.{l}.attn_output.weight") =>
                        {
                            return Some(wo);
                        }
                        _ => {}
                    }
                    if let Some(sh) = &layer.ffn.shared
                        && tensor_name == format!("blk.{l}.ffn_down_shexp.weight")
                    {
                        return Some(&sh.down);
                    }
                }
            }
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(&layer.wo);
                    }
                    if let Some((_, _, dd)) = &layer.ffn_dense_mlp
                        && tensor_name == format!("blk.{l}.ffn_down.weight")
                    {
                        return Some(dd);
                    }
                }
            }
            #[cfg(feature = "model-ling3")]
            ModelWeightsVariant::Ling3(w) => {
                let layer_offset = self
                    .dist
                    .as_ref()
                    .filter(|d| d.is_pp())
                    .map_or(0, |d| d.layer_range.start);
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = layer_offset + local_l;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(match &layer.attn {
                            crate::models::arch::ling3::Ling3AttnWeights::Kda(k) => &k.wo,
                            crate::models::arch::ling3::Ling3AttnWeights::Csa(c) => &c.wo,
                        });
                    }
                    match &layer.ffn {
                        crate::models::arch::ling3::Ling3FfnWeights::Dense { down, .. }
                            if tensor_name == format!("blk.{l}.ffn_down.weight") =>
                        {
                            return Some(down);
                        }
                        crate::models::arch::ling3::Ling3FfnWeights::Moe {
                            shexp_down: Some(sd),
                            ..
                        } if tensor_name == format!("blk.{l}.ffn_down_shexp.weight") => {
                            return Some(sd);
                        }
                        _ => {}
                    }
                }
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        None
    }

    /// Dequantize a modifiable target matrix to standard-space row-major `[out_dim, in_dim]` `f32`.
    pub fn dequantize_heretic_target(&self, tensor_name: &str) -> Result<(usize, usize, Vec<f32>)> {
        let mat = self.find_heretic_weight(tensor_name).ok_or_else(|| {
            ModelError::Unsupported(format!("Heretic target weight not found: {tensor_name}"))
        })?;
        let vals = mat.to_host_f32(&self.dev)?;
        Ok((mat.rows(), mat.cols(), vals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::config::{ModelArch, ModelConfig};
    use crate::models::lora::{LoraAdapter, LoraDtype, LoraExecMode, LoraRuntimeContext};
    use crate::models::scope::ScopedForwardOptions;
    use crate::models::scratch::ExecutionScratch;
    use crate::models::weights::LoadOptions;
    use dubu_core::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use std::collections::HashMap;
    use std::path::PathBuf;

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        fn f32(&mut self, scale: f32) -> f32 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        }

        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.f32(scale)).collect()
        }

        fn norm_vec(&mut self, len: usize) -> Vec<f32> {
            (0..len)
                .map(|_| 0.8 + 0.4 * ((self.next_u32() as f32) / (u32::MAX as f32)))
                .collect()
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    struct TempFile(PathBuf);

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    struct SyntheticGemma4Fixture {
        _guard: TempFile,
        gguf: GgufFile,
        cfg: ModelConfig,
        matrices: HashMap<String, (usize, usize, Vec<f32>)>,
    }

    fn build_gemma4_fixture(
        tag: &str,
        seed: u64,
        with_moe: bool,
        overrides: &HashMap<String, Vec<f32>>,
    ) -> SyntheticGemma4Fixture {
        let mut rng = Rng::new(seed);
        let h = 16usize;
        let vocab = 24usize;
        let n_layers = 2usize;
        let nh = 2usize;
        let nkv_swa = 2usize;
        let nkv_glob = 1usize;
        let hd_swa = 16usize;
        let hd_glob = 32usize;
        let rot_glob = 16usize;
        let dense_inter = 12usize;
        let e_inter = 8usize;
        let n_experts = 4usize;

        let mut kvs: Vec<(String, GgufValue)> = vec![
            (
                "general.architecture".into(),
                GgufValue::String("gemma4".into()),
            ),
            ("gemma4.block_count".into(), GgufValue::U32(n_layers as u32)),
            ("gemma4.embedding_length".into(), GgufValue::U32(h as u32)),
            (
                "gemma4.feed_forward_length".into(),
                GgufValue::U32(dense_inter as u32),
            ),
            (
                "gemma4.attention.head_count".into(),
                GgufValue::U32(nh as u32),
            ),
            (
                "gemma4.attention.head_count_kv".into(),
                GgufValue::U32(nkv_swa as u32),
            ),
            (
                "gemma4.attention.head_count_kv_global".into(),
                GgufValue::U32(nkv_glob as u32),
            ),
            (
                "gemma4.attention.key_length".into(),
                GgufValue::U32(hd_glob as u32),
            ),
            (
                "gemma4.attention.key_length_swa".into(),
                GgufValue::U32(hd_swa as u32),
            ),
            (
                "gemma4.rope.dimension_count".into(),
                GgufValue::U32(rot_glob as u32),
            ),
            ("gemma4.rope.freq_base".into(), GgufValue::F32(1_000_000.0)),
            ("gemma4.rope.freq_base_swa".into(), GgufValue::F32(10_000.0)),
            (
                "gemma4.attention.layer_norm_rms_epsilon".into(),
                GgufValue::F32(1e-6),
            ),
            ("gemma4.attention.scale".into(), GgufValue::F32(1.0)),
            (
                "gemma4.final_logit_softcapping".into(),
                GgufValue::F32(30.0),
            ),
            (
                "gemma4.attention.sliding_window_pattern".into(),
                GgufValue::Array(vec![GgufValue::Bool(true), GgufValue::Bool(false)]),
            ),
            ("gemma4.attention.sliding_window".into(), GgufValue::U32(4)),
            (
                "gemma4.attention.shared_kv_layers".into(),
                GgufValue::U32(0),
            ),
        ];
        if with_moe {
            kvs.push((
                "gemma4.expert_feed_forward_length".into(),
                GgufValue::U32(e_inter as u32),
            ));
            kvs.push((
                "gemma4.expert_count".into(),
                GgufValue::U32(n_experts as u32),
            ));
            kvs.push(("gemma4.expert_used_count".into(), GgufValue::U32(2)));
        }

        struct GgufFixtureBuilder<'a> {
            tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
            matrices: HashMap<String, (usize, usize, Vec<f32>)>,
            overrides: &'a HashMap<String, Vec<f32>>,
        }
        impl<'a> GgufFixtureBuilder<'a> {
            fn push_vec(&mut self, name: String, v: &[f32]) {
                self.tensors
                    .push((name, vec![v.len()], GgmlType::F32, f32_bytes(v)));
            }
            fn push_mat(
                &mut self,
                name: String,
                cols: usize,
                rows: usize,
                r: &mut Rng,
                scale: f32,
            ) {
                let mut data = r.vec(rows * cols, scale);
                if let Some(ov) = self.overrides.get(&name) {
                    assert_eq!(ov.len(), data.len());
                    data = ov.clone();
                }
                self.tensors.push((
                    name.clone(),
                    vec![cols, rows],
                    GgmlType::F32,
                    f32_bytes(&data),
                ));
                self.matrices.insert(name, (rows, cols, data));
            }
            fn push_3d(
                &mut self,
                name: String,
                c: usize,
                r: usize,
                n: usize,
                rng: &mut Rng,
                scale: f32,
            ) {
                let data = rng.vec(n * r * c, scale);
                self.tensors
                    .push((name, vec![c, r, n], GgmlType::F32, f32_bytes(&data)));
            }
        }

        let mut b = GgufFixtureBuilder {
            tensors: Vec::new(),
            matrices: HashMap::new(),
            overrides,
        };

        b.push_mat("token_embd.weight".into(), h, vocab, &mut rng, 0.25);
        b.push_mat("output.weight".into(), h, vocab, &mut rng, 0.25);
        b.push_vec("output_norm.weight".into(), &rng.norm_vec(h));
        b.push_vec("rope_freqs.weight".into(), &vec![1.0f32; rot_glob / 2]);

        for l in 0..n_layers {
            let is_swa = l % 2 == 0;
            let hd = if is_swa { hd_swa } else { hd_glob };
            let nkv = if is_swa { nkv_swa } else { nkv_glob };
            b.push_vec(format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
            b.push_mat(format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
            b.push_mat(format!("blk.{l}.attn_k.weight"), h, nkv * hd, &mut rng, 0.2);
            b.push_mat(format!("blk.{l}.attn_v.weight"), h, nkv * hd, &mut rng, 0.2);
            b.push_vec(format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
            b.push_vec(format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
            b.push_mat(
                format!("blk.{l}.attn_output.weight"),
                nh * hd,
                h,
                &mut rng,
                0.2,
            );
            b.push_vec(format!("blk.{l}.attn_post_norm.weight"), &rng.norm_vec(h));
            b.push_vec(format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
            b.push_mat(
                format!("blk.{l}.ffn_gate.weight"),
                h,
                dense_inter,
                &mut rng,
                0.2,
            );
            b.push_mat(
                format!("blk.{l}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.2,
            );
            b.push_mat(
                format!("blk.{l}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.2,
            );
            b.push_vec(format!("blk.{l}.ffn_post_norm.weight"), &rng.norm_vec(h));

            if with_moe {
                b.push_mat(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    h,
                    n_experts,
                    &mut rng,
                    0.2,
                );
                b.push_3d(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    h,
                    e_inter,
                    n_experts,
                    &mut rng,
                    0.2,
                );
                b.push_3d(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    h,
                    e_inter,
                    n_experts,
                    &mut rng,
                    0.2,
                );
                b.push_3d(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    e_inter,
                    h,
                    n_experts,
                    &mut rng,
                    0.2,
                );
                b.push_vec(format!("blk.{l}.ffn_pre_norm_2.weight"), &rng.norm_vec(h));
                b.push_vec(format!("blk.{l}.ffn_post_norm_1.weight"), &rng.norm_vec(h));
                b.push_vec(format!("blk.{l}.ffn_post_norm_2.weight"), &rng.norm_vec(h));
                b.push_vec(format!("blk.{l}.ffn_gate_inp_s.weight"), &rng.norm_vec(h));
            }
            b.push_vec(format!("blk.{l}.out_scale.weight"), &[0.9]);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_gemma4_heretic_{tag}_{}_{}.gguf",
            std::process::id(),
            rng.next_u32()
        ));
        let mut writer = GgufWriter::new();
        for (k, v) in kvs {
            writer.add_kv(k, v);
        }
        for (name, dims, gtype, bytes) in &b.tensors {
            writer.add_tensor(name.clone(), dims.clone(), *gtype, bytes.as_slice());
        }
        writer.write_to(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let cfg = ModelConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.arch, ModelArch::Gemma4);
        SyntheticGemma4Fixture {
            _guard: TempFile(path),
            gguf,
            cfg,
            matrices: b.matrices,
        }
    }

    fn merge_lora(base: &[f32], rows: usize, cols: usize, pair: &HostLoraPair) -> Vec<f32> {
        let mut out = base.to_vec();
        let scale = pair.alpha / (pair.r as f32);
        for row in 0..rows {
            for col in 0..cols {
                let mut acc = 0.0f32;
                for k in 0..pair.r {
                    acc += pair.b_f32[row * pair.r + k] * pair.a_f32[k * cols + col];
                }
                out[row * cols + col] += scale * acc;
            }
        }
        out
    }

    fn assert_gemma4_heretic_and_lora_parity(tag: &str, seed: u64, with_moe: bool) {
        let dev = Device::init(BackendPreference::Auto)
            .expect("GPU or CPU test device required for Gemma 4 Heretic parity test");
        let base_fix = build_gemma4_fixture(tag, seed, with_moe, &HashMap::new());
        let base_model =
            TransformerModel::from_gguf(dev.clone(), &base_fix.gguf, &LoadOptions::default())
                .unwrap();

        let targets = base_model.heretic_targets();
        assert_eq!(targets.len(), base_fix.cfg.n_layers * 2);
        assert_eq!(targets[0].tensor_name, "blk.0.attn_output.weight");
        assert_eq!(targets[0].component, "attn.o_proj");
        assert_eq!(targets[0].in_dim, 32);
        assert_eq!(targets[0].out_dim, 16);
        assert_eq!(targets[1].tensor_name, "blk.0.ffn_down.weight");
        assert_eq!(targets[1].component, "mlp.down_proj");
        assert_eq!(targets[1].in_dim, 12);
        assert_eq!(targets[1].out_dim, 16);
        assert_eq!(targets[2].tensor_name, "blk.1.attn_output.weight");
        assert_eq!(targets[2].in_dim, 64);

        for target in &targets {
            let (rows, cols, deq) = base_model
                .dequantize_heretic_target(&target.tensor_name)
                .unwrap();
            let (exp_r, exp_c, exp_w) = &base_fix.matrices[&target.tensor_name];
            assert_eq!((rows, cols), (*exp_r, *exp_c));
            let max_err = deq
                .iter()
                .zip(exp_w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-6,
                "{} dequant mismatch: {max_err}",
                target.tensor_name
            );
        }

        // Build runtime LoRA targeting both SWA attn_output (layer 0) and dense ffn_down (layer 1).
        let mut lrng = Rng::new(seed + 77);
        let r = 4usize;
        let alpha = 8.0f32;
        let wo_pair = HostLoraPair {
            target: "blk.0.attn_output.weight".into(),
            r,
            in_dim: 32,
            out_dim: 16,
            alpha,
            use_rslora: false,
            a_f32: lrng.vec(r * 32, 0.3),
            b_f32: lrng.vec(16 * r, 0.3),
        };
        let dn_pair = HostLoraPair {
            target: "blk.1.ffn_down.weight".into(),
            r,
            in_dim: 12,
            out_dim: 16,
            alpha,
            use_rslora: false,
            a_f32: lrng.vec(r * 12, 0.3),
            b_f32: lrng.vec(16 * r, 0.3),
        };

        let mut overrides = HashMap::new();
        let (r0, c0, w0) = &base_fix.matrices["blk.0.attn_output.weight"];
        overrides.insert(
            "blk.0.attn_output.weight".into(),
            merge_lora(w0, *r0, *c0, &wo_pair),
        );
        let (r1, c1, w1) = &base_fix.matrices["blk.1.ffn_down.weight"];
        overrides.insert(
            "blk.1.ffn_down.weight".into(),
            merge_lora(w1, *r1, *c1, &dn_pair),
        );

        let merged_fix = build_gemma4_fixture(&format!("{tag}_merged"), seed, with_moe, &overrides);
        let merged_model =
            TransformerModel::from_gguf(dev.clone(), &merged_fix.gguf, &LoadOptions::default())
                .unwrap();

        let adapter = LoraAdapter::from_host_pairs(
            &dev,
            "gemma4-test",
            &[wo_pair, dn_pair],
            LoraDtype::F32,
            LoraExecMode::ScaleFolded,
            1.0,
        )
        .unwrap();

        let kv_cfg = base_fix
            .cfg
            .kv_cache_config(&dev.profile, 64, KvDType::F16)
            .unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &base_fix.cfg, 8);
        let prompt = [2u32, 5, 1];
        let dec_tok = [7u32];

        // Unadapted baseline prefill
        let mut seq_base = kv.new_sequence(&dev);
        base_model
            .forward_logits_gpu(&prompt, &mut kv, &mut seq_base, 0, &mut scratch)
            .unwrap();
        let logits_base =
            base_model.read_logits(&scratch).unwrap()[..base_fix.cfg.vocab_size].to_vec();
        kv.free_sequence(&mut seq_base);

        // Runtime LoRA prefill + decode (via forward_tokens_gpu_with_lora)
        let mut seq_lora = kv.new_sequence(&dev);
        base_model
            .forward_tokens_gpu_with_lora(
                &prompt,
                &mut kv,
                &mut seq_lora,
                0,
                &mut scratch,
                true,
                Some(LoraRuntimeContext::Single(&adapter)),
            )
            .unwrap();
        let logits_lora_prefill =
            base_model.read_logits(&scratch).unwrap()[..base_fix.cfg.vocab_size].to_vec();
        base_model
            .forward_tokens_gpu_with_lora(
                &dec_tok,
                &mut kv,
                &mut seq_lora,
                prompt.len(),
                &mut scratch,
                true,
                Some(LoraRuntimeContext::Single(&adapter)),
            )
            .unwrap();
        let logits_lora_dec =
            base_model.read_logits(&scratch).unwrap()[..base_fix.cfg.vocab_size].to_vec();
        kv.free_sequence(&mut seq_lora);

        // Manually merged reference prefill + decode
        let mut seq_ref = kv.new_sequence(&dev);
        merged_model
            .forward_logits_gpu(&prompt, &mut kv, &mut seq_ref, 0, &mut scratch)
            .unwrap();
        let logits_ref_prefill =
            merged_model.read_logits(&scratch).unwrap()[..base_fix.cfg.vocab_size].to_vec();
        merged_model
            .forward_logits_gpu(&dec_tok, &mut kv, &mut seq_ref, prompt.len(), &mut scratch)
            .unwrap();
        let logits_ref_dec =
            merged_model.read_logits(&scratch).unwrap()[..base_fix.cfg.vocab_size].to_vec();
        kv.free_sequence(&mut seq_ref);

        // Scoped forward with LoRA (used by KL divergence evaluation)
        let mut seq_scoped = kv.new_sequence(&dev);
        base_model
            .forward_scoped_with_lora(
                &prompt,
                &mut kv,
                &mut seq_scoped,
                0,
                &mut scratch,
                &ScopedForwardOptions::default(),
                Some(LoraRuntimeContext::Single(&adapter)),
            )
            .unwrap();
        let logits_scoped_lora =
            base_model.read_logits(&scratch).unwrap()[..base_fix.cfg.vocab_size].to_vec();
        kv.free_sequence(&mut seq_scoped);

        let delta_vs_base = logits_lora_prefill
            .iter()
            .zip(&logits_base)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            delta_vs_base > 1e-2,
            "runtime LoRA must materially affect Gemma 4 logits (delta={delta_vs_base})"
        );

        let err_prefill = logits_lora_prefill
            .iter()
            .zip(&logits_ref_prefill)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_prefill < 2e-4,
            "Gemma 4 prefill LoRA parity mismatch: {err_prefill}"
        );

        let err_dec = logits_lora_dec
            .iter()
            .zip(&logits_ref_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_dec < 2e-4,
            "Gemma 4 decode (batch=1) LoRA parity mismatch: {err_dec}"
        );

        let err_scoped = logits_scoped_lora
            .iter()
            .zip(&logits_ref_prefill)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_scoped < 2e-4,
            "Gemma 4 scoped LoRA parity mismatch: {err_scoped}"
        );
    }

    #[test]
    fn gemma4_dense_heretic_targets_and_runtime_lora_parity() {
        assert_gemma4_heretic_and_lora_parity("dense", 5101, false);
    }

    #[test]
    fn gemma4_hybrid_moe_heretic_targets_and_runtime_lora_parity() {
        assert_gemma4_heretic_and_lora_parity("hybrid_moe", 5102, true);
    }
}
