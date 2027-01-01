use crate::core::DType;
use crate::kernels::{Device, GpuBuffer};
use crate::models::config::{ModelError, Result};

/// 3D packed MoE projection tensor (`[n_experts, rows_per_expert, cols]`) stored in a single GPU allocation.
#[allow(clippy::large_enum_variant)]
pub enum PackedMoeProj {
    Q8_0SoA {
        qs: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    F32 {
        buf: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    },
    UProg24 {
        plane_hi: GpuBuffer,
        plane_lo: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        padded_rows: usize,
    },
    U3Sliced {
        plane_b2: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2I8 {
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        padded_rows: usize,
    },
    GgmlRaw {
        raw_u32: GpuBuffer,
        dtype: DType,
        n_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    },
    /// 3D MoE projection spilled to Host RAM outside WDDM's GPU heap cap.
    /// Only the active experts routed in the current batch are gathered and staged per layer.
    HostSpilled(Box<HostSpilledMoeProj>),
}

/// Layout tag describing plane buffers in [`HostSpilledMoeProj`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMoeLayout {
    Q8_0SoA {
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    F32,
    UProg24,
    U3Sliced,
    U2I8,
    GgmlRaw {
        dtype: DType,
    },
}

impl HostMoeLayout {
    pub fn expects_fwht_input(self) -> bool {
        matches!(self, Self::UProg24 | Self::U3Sliced | Self::U2I8)
    }
}

/// Projection format tag for host-side super-tile eligibility routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupertileMoeProjFormat {
    UProg24,
    U3Sliced,
    Other,
}

impl SupertileMoeProjFormat {
    pub fn from_layout(layout: HostMoeLayout) -> Self {
        match layout {
            HostMoeLayout::UProg24 => Self::UProg24,
            HostMoeLayout::U3Sliced => Self::U3Sliced,
            HostMoeLayout::Q8_0SoA { .. }
            | HostMoeLayout::F32
            | HostMoeLayout::U2I8
            | HostMoeLayout::GgmlRaw { .. } => Self::Other,
        }
    }
}

impl PackedMoeProj {
    pub fn supertile_format(&self) -> SupertileMoeProjFormat {
        match self {
            Self::UProg24 { .. } => SupertileMoeProjFormat::UProg24,
            Self::U3Sliced { .. } => SupertileMoeProjFormat::U3Sliced,
            Self::HostSpilled(h) => SupertileMoeProjFormat::from_layout(h.layout),
            _ => SupertileMoeProjFormat::Other,
        }
    }
}

/// Opt-in super-tile / Stream-K dispatch plan for packed-MoE and NemoChonk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub struct PackedMoeSupertileRoute {
    pub use_supertile: bool,
    pub streamk_stage1_flat: bool,
    pub streamk_stage2_lds: bool,
}

/// Classify a packed-MoE / NemoChonk shape into legacy or opt-in super-tile
/// Stream-K routing. Invalid shapes/formats always return the legacy fallback.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn select_packed_moe_supertile_route(
    level: u8,
    streamk: bool,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
    min_batch: usize,
    gate: SupertileMoeProjFormat,
    up: SupertileMoeProjFormat,
    down: SupertileMoeProjFormat,
    ungated_u3_stage1: bool,
) -> PackedMoeSupertileRoute {
    let shape_eligible = batch >= min_batch
        && k_used > 0
        && (1..=512).contains(&n_experts)
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128);
    let formats_match = if ungated_u3_stage1 {
        up == SupertileMoeProjFormat::U3Sliced
            && matches!(
                down,
                SupertileMoeProjFormat::UProg24 | SupertileMoeProjFormat::U3Sliced
            )
    } else {
        gate == SupertileMoeProjFormat::UProg24
            && up == SupertileMoeProjFormat::UProg24
            && matches!(
                down,
                SupertileMoeProjFormat::UProg24 | SupertileMoeProjFormat::U3Sliced
            )
    };
    if level == 0 || !shape_eligible || !formats_match {
        return PackedMoeSupertileRoute::default();
    }
    let mut route = PackedMoeSupertileRoute {
        use_supertile: true,
        ..Default::default()
    };
    if level >= 4 && streamk {
        if batch <= 16 {
            route.streamk_stage1_flat = !ungated_u3_stage1
                && gate == SupertileMoeProjFormat::UProg24
                && up == SupertileMoeProjFormat::UProg24;
        } else {
            route.streamk_stage2_lds = down == SupertileMoeProjFormat::UProg24;
        }
    }
    route
}

/// Host-RAM-backed 3D MoE projection planes (`[n_experts, rows_per_expert, cols]`).
#[derive(Debug, Clone)]
pub struct HostSpilledMoeProj {
    pub layout: HostMoeLayout,
    pub n_experts: usize,
    pub rows_per_expert: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub planes: Vec<Vec<u8>>,
}

impl HostSpilledMoeProj {
    pub fn host_bytes(&self) -> u64 {
        self.planes.iter().map(|p| p.len() as u64).sum()
    }

    fn build_gpu_proj(
        &self,
        dev: &Device,
        base_slot: usize,
        plane_slices: &[&[u8]],
        eff_n_experts: usize,
    ) -> PackedMoeProj {
        let mut bufs: Vec<GpuBuffer> = plane_slices
            .iter()
            .enumerate()
            .map(|(i, p)| dev.stage_u32_bytes(base_slot + i, p))
            .collect();
        let mut next = || bufs.remove(0);
        let n_experts = eff_n_experts;
        let rows_per_expert = self.rows_per_expert;
        let cols = self.cols;
        let padded_rows = self.padded_rows;
        match self.layout {
            HostMoeLayout::Q8_0SoA {
                qs_row_stride_u32,
                scales_per_row_u32,
            } => PackedMoeProj::Q8_0SoA {
                qs: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            },
            HostMoeLayout::F32 => PackedMoeProj::F32 {
                buf: next(),
                n_experts,
                rows_per_expert,
                cols,
            },
            HostMoeLayout::UProg24 => PackedMoeProj::UProg24 {
                plane_hi: next(),
                plane_lo: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                padded_rows,
            },
            HostMoeLayout::U3Sliced => PackedMoeProj::U3Sliced {
                plane_b2: next(),
                plane_b1: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                padded_rows,
            },
            HostMoeLayout::U2I8 => PackedMoeProj::U2I8 {
                plane_b2: next(),
                scales: next(),
                n_experts,
                rows_per_expert,
                cols,
                padded_rows,
            },
            HostMoeLayout::GgmlRaw { dtype } => PackedMoeProj::GgmlRaw {
                raw_u32: next(),
                dtype,
                n_experts,
                rows_per_expert,
                cols,
            },
        }
    }

    pub fn materialize_full(&self, dev: &Device, base_slot: usize) -> PackedMoeProj {
        let slices: Vec<&[u8]> = self.planes.iter().map(Vec::as_slice).collect();
        self.build_gpu_proj(dev, base_slot, &slices, self.n_experts)
    }

    pub fn materialize_experts(
        &self,
        dev: &Device,
        base_slot: usize,
        unique_experts: &[u32],
    ) -> PackedMoeProj {
        let ne = self.n_experts.max(1);
        let eff_experts = if unique_experts.is_empty() {
            &[0u32][..]
        } else {
            unique_experts
        };
        let gathered: Vec<Vec<u8>> = self
            .planes
            .iter()
            .map(|p| {
                let exp_stride = p.len() / ne;
                let mut out = Vec::with_capacity(eff_experts.len() * exp_stride);
                for &e in eff_experts {
                    let idx = (e as usize).min(ne - 1);
                    out.extend_from_slice(&p[idx * exp_stride..(idx + 1) * exp_stride]);
                }
                out
            })
            .collect();
        let slices: Vec<&[u8]> = gathered.iter().map(Vec::as_slice).collect();
        self.build_gpu_proj(dev, base_slot, &slices, eff_experts.len())
    }
}

pub enum StagedMoeProj<'a> {
    Borrowed(&'a PackedMoeProj),
    Owned(Box<PackedMoeProj>),
}

pub enum StagedGpuBuf<'a> {
    Borrowed(&'a GpuBuffer),
    Owned(GpuBuffer),
}

/// Materialize any `HostSpilled` MoE projections for a layer by gathering ONLY the active experts
/// referenced in `top_idx_gpu[..n_slots]` into reusable GPU staging slots (`4..15`).
///
/// Returns `(gate, up, down, stage1_top_idx, stage2_top_idx, s1_s2_same_idx)`.
/// Fast path when no projection is spilled: zero GPU readbacks and zero staging writes.
pub(crate) fn materialize_active_moe_trio<'a>(
    dev: &Device,
    gate: &'a PackedMoeProj,
    up: &'a PackedMoeProj,
    down: &'a PackedMoeProj,
    top_idx_gpu: &'a GpuBuffer,
    n_slots: usize,
) -> Result<(
    StagedMoeProj<'a>,
    StagedMoeProj<'a>,
    StagedMoeProj<'a>,
    StagedGpuBuf<'a>,
    StagedGpuBuf<'a>,
    bool,
)> {
    let g_sp = gate.is_host_spilled();
    let u_sp = up.is_host_spilled();
    let d_sp = down.is_host_spilled();
    if !g_sp && !u_sp && !d_sp {
        return Ok((
            StagedMoeProj::Borrowed(gate),
            StagedMoeProj::Borrowed(up),
            StagedMoeProj::Borrowed(down),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            true,
        ));
    }

    let raw_idx = dev
        .read_u32(top_idx_gpu)
        .map_err(|e| ModelError::Unsupported(format!("read MoE top_idx for staging: {e}")))?;
    let active_slots = n_slots.min(raw_idx.len());
    let ne = gate
        .n_experts()
        .max(up.n_experts())
        .max(down.n_experts())
        .max(1);
    let mut unique: Vec<u32> = raw_idx[..active_slots]
        .iter()
        .map(|&e| e.min((ne - 1) as u32))
        .collect();
    unique.sort_unstable();
    unique.dedup();
    if unique.is_empty() {
        unique.push(0);
    }

    let mut remapped = vec![0u32; raw_idx.len()];
    for (slot, &orig) in raw_idx[..active_slots].iter().enumerate() {
        let clamped = orig.min((ne - 1) as u32);
        let compact = unique
            .binary_search(&clamped)
            .expect("clamped expert present in unique list") as u32;
        remapped[slot] = compact;
    }

    let (gate_out, up_out, s1_idx, s1_remapped_buf) = match (gate, up) {
        (PackedMoeProj::HostSpilled(gh), PackedMoeProj::HostSpilled(uh)) => {
            let g_gpu = gh.materialize_experts(dev, 4, &unique);
            let u_gpu = uh.materialize_experts(dev, 7, &unique);
            let idx_buf = dev.stage_u32_bytes(13, bytemuck::cast_slice(&remapped));
            (
                StagedMoeProj::Owned(Box::new(g_gpu)),
                StagedMoeProj::Owned(Box::new(u_gpu)),
                StagedGpuBuf::Owned(idx_buf.clone()),
                Some(idx_buf),
            )
        }
        (PackedMoeProj::HostSpilled(gh), _) => (
            StagedMoeProj::Owned(Box::new(gh.materialize_full(dev, 4))),
            StagedMoeProj::Borrowed(up),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            None,
        ),
        (_, PackedMoeProj::HostSpilled(uh)) => (
            StagedMoeProj::Borrowed(gate),
            StagedMoeProj::Owned(Box::new(uh.materialize_full(dev, 7))),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            None,
        ),
        _ => (
            StagedMoeProj::Borrowed(gate),
            StagedMoeProj::Borrowed(up),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            None,
        ),
    };

    let (down_out, s2_idx, same_idx) = match down {
        PackedMoeProj::HostSpilled(dh) => {
            if s1_remapped_buf.is_none() && matches!(dh.layout, HostMoeLayout::F32) {
                (
                    StagedMoeProj::Owned(Box::new(dh.materialize_full(dev, 10))),
                    StagedGpuBuf::Borrowed(top_idx_gpu),
                    true,
                )
            } else {
                let d_gpu = dh.materialize_experts(dev, 10, &unique);
                let (idx_buf, same) = match s1_remapped_buf {
                    Some(buf) => (buf, true),
                    None => (
                        dev.stage_u32_bytes(14, bytemuck::cast_slice(&remapped)),
                        false,
                    ),
                };
                (
                    StagedMoeProj::Owned(Box::new(d_gpu)),
                    StagedGpuBuf::Owned(idx_buf),
                    same,
                )
            }
        }
        _ => (
            StagedMoeProj::Borrowed(down),
            StagedGpuBuf::Borrowed(top_idx_gpu),
            s1_remapped_buf.is_none(),
        ),
    };

    Ok((gate_out, up_out, down_out, s1_idx, s2_idx, same_idx))
}

impl PackedMoeProj {
    pub fn is_host_spilled(&self) -> bool {
        matches!(self, Self::HostSpilled(_))
    }

    pub fn expects_fwht_input(&self) -> bool {
        match self {
            Self::HostSpilled(h) => h.layout.expects_fwht_input(),
            _ => matches!(
                self,
                Self::UProg24 { .. } | Self::U3Sliced { .. } | Self::U2I8 { .. }
            ),
        }
    }

    pub fn n_experts(&self) -> usize {
        match self {
            Self::Q8_0SoA { n_experts, .. }
            | Self::F32 { n_experts, .. }
            | Self::UProg24 { n_experts, .. }
            | Self::U3Sliced { n_experts, .. }
            | Self::U2I8 { n_experts, .. }
            | Self::GgmlRaw { n_experts, .. } => *n_experts,
            Self::HostSpilled(h) => h.n_experts,
        }
    }

    pub fn rows_per_expert(&self) -> usize {
        match self {
            Self::Q8_0SoA {
                rows_per_expert, ..
            }
            | Self::F32 {
                rows_per_expert, ..
            }
            | Self::UProg24 {
                rows_per_expert, ..
            }
            | Self::U3Sliced {
                rows_per_expert, ..
            }
            | Self::U2I8 {
                rows_per_expert, ..
            }
            | Self::GgmlRaw {
                rows_per_expert, ..
            } => *rows_per_expert,
            Self::HostSpilled(h) => h.rows_per_expert,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Q8_0SoA { cols, .. }
            | Self::F32 { cols, .. }
            | Self::UProg24 { cols, .. }
            | Self::U3Sliced { cols, .. }
            | Self::U2I8 { cols, .. }
            | Self::GgmlRaw { cols, .. } => *cols,
            Self::HostSpilled(h) => h.cols,
        }
    }

    /// Bytes resident on GPU (0 for [`Self::HostSpilled`]).
    pub fn byte_size(&self) -> u64 {
        match self {
            Self::Q8_0SoA { qs, scales, .. }
            | Self::U2I8 {
                plane_b2: qs,
                scales,
                ..
            } => (qs.byte_len() + scales.byte_len()) as u64,
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                ..
            } => (plane_hi.byte_len() + plane_lo.byte_len() + scales.byte_len()) as u64,
            Self::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                ..
            } => (plane_b2.byte_len() + plane_b1.byte_len() + scales.byte_len()) as u64,
            Self::F32 { buf, .. } | Self::GgmlRaw { raw_u32: buf, .. } => buf.byte_len() as u64,
            Self::HostSpilled(_) => 0,
        }
    }

    /// Bytes held in Host RAM outside WDDM's GPU memory heap.
    pub fn host_bytes(&self) -> u64 {
        match self {
            Self::HostSpilled(h) => h.host_bytes(),
            _ => 0,
        }
    }

    /// Total logical tensor bytes (GPU or Host RAM).
    pub fn logical_bytes(&self) -> u64 {
        match self {
            Self::HostSpilled(h) => h.host_bytes(),
            _ => self.byte_size(),
        }
    }

    pub fn active_gpu_bytes(&self, k_used: usize) -> u64 {
        let ne = self.n_experts().max(1) as u64;
        (self.logical_bytes() / ne) * (k_used as u64)
    }
}

pub(crate) fn make_moe_proj_budgeted<'a>(
    dev: &Device,
    layout: HostMoeLayout,
    n_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    padded_rows: usize,
    planes: Vec<std::borrow::Cow<'a, [u8]>>,
    bytes_out: &mut u64,
) -> PackedMoeProj {
    let est_bytes: u64 = planes.iter().map(|p| p.len() as u64).sum();
    if !dev.try_reserve_gpu_weight_bytes(est_bytes) {
        dev.record_host_spilled_bytes(est_bytes);
        return PackedMoeProj::HostSpilled(Box::new(HostSpilledMoeProj {
            layout,
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
            planes: planes
                .into_iter()
                .map(std::borrow::Cow::into_owned)
                .collect(),
        }));
    }
    let mut bufs: Vec<GpuBuffer> = planes
        .into_iter()
        .map(|p| match p {
            std::borrow::Cow::Owned(v) => dev.create_u32_from_vec_u8(v),
            std::borrow::Cow::Borrowed(s) => dev.create_u32_from_bytes(s),
        })
        .collect();
    let mut next = || bufs.remove(0);
    let proj = match layout {
        HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32,
            scales_per_row_u32,
        } => PackedMoeProj::Q8_0SoA {
            qs: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        },
        HostMoeLayout::F32 => PackedMoeProj::F32 {
            buf: next(),
            n_experts,
            rows_per_expert,
            cols,
        },
        HostMoeLayout::UProg24 => PackedMoeProj::UProg24 {
            plane_hi: next(),
            plane_lo: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
        },
        HostMoeLayout::U3Sliced => PackedMoeProj::U3Sliced {
            plane_b2: next(),
            plane_b1: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
        },
        HostMoeLayout::U2I8 => PackedMoeProj::U2I8 {
            plane_b2: next(),
            scales: next(),
            n_experts,
            rows_per_expert,
            cols,
            padded_rows,
        },
        HostMoeLayout::GgmlRaw { dtype } => PackedMoeProj::GgmlRaw {
            raw_u32: next(),
            dtype,
            n_experts,
            rows_per_expert,
            cols,
        },
    };
    *bytes_out += proj.byte_size();
    proj
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supertile_format_classifies_packed_and_host_spilled_layouts() {
        assert_eq!(
            SupertileMoeProjFormat::from_layout(HostMoeLayout::UProg24),
            SupertileMoeProjFormat::UProg24
        );
        assert_eq!(
            SupertileMoeProjFormat::from_layout(HostMoeLayout::U3Sliced),
            SupertileMoeProjFormat::U3Sliced
        );
        for layout in [
            HostMoeLayout::F32,
            HostMoeLayout::U2I8,
            HostMoeLayout::Q8_0SoA {
                qs_row_stride_u32: 8,
                scales_per_row_u32: 1,
            },
            HostMoeLayout::GgmlRaw { dtype: DType::Q4_K },
        ] {
            assert_eq!(
                SupertileMoeProjFormat::from_layout(layout),
                SupertileMoeProjFormat::Other
            );
        }
    }

    #[test]
    fn packed_moe_supertile_streamk_route_is_opt_in_and_shape_gated() {
        use SupertileMoeProjFormat::{Other, U3Sliced, UProg24};

        let qwen_small = select_packed_moe_supertile_route(
            4, true, 8, 512, 512, 8, 256, 1, UProg24, UProg24, UProg24, false,
        );
        assert!(qwen_small.use_supertile);
        assert!(qwen_small.streamk_stage1_flat);
        assert!(!qwen_small.streamk_stage2_lds);

        let qwen_large = select_packed_moe_supertile_route(
            4, true, 512, 512, 512, 8, 256, 128, UProg24, UProg24, U3Sliced, false,
        );
        assert!(qwen_large.use_supertile);
        assert!(!qwen_large.streamk_stage1_flat);
        assert!(!qwen_large.streamk_stage2_lds, "U3 down has no LDS kernel");

        let qwen_large_uprog_down = select_packed_moe_supertile_route(
            4, true, 512, 512, 512, 8, 256, 128, UProg24, UProg24, UProg24, false,
        );
        assert!(qwen_large_uprog_down.streamk_stage2_lds);

        // NemoChonk ungated U3 stage1 only uses Stream-K for UProg24 down at LDS.
        let nemo_large = select_packed_moe_supertile_route(
            4, true, 512, 512, 512, 8, 256, 128, Other, U3Sliced, UProg24, true,
        );
        assert!(nemo_large.use_supertile);
        assert!(!nemo_large.streamk_stage1_flat);
        assert!(nemo_large.streamk_stage2_lds);

        let nemo_u3_down = select_packed_moe_supertile_route(
            4, true, 512, 512, 512, 8, 256, 128, Other, U3Sliced, U3Sliced, true,
        );
        assert!(nemo_u3_down.use_supertile);
        assert!(!nemo_u3_down.streamk_stage1_flat);
        assert!(!nemo_u3_down.streamk_stage2_lds);

        let nemo_small = select_packed_moe_supertile_route(
            4, true, 8, 512, 512, 8, 256, 1, Other, U3Sliced, UProg24, true,
        );
        assert!(nemo_small.use_supertile);
        assert!(!nemo_small.streamk_stage1_flat);

        // Opt-in gates and fallbacks.
        let no_streamk = select_packed_moe_supertile_route(
            4, false, 512, 512, 512, 8, 256, 128, UProg24, UProg24, UProg24, false,
        );
        assert!(no_streamk.use_supertile);
        assert!(!no_streamk.streamk_stage1_flat && !no_streamk.streamk_stage2_lds);

        let level3 = select_packed_moe_supertile_route(
            3, true, 512, 512, 512, 8, 256, 128, UProg24, UProg24, UProg24, false,
        );
        assert!(level3.use_supertile);
        assert!(!level3.streamk_stage1_flat && !level3.streamk_stage2_lds);

        let level0 = select_packed_moe_supertile_route(
            0, true, 512, 512, 512, 8, 256, 128, UProg24, UProg24, UProg24, false,
        );
        assert_eq!(level0, PackedMoeSupertileRoute::default());

        // Shape/format mismatches safely fall back to legacy.
        assert_eq!(
            select_packed_moe_supertile_route(
                4, true, 512, 96, 512, 8, 256, 128, UProg24, UProg24, UProg24, false
            ),
            PackedMoeSupertileRoute::default()
        );
        assert_eq!(
            select_packed_moe_supertile_route(
                4, true, 512, 512, 512, 8, 513, 128, UProg24, UProg24, UProg24, false
            ),
            PackedMoeSupertileRoute::default()
        );
        assert_eq!(
            select_packed_moe_supertile_route(
                4, true, 512, 512, 512, 8, 256, 128, UProg24, U3Sliced, UProg24, false
            ),
            PackedMoeSupertileRoute::default()
        );
    }
}
