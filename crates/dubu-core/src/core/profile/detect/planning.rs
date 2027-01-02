use super::parsers::contains_any;
use super::{DeviceProfile, TargetFamily};
use crate::core::profile::calibration::HardwareCalibration;
use crate::core::profile::plan::{
    ArchGen, ComputePlan, DecodeKernelPath, HardwareCapabilities, MmaKind, PrefillGraphPath,
    SyncGraphPolicy, select_size_profile_name,
};

impl DeviceProfile {
    /// Whether this GPU reaches high-throughput workstation/server bandwidth tiers (>= 250 GB/s).
    pub fn is_high_throughput_gpu(&self) -> bool {
        self.family != TargetFamily::Cpu && self.estimated_bandwidth_gbs >= 250.0
    }

    /// Preferred 1D GEMV workgroup size based on subgroup width, LDS pressure, and output rows.
    pub fn preferred_gemv_cube_dim(&self, rows: usize) -> u32 {
        if self.family == TargetFamily::AppleSilicon
            || self.family == TargetFamily::ArmMali
            || (self.max_shared_mem_bytes <= 32 * 1024 && self.plane_dim <= 32)
            || rows <= 512
        {
            128
        } else {
            256
        }
    }

    /// Preferred workgroup size for row-quad/row-pair vectorized decode kernels.
    pub fn preferred_row4_cube_dim(&self) -> u32 {
        if self.plane_dim >= 64 && self.max_shared_mem_bytes <= 32 * 1024 {
            128
        } else {
            256
        }
    }

    /// Periodic layer sync interval for batched prefill (`None` when single end-of-forward sync suffices).
    pub fn periodic_batch_sync_stride(&self) -> Option<usize> {
        match self.family {
            TargetFamily::QualcommAdreno => {
                if let Ok(raw) = std::env::var("DUBU_ADRENO_SYNC_STRIDE")
                    && let Ok(n) = raw.trim().parse::<usize>()
                {
                    return if n == 0 { None } else { Some(n) };
                }
                Some(16)
            }
            TargetFamily::AppleSilicon => {
                if let Ok(raw) = std::env::var("DUBU_METAL_SYNC_STRIDE")
                    && let Ok(n) = raw.trim().parse::<usize>()
                {
                    return if n == 0 { None } else { Some(n) };
                }
                Some(4)
            }
            _ => None,
        }
    }

    /// Whether batched prefill should periodically sync to avoid mobile/Windows/Metal watchdog timeouts.
    pub fn needs_periodic_batch_sync(&self) -> bool {
        self.periodic_batch_sync_stride().is_some()
    }

    /// Overlay persisted calibration measurements (`STREAM` BW, TFLOPS, tile hints, RDMA, and dispatch thresholds).
    pub fn apply_calibration(&mut self, cal: &HardwareCalibration) {
        if cal.measured_stream_read_gbs.is_finite() && cal.measured_stream_read_gbs > 1.0 {
            self.measured_stream_read_gbs = Some(cal.measured_stream_read_gbs);
            self.estimated_bandwidth_gbs = self
                .estimated_bandwidth_gbs
                .max(cal.measured_stream_read_gbs);
        }
        if let Some(tf) = cal.measured_tflops_fp16
            && tf.is_finite()
            && tf > 0.0
        {
            self.calibrated_tflops_fp16 = Some(tf);
            self.estimated_tflops_fp16 = tf;
        }
        if let Some(tf8) = cal.measured_tflops_int8
            && tf8.is_finite()
            && tf8 > 0.0
        {
            self.calibrated_tflops_int8 = Some(tf8);
        }
        if let Some(b) = cal.dense_gemv_max_batch
            && b >= 1
        {
            self.dense_gemv_max_batch = b.min(32);
        }
        if let Some(ks) = cal.q4k_ksplit
            && ks >= 1
        {
            self.q4k_ksplit = ks.min(8);
        }
        if let Some(pad) = cal.kv_row_pad_bytes {
            self.kv_row_pad_bytes = pad;
        }
        if let Some(ref hints) = cal.tile_hints {
            if let Some(rpp) = hints.gemv_rpp
                && (1..=4).contains(&rpp)
            {
                self.calibrated_gemv_rpp = Some(rpp);
            }
            if let Some(bk) = hints.gemm_tile_bk
                && matches!(bk, 16 | 32 | 64)
            {
                self.calibrated_tile_bk = Some(bk);
            }
        }
        if let Some(ref rdma) = cal.rdma_link {
            self.calibrated_rdma_link = Some(rdma.clone());
        }
    }

    /// Realized single-node FP16 compute throughput (TFLOPS), preferring v2 calibration when present.
    pub fn effective_tflops_fp16(&self) -> f64 {
        if let Some(measured) = self.calibrated_tflops_fp16
            && measured.is_finite()
            && measured > 0.0
        {
            return measured;
        }
        self.estimated_tflops_fp16.max(0.1)
    }

    /// Construct a capability-first [`HardwareCapabilities`] snapshot from this profile and runtime flags.
    #[allow(clippy::too_many_arguments)]
    pub fn capabilities(
        &self,
        allocatable_bytes: u64,
        supports_native_dp4a: bool,
        supports_cmma_f16: bool,
        supports_cmma8_f16: bool,
        supports_cmma_xmx: bool,
        supports_metal4_tensor_ops: bool,
    ) -> HardwareCapabilities {
        let is_cdna = self.arch_gen.is_some_and(ArchGen::is_amd_cdna);
        let mma_kind = if supports_metal4_tensor_ops {
            MmaKind::Metal4CoopTensor
        } else if is_cdna && (supports_cmma_f16 || self.supports_cmma) {
            MmaKind::MfmaWave64
        } else if supports_cmma_f16 {
            MmaKind::Wmma16x16
        } else if supports_cmma8_f16 {
            MmaKind::MetalCmma8x8
        } else if supports_cmma_xmx {
            MmaKind::IntelXmx8x16
        } else if self.supports_cmma && self.family == TargetFamily::QualcommAdreno {
            MmaKind::AdrenoCoopMatrix
        } else if self.supports_cmma
            && matches!(
                self.family,
                TargetFamily::AmdRdnaUma
                    | TargetFamily::AmdDiscrete
                    | TargetFamily::NvidiaGpu
                    | TargetFamily::GenericGpu
            )
        {
            MmaKind::Wmma16x16
        } else {
            MmaKind::None
        };
        let supports_gpu_graph = matches!(self.backend_name.as_str(), "rocm-hip" | "cuda");
        // Strictly distinguish datacenter Blackwell (`sm_100`/`103`/`107`: tcgen05 + TMEM)
        // from consumer Blackwell (`sm_120`/`121`: mma.sync NVFP4/MXFP4 without tcgen05/TMEM).
        let supports_tcgen05 = matches!(
            self.arch_gen,
            Some(ArchGen::NvidiaSm(sm)) if (100..120).contains(&sm) || sm >= 130
        );
        let tmem_bytes_per_sm = if supports_tcgen05 { 512 * 1024 } else { 0 };
        let supports_nvfp4_mma = matches!(
            self.arch_gen,
            Some(ArchGen::NvidiaSm(sm)) if sm >= 100
        );
        let supports_mxfp4_mma = supports_nvfp4_mma
            || matches!(self.arch_gen, Some(ArchGen::AmdGfx(g)) if (950..1000).contains(&g));
        let supports_native_fp8_wmma = matches!(
            self.arch_gen,
            Some(ArchGen::NvidiaSm(sm)) if sm >= 89
        ) || matches!(
            self.arch_gen,
            Some(ArchGen::AmdGfx(g)) if g >= 1200 || (940..1000).contains(&g)
        );
        let supports_coop_tensor_fp4 = supports_metal4_tensor_ops;
        HardwareCapabilities {
            plane_dim: self.plane_dim,
            max_shared_memory_size: self.max_shared_mem_bytes,
            compute_units: self.estimated_compute_units.max(1),
            mma_kind,
            l2_cache_bytes: self.last_level_cache_bytes,
            is_uma: self.unified_memory,
            allocatable_bytes,
            calibrated_bandwidth_gbs: self.effective_bandwidth_gbs(),
            calibrated_tflops_fp16: self.effective_tflops_fp16(),
            arch_gen: self.arch_gen,
            supports_f16: self.supports_f16,
            supports_dp4a: supports_native_dp4a,
            supports_gpu_graph,
            supports_nvfp4_mma,
            supports_mxfp4_mma,
            supports_native_fp8_wmma,
            supports_tcgen05,
            tmem_bytes_per_sm,
            supports_coop_tensor_fp4,
        }
    }

    /// Realized single-node memory bandwidth estimate (GB/s) used for heterogeneous cluster
    /// layer placement and TP vs PP auto-selection. Uses calibrated `STREAM` measurement when
    /// available, else scales raw peak spec by realistic backend efficiency.
    pub fn effective_bandwidth_gbs(&self) -> f64 {
        if let Some(measured) = self.measured_stream_read_gbs
            && measured.is_finite()
            && measured > 1.0
        {
            return measured;
        }
        let factor = if self.family == TargetFamily::QualcommAdreno && !self.supports_f16 {
            0.52
        } else if self.family == TargetFamily::AppleSilicon && self.backend_name == "metal-native" {
            0.84
        } else {
            0.80
        };
        (self.estimated_bandwidth_gbs * factor).max(1.0)
    }

    /// Hardware-agnostic compute/graph/residency plan automatically derived for the running platform.
    /// Keeps `.dubu` artifacts purely size-based (`20gb`, `28gb`, ...) while letting each
    /// runtime host pick optimal kernels, batch caps, sync cadences, and heap-safe KV fallbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_plan(
        &self,
        system_ram_bytes: u64,
        supports_native_dp4a: bool,
        supports_cmma_f16: bool,
        supports_cmma8_f16: bool,
        supports_cmma_xmx: bool,
        supports_metal4_tensor_ops: bool,
        max_alloc_bytes: u64,
    ) -> ComputePlan {
        let mut disable_heap_cap = false;
        let mut heap_override = None;
        if let Ok(raw) = std::env::var("DUBU_GPU_HEAP_CAP_GB") {
            let trimmed = raw.trim().to_ascii_lowercase();
            if matches!(trimmed.as_str(), "0" | "off" | "none" | "unlimited") {
                disable_heap_cap = true;
            } else if let Ok(gb) = trimmed.parse::<f64>()
                && gb.is_finite()
                && gb > 0.0
            {
                heap_override = Some((gb * (1024.0 * 1024.0 * 1024.0)) as u64);
            }
        }
        if !disable_heap_cap
            && heap_override.is_none()
            && cfg!(target_os = "windows")
            && self.backend_name.to_ascii_lowercase().starts_with("wgpu")
            && self.unified_memory
            && self.family != TargetFamily::Cpu
            && let Some(wddm) = crate::core::memory::WddmMemoryInfo::detect()
        {
            heap_override = Some(wddm.effective_gpu_heap_cap_bytes(&self.backend_name));
        }
        let mut plan = self.compute_plan_for_os(
            std::env::consts::OS,
            system_ram_bytes,
            supports_native_dp4a,
            supports_cmma_f16,
            supports_cmma8_f16,
            supports_cmma_xmx,
            supports_metal4_tensor_ops,
            max_alloc_bytes,
            heap_override,
        );
        if disable_heap_cap {
            plan.device_local_heap_cap_bytes = None;
            plan.prefer_ssd_offload_tables = system_ram_bytes <= 64 * 1024 * 1024 * 1024;
        }
        plan
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_plan_for_os(
        &self,
        os: &str,
        system_ram_bytes: u64,
        supports_native_dp4a: bool,
        supports_cmma_f16: bool,
        supports_cmma8_f16: bool,
        supports_cmma_xmx: bool,
        supports_metal4_tensor_ops: bool,
        max_alloc_bytes: u64,
        heap_cap_override_bytes: Option<u64>,
    ) -> ComputePlan {
        let allocatable =
            crate::core::memory::MemoryBudget::for_system(system_ram_bytes).allocatable_bytes();
        let allocatable_gib = allocatable / (1024 * 1024 * 1024);
        let size_profile = select_size_profile_name(1, allocatable_gib);

        let capabilities = self.capabilities(
            allocatable,
            supports_native_dp4a,
            supports_cmma_f16,
            supports_cmma8_f16,
            supports_cmma_xmx,
            supports_metal4_tensor_ops,
        );
        let tile_bk = self
            .calibrated_tile_bk
            .unwrap_or_else(|| capabilities.derive_tile_bk());
        let gemv_rpp = self
            .calibrated_gemv_rpp
            .unwrap_or_else(|| capabilities.derive_gemv_rpp());
        let k_split = if self.q4k_ksplit > 1 {
            self.q4k_ksplit
        } else {
            capabilities.derive_k_split()
        };
        let kv_dtype_hint = capabilities.derive_kv_dtype_hint().to_owned();
        let rq_wmma = capabilities.derive_rq_wmma_policy();
        let gpu_graph = capabilities.derive_gpu_graph();

        let decode_kernel_path = if supports_native_dp4a {
            DecodeKernelPath::Dp4aRowQuad
        } else {
            DecodeKernelPath::BitwiseRowQuad
        };
        let prefill_graph_path = match capabilities.mma_kind {
            MmaKind::Wmma16x16 | MmaKind::MfmaWave64 => PrefillGraphPath::Wmma16x16,
            MmaKind::Metal4CoopTensor => PrefillGraphPath::Metal4CooperativeTensor,
            MmaKind::MetalCmma8x8 => PrefillGraphPath::AppleCmma8x8,
            MmaKind::IntelXmx8x16 => PrefillGraphPath::IntelXmx8x16,
            MmaKind::AdrenoCoopMatrix | MmaKind::None => PrefillGraphPath::TiledF32,
        };
        let sync_graph_policy = if let Some(every_n_layers) = self.periodic_batch_sync_stride() {
            SyncGraphPolicy::PeriodicLayerSync { every_n_layers }
        } else {
            SyncGraphPolicy::EndOfForwardOnly
        };
        let max_safe_prefill_batch = if self.family == TargetFamily::AppleSilicon
            && let Ok(raw) = std::env::var("DUBU_METAL_MAX_PREFILL_BATCH")
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            n
        } else {
            capabilities.derive_prefill_batch_cap(system_ram_bytes)
        };
        let backend_lower = self.backend_name.to_ascii_lowercase();
        let device_local_heap_cap_bytes = heap_cap_override_bytes.or_else(|| {
            if os.eq_ignore_ascii_case("windows")
                && backend_lower.starts_with("wgpu")
                && self.unified_memory
                && self.family != TargetFamily::Cpu
            {
                Some(((system_ram_bytes as f64) * 0.53) as u64)
            } else {
                None
            }
        });
        let chunk_tensors_above_bytes = if max_alloc_bytes > 0 {
            max_alloc_bytes
        } else {
            4 * 1024 * 1024 * 1024
        };
        ComputePlan {
            size_profile,
            decode_kernel_path,
            prefill_graph_path,
            sync_graph_policy,
            max_safe_prefill_batch,
            chunk_tensors_above_bytes,
            device_local_heap_cap_bytes,
            auto_kv_fallback: self.unified_memory && self.family != TargetFamily::Cpu,
            prefer_ssd_offload_tables: system_ram_bytes <= 64 * 1024 * 1024 * 1024
                || device_local_heap_cap_bytes.is_some(),
            capabilities,
            tile_bk,
            gemv_rpp,
            k_split,
            kv_dtype_hint,
            rq_wmma,
            gpu_graph,
        }
    }

    /// Safe upper prefill microbatch bound derived analytically from [`HardwareCapabilities`]
    /// while preventing WDDM TDR and Metal command-buffer timeouts.
    pub fn safe_max_prefill_batch(&self, system_ram_bytes: u64, supports_cmma_f16: bool) -> usize {
        if self.family == TargetFamily::AppleSilicon
            && let Ok(raw) = std::env::var("DUBU_METAL_MAX_PREFILL_BATCH")
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            return n;
        }
        let allocatable =
            crate::core::memory::MemoryBudget::for_system(system_ram_bytes).allocatable_bytes();
        let is_apple_m5 = self.is_apple_m5_plus();
        let is_apple = self.family == TargetFamily::AppleSilicon;
        let is_intel = self.family == TargetFamily::IntelGpu;
        let caps = self.capabilities(
            allocatable,
            false,
            supports_cmma_f16 && !is_apple && !is_intel,
            is_apple && !is_apple_m5,
            is_intel && (supports_cmma_f16 || self.supports_cmma),
            is_apple && is_apple_m5,
        );
        caps.derive_prefill_batch_cap(system_ram_bytes)
    }

    /// Override `estimated_bandwidth_gbs` using measured/SMBIOS multi-channel topology when available.
    pub fn calibrate_bandwidth_from_topology(
        &mut self,
        topo: &crate::core::memory::MemoryTopology,
    ) {
        if !self.unified_memory || topo.peak_interleaved_bandwidth_gbs <= 0.0 {
            return;
        }
        // Windows SMBIOS on soldered LPDDR5x UMA systems often reports a single aggregated Type 17
        // DIMM entry whose naive 64-bit/4-byte-width calculation severely under-reports true multi-channel BW.
        let is_explicit_override = topo.source == "env:DUBU_MEMORY_CHANNELS";
        let single_bank_underreport = topo.populated_channels <= 1
            && !is_explicit_override
            && topo.peak_interleaved_bandwidth_gbs < self.estimated_bandwidth_gbs * 0.5;
        if !single_bank_underreport {
            self.estimated_bandwidth_gbs = topo.peak_interleaved_bandwidth_gbs;
        }
    }

    /// Enrich a discovered [`crate::topo::ResourceGraph`] with this compute device's measured or
    /// profiled bandwidth, compute throughput, and memory-backing aliasing.
    ///
    /// UMA devices (`self.unified_memory == true`) always alias onto host `BackingGroupId(0)` so
    /// physical capacity is never double-counted. Discrete GPUs create or reuse a separate
    /// `Gddr`/`Hbm` backing pool coupled via a `PcieRoot` contention group and DMA link.
    pub fn enrich_resource_graph(
        &self,
        graph: &mut crate::topo::ResourceGraph,
        max_alloc_bytes: u64,
    ) -> (crate::topo::ComputeNodeId, crate::topo::AllocDomainId) {
        use crate::topo::{
            AllocDomain, AllocDomainId, BackingGroup, BackingGroupId, BackingKind, CoherenceMode,
            ComputeKind, ComputeNode, ComputeNodeId, ContentionGroup, ContentionGroupId,
            ContentionKind, InlineContentionGroups, LinkEdge, LinkId, MappingAlias, ProvenanceTag,
            TransferMechanism,
        };

        if self.family == TargetFamily::Cpu {
            let cpu_id = graph
                .compute_nodes
                .iter()
                .find(|c| c.kind == ComputeKind::Cpu)
                .map_or(ComputeNodeId(0), |c| c.id);
            let host_dom = graph
                .alloc_domains
                .first()
                .map_or(AllocDomainId(0), |d| d.id);
            return (cpu_id, host_dom);
        }

        let eff_bw = self.effective_bandwidth_gbs().max(1.0) * 1.0e9;
        let tflops = self.estimated_tflops_fp16.max(0.1);
        let tops_int8 = tflops * 2.0;
        let host_bg_id = graph
            .backing_groups
            .first()
            .map_or(BackingGroupId(0), |b| b.id);
        let host_dom_id = graph
            .alloc_domains
            .first()
            .map_or(AllocDomainId(0), |d| d.id);

        if self.unified_memory {
            if let Some(bg) = graph.backing_groups.first_mut()
                && matches!(bg.kind, BackingKind::DdrNuma)
            {
                bg.kind = BackingKind::LpddrUma;
            }
            let mem_cg_id = if let Some(cg) = graph
                .contention_groups
                .iter_mut()
                .find(|g| g.kind == ContentionKind::MemController)
            {
                cg.agg_bw_bytes_per_sec = cg.agg_bw_bytes_per_sec.max(eff_bw);
                cg.id
            } else {
                let id = ContentionGroupId(graph.contention_groups.len() as u32);
                graph.contention_groups.push(ContentionGroup {
                    id,
                    name: "uma_mem_ctrl".to_owned(),
                    kind: ContentionKind::MemController,
                    agg_bw_bytes_per_sec: eff_bw,
                    max_power_watts: None,
                    active_load_ewma: 0.0,
                });
                id
            };

            let host_phys = graph
                .backing_group(host_bg_id)
                .map_or(0, |b| b.physical_bytes);
            let dom_id = if let Some(dom) = graph
                .alloc_domains
                .iter_mut()
                .find(|d| d.backing == host_bg_id && d.id != host_dom_id)
            {
                if max_alloc_bytes > 0 && host_phys > 0 {
                    let capped = max_alloc_bytes.min(host_phys);
                    dom.domain_cap_bytes =
                        Some(dom.domain_cap_bytes.map_or(capped, |c| c.min(capped)));
                }
                dom.id
            } else {
                let id = AllocDomainId(graph.alloc_domains.len() as u32);
                let cap = (max_alloc_bytes > 0 && host_phys > 0)
                    .then_some(max_alloc_bytes.min(host_phys));
                graph.alloc_domains.push(AllocDomain {
                    id,
                    name: format!("{}_uma", self.backend_name),
                    backing: host_bg_id,
                    alignment_bytes: 4096,
                    domain_cap_bytes: cap,
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: id.0,
                });
                id
            };

            let gpu_watts = match self.family {
                TargetFamily::AmdRdnaUma if self.estimated_bandwidth_gbs >= 250.0 => 65.0,
                TargetFamily::AmdRdnaUma => 35.0,
                TargetFamily::AppleSilicon if self.estimated_bandwidth_gbs >= 750.0 => 90.0,
                TargetFamily::AppleSilicon if self.estimated_bandwidth_gbs >= 400.0 => 45.0,
                TargetFamily::AppleSilicon => 22.0,
                TargetFamily::QualcommAdreno => 25.0,
                TargetFamily::IntelGpu => 28.0,
                _ => 45.0,
            };
            let tdp_cg_id = graph
                .contention_groups
                .iter()
                .find(|g| g.kind == ContentionKind::PackageTdp)
                .map(|g| g.id);
            let mut gpu_cgs = InlineContentionGroups::from([mem_cg_id]);
            if let Some(t) = tdp_cg_id {
                let _ = gpu_cgs.push(t);
            }

            let gpu_id = if let Some(node) = graph
                .compute_nodes
                .iter_mut()
                .find(|c| c.kind == ComputeKind::IntegratedGpu)
            {
                node.name = self.name.clone();
                node.effective_tflops_fp16 = tflops;
                node.effective_tops_int8 = tops_int8;
                node.max_power_watts = Some(gpu_watts);
                node.contention_groups = gpu_cgs;
                node.id
            } else {
                let id = ComputeNodeId(graph.compute_nodes.len() as u32);
                graph.compute_nodes.push(ComputeNode {
                    id,
                    name: self.name.clone(),
                    kind: ComputeKind::IntegratedGpu,
                    effective_tflops_fp16: tflops,
                    effective_tops_int8: tops_int8,
                    dispatch_overhead_us: 250.0,
                    max_power_watts: Some(gpu_watts),
                    contention_groups: gpu_cgs,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "device_profile".to_owned(),
                    },
                });
                id
            };

            if let Some(alias) = graph
                .mapping_aliases
                .iter_mut()
                .find(|a| a.compute == gpu_id && a.domain == dom_id)
            {
                alias.coherence = CoherenceMode::HardwareCoherent;
                alias.effective_bw_bytes_per_sec = eff_bw;
            } else {
                graph.mapping_aliases.push(MappingAlias {
                    compute: gpu_id,
                    domain: dom_id,
                    coherence: CoherenceMode::HardwareCoherent,
                    effective_bw_bytes_per_sec: eff_bw,
                    fixed_latency_us: 0.25,
                });
            }

            if !graph
                .links
                .iter()
                .any(|l| l.src == host_dom_id && l.dst == dom_id)
            {
                let link_id = LinkId(graph.links.len() as u32);
                graph.links.push(LinkEdge {
                    id: link_id,
                    name: "host_to_igpu_uma".to_owned(),
                    src: host_dom_id,
                    dst: dom_id,
                    mechanism: TransferMechanism::ZeroCopyView,
                    coherence: CoherenceMode::HardwareCoherent,
                    eff_bw_bytes_per_sec: eff_bw,
                    fixed_latency_us: 0.25,
                    min_efficient_bytes: 64,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::from([mem_cg_id]),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "device_profile".to_owned(),
                    },
                });
            }
            return (gpu_id, dom_id);
        }

        // Discrete GPU: ensure a distinct VRAM BackingGroup (Hbm or Gddr) + PcieRoot + DMA link.
        let lower = self.name.to_ascii_lowercase();
        let is_hbm = contains_any(
            &lower,
            &[
                "a100", "h100", "h200", "b100", "b200", "b300", "gb200", "mi300", "mi325", "mi350",
                "mi355", "gh200",
            ],
        );
        let vram_kind = if is_hbm {
            BackingKind::Hbm
        } else {
            BackingKind::Gddr
        };
        let default_vram = if is_hbm {
            80u64 << 30
        } else {
            max_alloc_bytes.max(16u64 << 30)
        };
        let vram_bg_id = if let Some(bg) = graph
            .backing_groups
            .iter_mut()
            .find(|b| matches!(b.kind, BackingKind::Gddr | BackingKind::Hbm))
        {
            bg.kind = vram_kind;
            bg.id
        } else {
            let id = BackingGroupId(graph.backing_groups.len() as u32);
            graph.backing_groups.push(BackingGroup {
                id,
                name: format!("{}_vram", self.backend_name),
                kind: vram_kind,
                physical_bytes: default_vram,
                os_reserved_bytes: (default_vram / 10).min(2u64 << 30),
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: ProvenanceTag::OsDiscovery {
                    source: "device_profile".to_owned(),
                },
            });
            id
        };

        let vram_phys = graph
            .backing_group(vram_bg_id)
            .map_or(default_vram, |b| b.physical_bytes);
        let vram_dom_id = if let Some(dom) = graph
            .alloc_domains
            .iter_mut()
            .find(|d| d.backing == vram_bg_id)
        {
            dom.id
        } else {
            let id = AllocDomainId(graph.alloc_domains.len() as u32);
            graph.alloc_domains.push(AllocDomain {
                id,
                name: format!("{}_vram_domain", self.backend_name),
                backing: vram_bg_id,
                alignment_bytes: 256,
                domain_cap_bytes: (max_alloc_bytes > 0).then_some(max_alloc_bytes.min(vram_phys)),
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: id.0,
            });
            id
        };

        let pcie_cg_id = if let Some(cg) = graph
            .contention_groups
            .iter()
            .find(|g| g.kind == ContentionKind::PcieRoot)
        {
            cg.id
        } else {
            let id = ContentionGroupId(graph.contention_groups.len() as u32);
            graph.contention_groups.push(ContentionGroup {
                id,
                name: "pcie_root".to_owned(),
                kind: ContentionKind::PcieRoot,
                agg_bw_bytes_per_sec: 52_000_000_000.0,
                max_power_watts: None,
                active_load_ewma: 0.0,
            });
            id
        };
        let host_mem_cg = graph
            .contention_groups
            .iter()
            .find(|g| g.kind == ContentionKind::MemController)
            .map(|g| g.id);

        let gpu_id = if let Some(node) = graph
            .compute_nodes
            .iter_mut()
            .find(|c| c.kind == ComputeKind::DiscreteGpu)
        {
            node.name = self.name.clone();
            node.effective_tflops_fp16 = tflops;
            node.effective_tops_int8 = tops_int8;
            node.contention_groups = InlineContentionGroups::from([pcie_cg_id]);
            node.id
        } else {
            let id = ComputeNodeId(graph.compute_nodes.len() as u32);
            graph.compute_nodes.push(ComputeNode {
                id,
                name: self.name.clone(),
                kind: ComputeKind::DiscreteGpu,
                effective_tflops_fp16: tflops,
                effective_tops_int8: tops_int8,
                dispatch_overhead_us: 15.0,
                max_power_watts: None,
                contention_groups: InlineContentionGroups::from([pcie_cg_id]),
                provenance: ProvenanceTag::OsDiscovery {
                    source: "device_profile".to_owned(),
                },
            });
            id
        };

        if let Some(alias) = graph
            .mapping_aliases
            .iter_mut()
            .find(|a| a.compute == gpu_id && a.domain == vram_dom_id)
        {
            alias.effective_bw_bytes_per_sec = eff_bw;
        } else {
            graph.mapping_aliases.push(MappingAlias {
                compute: gpu_id,
                domain: vram_dom_id,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: eff_bw,
                fixed_latency_us: 0.3,
            });
        }

        if !graph
            .links
            .iter()
            .any(|l| l.src == host_dom_id && l.dst == vram_dom_id)
        {
            let mut cgs = InlineContentionGroups::from([pcie_cg_id]);
            if let Some(mcg) = host_mem_cg {
                let _ = cgs.push(mcg);
            }
            let link_id = LinkId(graph.links.len() as u32);
            graph.links.push(LinkEdge {
                id: link_id,
                name: "host_to_vram_dma".to_owned(),
                src: host_dom_id,
                dst: vram_dom_id,
                mechanism: TransferMechanism::Dma,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 52_000_000_000.0,
                fixed_latency_us: 15.0,
                min_efficient_bytes: 4096,
                max_queue_depth: 64,
                contention_groups: cgs,
                supports_multi_hop: true,
                verified: true,
                provenance: ProvenanceTag::OsDiscovery {
                    source: "device_profile".to_owned(),
                },
            });
        }

        (gpu_id, vram_dom_id)
    }
}
