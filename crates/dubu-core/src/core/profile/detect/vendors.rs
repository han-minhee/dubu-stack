use super::parsers::{
    contains_any, has_token, parse_adreno_x_gen, parse_amd_gfx, parse_apple_m_gen,
    parse_intel_xe_gen, parse_mali_g_gen, parse_nvidia_sm,
};
use super::{DeviceProfile, TargetFamily};
use crate::core::profile::plan::ArchGen;

impl DeviceProfile {
    /// True on Apple M5/M6/M7+ silicon exposing GPU Neural Accelerators (Metal 4 cooperative tensors).
    #[inline]
    pub fn is_apple_m5_plus(&self) -> bool {
        if self.family != TargetFamily::AppleSilicon {
            return false;
        }
        if let Some(arch) = self.arch_gen {
            return arch.is_apple_m5_plus();
        }
        parse_apple_m_gen(&self.name.to_ascii_lowercase()).is_some_and(|g| g >= 5)
    }

    /// Detect the best device profile from runtime adapter properties using forward-compatible
    /// numeric ISA generation parsing first and SKU names only as optional refinements.
    pub fn detect(
        adapter_name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_memory: bool,
    ) -> Self {
        let lower = adapter_name.to_ascii_lowercase();
        let backend_lower = backend_name.to_ascii_lowercase();

        if backend_lower == "cpu" || (!unified_memory && contains_any(&lower, &["cpu", "llvmpipe"]))
        {
            let cores = std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(8);
            return Self {
                name: adapter_name.to_owned(),
                family: TargetFamily::Cpu,
                backend_name: backend_name.to_owned(),
                plane_dim: 1,
                max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
                estimated_bandwidth_gbs: 50.0,
                estimated_tflops_fp16: 1.5,
                last_level_cache_bytes: 32 * 1024 * 1024,
                supports_f16: false,
                supports_cmma: false,
                unified_memory: false,
                dense_gemv_max_batch: 4,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 1,
                kv_row_pad_bytes: 0,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
                arch_gen: None,
                estimated_compute_units: cores,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        // 1. NVIDIA (check before Apple so "Tesla M4" / "Quadro M4000" never misclassify;
        // match "tegra"/"orin"/"thor" as whole tokens so "integrated" never matches "tegra")
        if parse_nvidia_sm(&lower).is_some()
            || has_token(&lower, "tegra")
            || has_token(&lower, "orin")
            || has_token(&lower, "thor")
            || contains_any(
                &lower,
                &[
                    "nvidia",
                    "geforce",
                    "rtx",
                    "gtx",
                    "quadro",
                    "tesla",
                    "rubin",
                    "gb10",
                    "gb200",
                    "gb300",
                    "gr200",
                    "dgx spark",
                    "rtx spark",
                    "gh200",
                    "h100",
                    "h200",
                    "b100",
                    "b200",
                    "b300",
                    "l40",
                    "a100",
                    "jetson",
                ],
            )
        {
            return Self::for_nvidia_with_hint(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 2. Intel Arc / Iris / Xe (Alchemist..Panther Lake..Celestial/Druid Xe4+)
        if parse_intel_xe_gen(&lower).is_some()
            || contains_any(
                &lower,
                &[
                    "intel",
                    "arc ",
                    "battlemage",
                    "celestial",
                    "druid",
                    "lunar lake",
                    "panther lake",
                    "meteor lake",
                    "arrow lake",
                    "b770",
                    "b580",
                    "b570",
                    "b390",
                    "a770",
                    "140v",
                    "130v",
                    "iris",
                    "uhd",
                ],
            )
        {
            return Self::for_intel_with_hint(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 3. Qualcomm Adreno (check before generic GPU)
        if contains_any(
            &lower,
            &[
                "adreno",
                "qualcomm",
                "snapdragon",
                "x4-",
                "x4 ",
                "x3-",
                "x3 ",
                "x2-90",
                "x2-",
                "x1-85",
            ],
        ) || lower.ends_with(" x3")
            || lower.ends_with(" x4")
        {
            return Self::for_adreno(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        // 4. ARM Mali / Immortalis (check before Apple so Mali-G715 etc. stay distinct)
        if contains_any(&lower, &["mali", "immortalis"]) {
            return Self::for_arm_mali(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        // 5. AMD (Strix/Gorgon Halo UMA, Ryzen AI iGPUs, RDNA 3/4/5+ UDNA & CDNA 3/4+)
        if parse_amd_gfx(&lower).is_some()
            || contains_any(
                &lower,
                &[
                    "amd", "radeon", "instinct", "udna", "rdna", "strix", "gorgon", "krackan",
                    "8060s", "8050s", "8040s", "890m", "880m", "860m", "840m", "780m", "760m",
                    "rx 9070", "rx 9060", "r9700", "rx 7900", "mi300", "mi325", "mi350", "mi355",
                ],
            )
        {
            return Self::for_amd(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 6. Apple Silicon (explicit "apple", Metal backend + M<N>, or M<N> Pro/Max/Ultra)
        let has_apple_m = parse_apple_m_gen(&lower).is_some();
        if lower.contains("apple")
            || (backend_lower.contains("metal") && has_apple_m)
            || (has_apple_m && contains_any(&lower, &["pro", "max", "ultra"]))
        {
            return Self::for_apple_silicon(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        let effective_plane = if plane_dim == 0 { 32 } else { plane_dim };
        Self {
            name: adapter_name.to_owned(),
            family: TargetFamily::GenericGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: effective_plane,
            max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
            estimated_bandwidth_gbs: if supports_cmma && max_shared_mem_bytes >= 65536 {
                256.0
            } else {
                100.0
            },
            estimated_tflops_fp16: if supports_cmma { 32.0 } else { 10.0 },
            last_level_cache_bytes: if max_shared_mem_bytes >= 65536 {
                32 * 1024 * 1024
            } else {
                8 * 1024 * 1024
            },
            supports_f16: true,
            supports_cmma,
            unified_memory,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen: None,
            estimated_compute_units: if supports_cmma { 32 } else { 16 },
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    pub fn for_amd(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_hint: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let gfx_num = parse_amd_gfx(&lower).or_else(|| {
            if contains_any(&lower, &["udna", "rdna 5", "rdna5"]) {
                Some(1300)
            } else if contains_any(
                &lower,
                &["rdna 4", "rdna4", "rx 9", "9070", "9060", "r9700"],
            ) {
                Some(1200)
            } else if lower.contains("gorgon") {
                Some(1153)
            } else if contains_any(&lower, &["strix halo", "8060s", "8050s", "8040s"]) {
                Some(1151)
            } else if contains_any(&lower, &["strix point", "890m"]) {
                Some(1150)
            } else if contains_any(&lower, &["780m", "760m"]) {
                Some(1103)
            } else if contains_any(&lower, &["rx 7", "7900"]) {
                Some(1100)
            } else if contains_any(&lower, &["mi355", "mi350"]) {
                Some(950)
            } else if contains_any(&lower, &["mi325", "mi300", "instinct"]) {
                Some(942)
            } else {
                None
            }
        });
        let arch_gen = gfx_num.map(ArchGen::AmdGfx);

        let is_halo = matches!(gfx_num, Some(1151..=1153))
            || contains_any(&lower, &["8060s", "8050s", "8040s", "strix halo", "gorgon"]);
        if is_halo {
            let (bw, tflops) = if matches!(gfx_num, Some(1152..=1153)) || lower.contains("gorgon") {
                (307.2, 64.0)
            } else {
                (256.0, 59.0)
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
                estimated_bandwidth_gbs: bw,
                estimated_tflops_fp16: tflops,
                last_level_cache_bytes: 32 * 1024 * 1024,
                supports_f16: true,
                supports_cmma,
                unified_memory: true,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 32,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
                arch_gen,
                estimated_compute_units: 40,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        let is_cdna = gfx_num.is_some_and(|g| (900..1000).contains(&g))
            || contains_any(&lower, &["mi355", "mi350", "mi325", "mi300", "instinct"]);
        let known_discrete_amd = contains_any(
            &lower,
            &[
                "rx 9",
                "rx 7",
                "rx 6",
                "9070",
                "9060",
                "r9700",
                "7900",
                "radeon pro w",
            ],
        );
        let is_future_rdna_uma =
            unified_hint && !known_discrete_amd && !is_cdna && gfx_num.is_some_and(|g| g >= 1200);
        if is_future_rdna_uma {
            let (bw, tflops) = if gfx_num.is_some_and(|g| g >= 1300) {
                (384.0, 96.0)
            } else {
                (307.2, 72.0)
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(65536),
                estimated_bandwidth_gbs: bw,
                estimated_tflops_fp16: tflops,
                last_level_cache_bytes: 32 * 1024 * 1024,
                supports_f16: true,
                supports_cmma,
                unified_memory: true,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 32,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
                arch_gen,
                estimated_compute_units: 48,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        let is_rdna_discrete = known_discrete_amd
            || (!unified_hint
                && (gfx_num.is_some_and(|g| g >= 1200 || (1100..=1102).contains(&g))
                    || contains_any(&lower, &["udna", "rdna 5", "rdna5"])));
        if is_cdna || is_rdna_discrete {
            let is_cdna4_plus = gfx_num.is_some_and(|g| (950..1000).contains(&g))
                || contains_any(&lower, &["mi355", "mi350"]);
            let is_udna_plus = gfx_num.is_some_and(|g| g >= 1300);
            let (bw, tflops, cus) = if is_cdna4_plus {
                (8000.0, 2300.0, 256)
            } else if lower.contains("mi325") {
                (6000.0, 1300.0, 304)
            } else if is_cdna {
                (5300.0, 1300.0, 304)
            } else if is_udna_plus {
                (1024.0, 160.0, 96)
            } else if contains_any(&lower, &["7900", "gfx1100"]) {
                (960.0, 122.0, 96)
            } else if gfx_num.is_some_and(|g| g >= 1200) || contains_any(&lower, &["9070", "r9700"])
            {
                (640.0, 97.0, 64)
            } else {
                (480.0, 52.0, 48)
            };
            let default_plane = if is_cdna { 64 } else { 32 };
            let llc = if is_cdna {
                256 * 1024 * 1024
            } else if is_udna_plus || contains_any(&lower, &["7900", "gfx1100"]) {
                96 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            let lds_floor = if is_cdna4_plus { 163840 } else { 65536 };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdDiscrete,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 {
                    default_plane
                } else {
                    plane_dim
                },
                max_shared_mem_bytes: max_shared_mem_bytes.max(lds_floor),
                estimated_bandwidth_gbs: bw,
                estimated_tflops_fp16: tflops,
                last_level_cache_bytes: llc,
                supports_f16: true,
                supports_cmma,
                unified_memory: false,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 128,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
                arch_gen,
                estimated_compute_units: cus,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        // Smaller RDNA UMA iGPUs (Strix Point / Krackan / Phoenix / Hawk Point) or generic unified Radeon.
        let is_mobile_igpu = matches!(gfx_num, Some(1150 | 1103))
            || contains_any(
                &lower,
                &[
                    "890m",
                    "880m",
                    "860m",
                    "840m",
                    "780m",
                    "760m",
                    "strix point",
                    "krackan",
                ],
            );
        if is_mobile_igpu || unified_hint {
            let is_gfx1150 = gfx_num == Some(1150) || contains_any(&lower, &["gfx1150", "890m"]);
            let shared_floor = if backend_name.eq_ignore_ascii_case("rocm-hip") {
                65536
            } else {
                32768
            };
            let llc = if is_gfx1150 {
                2 * 1024 * 1024
            } else {
                16 * 1024 * 1024
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(shared_floor),
                estimated_bandwidth_gbs: 120.0,
                estimated_tflops_fp16: 18.0,
                last_level_cache_bytes: llc,
                supports_f16: true,
                supports_cmma,
                unified_memory: true,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 64,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
                arch_gen,
                estimated_compute_units: 16,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        Self {
            name: name.to_owned(),
            family: TargetFamily::AmdDiscrete,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: 384.0,
            estimated_tflops_fp16: 45.0,
            last_level_cache_bytes: 32 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: false,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 128,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen,
            estimated_compute_units: 36,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// AMD Strix Halo / Gorgon Halo (`gfx1151`..`gfx1153`).
    pub fn for_strix_halo(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self::for_amd(
            name,
            backend_name,
            plane_dim,
            max_shared_mem_bytes,
            supports_cmma,
            true,
        )
    }

    /// Apple Silicon M1..M7+ Base/Pro/Max/Ultra UMA (32-wide simdgroup, numeric M-gen scaling).
    pub fn for_apple_silicon(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let m_gen = parse_apple_m_gen(&lower);
        let arch_gen = m_gen.map(ArchGen::AppleM);
        let is_m4 = m_gen == Some(4);
        let is_m5_plus = m_gen.is_some_and(|g| g >= 5);
        let is_m6_plus = m_gen.is_some_and(|g| g >= 6);
        let (bw, tflops, llc, max_gemv_b, cus) = if lower.contains("ultra") {
            let (bw, tflops) = if is_m6_plus {
                (1400.0, 340.0)
            } else if is_m5_plus {
                (1200.0, 260.0)
            } else if is_m4 {
                (1092.0, 72.0)
            } else {
                (800.0, 54.0)
            };
            (bw, tflops, 64 * 1024 * 1024, 8, 80)
        } else if lower.contains("max") {
            let (bw, tflops) = if is_m6_plus {
                (700.0, 170.0)
            } else if is_m5_plus {
                (614.4, 130.0)
            } else if is_m4 {
                (546.0, 36.0)
            } else {
                (400.0, 27.0)
            };
            (bw, tflops, 32 * 1024 * 1024, 8, 40)
        } else if lower.contains("pro") {
            let (bw, tflops) = if is_m6_plus {
                (350.0, 85.0)
            } else if is_m5_plus {
                (307.2, 65.0)
            } else {
                (273.0, 18.0)
            };
            (bw, tflops, 24 * 1024 * 1024, 6, 20)
        } else if is_m6_plus {
            (180.0, 42.0, 16 * 1024 * 1024, 6, 12)
        } else if is_m5_plus {
            (153.6, 32.0, 16 * 1024 * 1024, 6, 10)
        } else if is_m4 {
            (120.0, 9.2, 16 * 1024 * 1024, 6, 10)
        } else {
            (100.0, 7.0, 16 * 1024 * 1024, 6, 8)
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::AppleSilicon,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: llc,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: max_gemv_b,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 0,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// Qualcomm Snapdragon X / X2 / X3 / X4+ Adreno (64-wide subgroup, numeric X-gen scaling).
    pub fn for_adreno(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let x_gen = parse_adreno_x_gen(&lower);
        let arch_gen = x_gen.map(ArchGen::AdrenoX);
        let (bw, tflops, ahpm, cus) = match x_gen {
            Some(g) if g >= 4 => (307.2, 24.0, 32 * 1024 * 1024, 24),
            Some(3) => (256.0, 16.0, 24 * 1024 * 1024, 20),
            Some(2) => (228.0, 12.0, 21 * 1024 * 1024, 16),
            _ => (134.4, 4.6, 12 * 1024 * 1024, 12),
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::QualcommAdreno,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 64 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: ahpm,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// NVIDIA GeForce / RTX / Data Center / Unified GB10, Jetson Thor, and future Rubin `sm_130+`.
    pub fn for_nvidia(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self::for_nvidia_with_hint(
            name,
            backend_name,
            plane_dim,
            max_shared_mem_bytes,
            supports_cmma,
            false,
        )
    }

    fn for_nvidia_with_hint(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_hint: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let sm_num = parse_nvidia_sm(&lower).or_else(|| {
            if contains_any(&lower, &["rubin", "gr200", "r200", "r100", "6090", "6080"]) {
                Some(130)
            } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark"]) {
                Some(121)
            } else if contains_any(
                &lower,
                &["5090", "5080", "5070", "5060", "pro 6000", "blackwell"],
            ) {
                Some(120)
            } else if has_token(&lower, "thor") {
                Some(110)
            } else if contains_any(&lower, &["b300", "gb300"]) {
                Some(103)
            } else if contains_any(&lower, &["b200", "b100", "gb200"]) {
                Some(100)
            } else if contains_any(&lower, &["h200", "h100", "gh200", "hopper"]) {
                Some(90)
            } else if contains_any(&lower, &["4090", "4080", "4070", "4060", "l40", "ada"])
                || has_token(&lower, "l4")
            {
                Some(89)
            } else if has_token(&lower, "orin") {
                Some(87)
            } else if contains_any(
                &lower,
                &["3090", "3080", "3070", "3060", "a6000", "a40", "a30", "a10"],
            ) {
                Some(86)
            } else if lower.contains("a100") {
                Some(80)
            } else if has_token(&lower, "t4") {
                Some(75)
            } else {
                None
            }
        });
        let arch_gen = sm_num.map(ArchGen::NvidiaSm);

        let known_discrete_brand = contains_any(&lower, &["tesla", "geforce", "quadro", "gtx"])
            || (lower.contains("rtx") && !lower.contains("spark"));
        let unified = has_token(&lower, "orin")
            || has_token(&lower, "thor")
            || has_token(&lower, "tegra")
            || contains_any(
                &lower,
                &[
                    "gb10",
                    "gb200",
                    "gb300",
                    "gr200",
                    "gh200",
                    "dgx spark",
                    "rtx spark",
                    "grace",
                    "jetson",
                ],
            )
            || (unified_hint && !known_discrete_brand && sm_num.is_some_and(|s| s >= 121));
        let (bw, tflops, cus) = if unified {
            if contains_any(&lower, &["gr200"]) || sm_num.is_some_and(|s| s >= 130) {
                (12000.0, 3500.0, 192)
            } else if contains_any(&lower, &["gb300", "gb200"]) {
                (8000.0, 2250.0, 160)
            } else if lower.contains("gh200") {
                (4000.0, 989.0, 132)
            } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark", "thor"]) {
                (273.0, 250.0, 48)
            } else {
                (273.0, 100.0, 16)
            }
        } else if sm_num.is_some_and(|s| s >= 130) {
            (2400.0, 650.0, 192)
        } else if contains_any(&lower, &["b300", "b200", "b100"]) {
            (8000.0, 2250.0, 160)
        } else if lower.contains("h200") {
            (4800.0, 989.0, 132)
        } else if lower.contains("h100") {
            (3350.0, 989.0, 132)
        } else if lower.contains("a100") {
            (2039.0, 312.0, 108)
        } else if lower.contains("l40s") {
            (864.0, 362.0, 142)
        } else if lower.contains("l40") {
            (864.0, 181.0, 142)
        } else if has_token(&lower, "l4") {
            (300.0, 121.0, 58)
        } else if has_token(&lower, "t4") {
            (300.0, 65.0, 40)
        } else if contains_any(&lower, &["5090", "pro 6000"]) {
            (1792.0, 419.0, 170)
        } else if lower.contains("4090") {
            (1008.0, 330.0, 128)
        } else if contains_any(&lower, &["5080", "4080"]) {
            (960.0, 220.0, 84)
        } else if lower.contains("5070") {
            (896.0, 180.0, 64)
        } else if lower.contains("3090") {
            (936.0, 142.0, 82)
        } else if lower.contains("3080") {
            (760.0, 119.0, 68)
        } else if lower.contains("a6000") {
            (768.0, 155.0, 84)
        } else if lower.contains("a40") {
            (696.0, 150.0, 84)
        } else if lower.contains("3070") {
            (448.0, 81.0, 46)
        } else if lower.contains("3060") {
            (360.0, 51.0, 28)
        } else {
            (504.0, 110.0, 48)
        };
        let llc = if contains_any(&lower, &["pro 6000"]) || sm_num.is_some_and(|s| s >= 130) {
            128 * 1024 * 1024
        } else if contains_any(&lower, &["b300", "b200", "b100", "gb300", "gb200"]) {
            126 * 1024 * 1024
        } else if contains_any(&lower, &["l40", "5090"]) {
            96 * 1024 * 1024
        } else if lower.contains("4090") {
            72 * 1024 * 1024
        } else if contains_any(&lower, &["h200", "h100", "gh200"]) {
            50 * 1024 * 1024
        } else if has_token(&lower, "l4") {
            48 * 1024 * 1024
        } else if lower.contains("a100") {
            40 * 1024 * 1024
        } else if contains_any(&lower, &["3090", "3080", "a6000", "a40", "a30", "a10"]) {
            6 * 1024 * 1024
        } else if contains_any(&lower, &["3070", "3060"]) {
            4 * 1024 * 1024
        } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark"]) {
            24 * 1024 * 1024
        } else if has_token(&lower, "orin") || has_token(&lower, "t4") {
            4 * 1024 * 1024
        } else if unified {
            32 * 1024 * 1024
        } else {
            64 * 1024 * 1024
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::NvidiaGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(49152),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: llc,
            supports_f16: true,
            supports_cmma,
            unified_memory: unified,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 128,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// Intel Arc discrete & Lunar/Panther/Arrow Lake/Celestial/Druid Xe4+ GPU (16-wide Xe subgroup).
    pub fn for_intel(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self::for_intel_with_hint(
            name,
            backend_name,
            plane_dim,
            max_shared_mem_bytes,
            supports_cmma,
            true,
        )
    }

    fn for_intel_with_hint(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_hint: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let xe_gen = parse_intel_xe_gen(&lower);
        let arch_gen = xe_gen.map(ArchGen::IntelXe);
        let explicitly_integrated = contains_any(
            &lower,
            &[
                "integrated",
                "lake",
                "140v",
                "130v",
                "b390",
                "b0a0",
                "45216",
            ],
        );
        let discrete = !explicitly_integrated
            && (contains_any(
                &lower,
                &[
                    "b770",
                    "b580",
                    "b570",
                    "c770",
                    "c580",
                    "c570",
                    "a770",
                    "a750",
                    "a580",
                    "pro b",
                    "pro a",
                    "battlemage",
                    "alchemist",
                    "celestial",
                    "druid",
                    "discrete",
                ],
            ) || (!unified_hint && xe_gen.is_some_and(|g| g >= 2)));
        let is_panther_4xe3 = contains_any(&lower, &["b0a0", "spirv_32902_45216", "_45216"]);
        let (bw, tflops, llc, shared_floor, cus) = if discrete {
            if xe_gen.is_some_and(|g| g >= 4) {
                (640.0, 96.0, 24 * 1024 * 1024, 65536, 32)
            } else if lower.contains("a770") {
                (560.0, 35.0, 16 * 1024 * 1024, 65536, 32)
            } else if lower.contains("b570") {
                (380.0, 48.0, 18 * 1024 * 1024, 65536, 18)
            } else {
                (456.0, 58.0, 18 * 1024 * 1024, 65536, 20)
            }
        } else if is_panther_4xe3 {
            // Panther Lake-H 4-Xe3 (0x8086:0xb0a0): 4 MiB L2, 48 KiB SLM; SMBIOS calibrates actual DDR5/LPDDR5x BW.
            (136.0, 16.0, 4 * 1024 * 1024, 49152, 4)
        } else if xe_gen.is_some_and(|g| g >= 4) {
            (204.8, 36.0, 16 * 1024 * 1024, 49152, 16)
        } else if xe_gen == Some(3) || contains_any(&lower, &["panther", "b390"]) {
            (153.6, 24.0, 16 * 1024 * 1024, 49152, 12)
        } else if supports_cmma {
            (136.0, 16.0, 8 * 1024 * 1024, 49152, 8)
        } else {
            (136.0, 16.0, 8 * 1024 * 1024, 32768, 8)
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::IntelGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 16 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(shared_floor),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: llc,
            supports_f16: true,
            supports_cmma,
            unified_memory: !discrete,
            dense_gemv_max_batch: 6,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// ARM Mali / Immortalis mobile & edge UMA GPUs (16-wide warp, numeric G-gen scaling).
    pub fn for_arm_mali(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let g_gen = parse_mali_g_gen(&lower);
        let arch_gen = g_gen.map(ArchGen::ArmMaliG);
        let (bw, tflops, cus) = match g_gen {
            Some(g) if g >= 1000 => (102.0, 9.0, 16),
            Some(g) if g >= 900 => (85.0, 6.0, 14),
            Some(g) if g >= 720 => (76.0, 4.5, 12),
            _ => (68.0, 3.5, 10),
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::ArmMali,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 16 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: 8 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 6,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }
}
