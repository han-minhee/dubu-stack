use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use dubu_bench::bench::behavioral::{analyze_reasoning_length, extract_final_answer};
use dubu_core::core::DType;
use dubu_core::gguf::{GgmlType, GgufFile, GgufMetadata, GgufValue, GgufWriter};
use dubu_core::hal::{HalError, HalProgress, Queue, QueueKind};
use dubu_core::ledger::BudgetLedger;
use dubu_core::objects::{
    FenceToken, LayoutEncoding, ObjectCatalog, ObjectId, ObjectKey, PlacementUnit, QueueId,
    Representation,
};
use dubu_core::plan::{
    DecodePolicy, MoeMissPolicy, ObjectiveWeights, PlacementPlanner, PrefillPolicy,
    compile_execution_template,
};
use dubu_core::residency::ResidencyEngine;
use dubu_core::sched::{DecodeStepInput, ExecutionScheduler};
use dubu_core::topo::{ProvenanceTag, rtx5090_ddr5, strix_halo_128gb};
use dubu_models::models::arch::{
    CpuExpert, CpuFrontierFfn, HostMoeLayout, HostSpilledMoeProj, PackedMoeProj, cpu_forward_ffn,
};
use dubu_models::models::{FfnActivation, FrontierConfig, ModelArch, ModelConfig};
use dubu_tokenizer::tokenizer::{ChatMessage, StreamingDecoder, Tokenizer};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates to the system allocator and counts only on the tracking thread.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn allocs_during(mut f: impl FnMut()) -> usize {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            let _ = TRACKING.try_with(|t| t.set(false));
        }
    }
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let _guard = ResetGuard;
    f();
    drop(_guard);
    ALLOC_COUNT.with(|c| c.get())
}

struct TestQueue {
    qid: QueueId,
    val: u64,
}

impl HalProgress for TestQueue {
    fn completed_fence(&self, _queue_id: QueueId) -> u64 {
        self.val
    }

    fn submitted_fence(&self, _queue_id: QueueId) -> u64 {
        self.val
    }
}

impl Queue for TestQueue {
    fn queue_id(&self) -> QueueId {
        self.qid
    }

    fn kind(&self) -> QueueKind {
        QueueKind::Compute
    }

    fn next_fence(&mut self) -> FenceToken {
        self.val += 1;
        FenceToken {
            queue_id: self.qid,
            value: self.val,
        }
    }

    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError> {
        Ok(self.next_fence())
    }
}

fn build_scheduler(graph: &dubu_core::topo::ResourceGraph) -> ExecutionScheduler {
    let mut ledger = BudgetLedger::new(graph, false).unwrap();
    let mut catalog = ObjectCatalog::new();
    for i in 0..8u64 {
        catalog
            .register(PlacementUnit::new(
                ObjectId(i + 1),
                ObjectKey::MoeExpertPack {
                    layer: 0,
                    expert_id: i as u32,
                },
                Representation {
                    format_code: 1,
                    layout: LayoutEncoding::ExpertPackAligned,
                    byte_len: 1 << 20,
                    alignment_bytes: 4096,
                    compressed: false,
                },
            ))
            .unwrap();
    }
    let planner = PlacementPlanner::new(false);
    let init = planner
        .plan_initial_placement(graph, &mut ledger, &catalog, ObjectiveWeights::default())
        .unwrap();
    let hot: Vec<ObjectId> = (1..=4).map(ObjectId).collect();
    let tmpl = Arc::new(compile_execution_template(
        1,
        graph,
        &init,
        &hot,
        MoeMissPolicy {
            run_on_cpu_max_batch: 8,
            max_async_stage_inflight: 4,
            row_group_prefill: true,
        },
        PrefillPolicy::default(),
        DecodePolicy::default(),
        None,
        18.3,
    ));
    let residency = ResidencyEngine::new(graph);
    ExecutionScheduler::new(tmpl, residency, ledger, 8, 16)
}

#[test]
fn steady_state_decode_zero_alloc_and_repeat_deterministic() {
    let uma_graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let staged_graph = rtx5090_ddr5(false, ProvenanceTag::VendorSpec);

    for (label, graph) in [("uma_direct", &uma_graph), ("staged_hetero", &staged_graph)] {
        for (pattern_label, routed) in [
            ("mixed_hot_cold", &[0u32, 1, 5, 6][..]),
            ("all_cold", &[4u32, 5, 6, 7][..]),
        ] {
            let mut sched = build_scheduler(graph);
            let mut q = TestQueue {
                qid: QueueId(0),
                val: 0,
            };
            let progress = TestQueue {
                qid: QueueId(0),
                val: 0,
            };
            let _ = sched
                .step_decode(
                    &DecodeStepInput {
                        seq_slot: 0,
                        kv_tail_offset: 64,
                        routed_experts: routed,
                    },
                    &mut q,
                    &progress,
                )
                .unwrap();

            let allocs = allocs_during(|| {
                for step in 0..500u64 {
                    let _ = sched
                        .step_decode(
                            &DecodeStepInput {
                                seq_slot: 0,
                                kv_tail_offset: step * 128 + 64,
                                routed_experts: routed,
                            },
                            &mut q,
                            &progress,
                        )
                        .unwrap();
                }
            });
            assert_eq!(
                allocs, 0,
                "{label}/{pattern_label}: expected 0 heap allocs during steady decode, got {allocs}"
            );
        }

        // Identical inputs from two fresh schedulers must produce identical decode outcomes.
        let mut a = build_scheduler(graph);
        let mut b = build_scheduler(graph);
        let mut qa = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        let mut qb = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        let pa = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        let pb = TestQueue {
            qid: QueueId(0),
            val: 0,
        };
        for step in 0..64u64 {
            let routed = [
                (step % 8) as u32,
                ((step * 3 + 1) % 8) as u32,
                ((step * 5 + 4) % 8) as u32,
            ];
            let input = DecodeStepInput {
                seq_slot: (step % 4) as u32,
                kv_tail_offset: step * 128,
                routed_experts: &routed,
            };
            let oa = a.step_decode(&input, &mut qa, &pa).unwrap();
            let ob = b.step_decode(&input, &mut qb, &pb).unwrap();
            assert_eq!(oa, ob, "{label}: step {step} outcome not deterministic");
        }
    }
}

fn arch_profile(arch: ModelArch) -> (&'static str, bool, bool) {
    // Exhaustive match: adding a ModelArch variant makes this test fail to compile
    // until the new architecture is reviewed here.
    match arch {
        ModelArch::Llama => ("llama", false, false),
        ModelArch::Qwen2 => ("qwen2", true, false),
        ModelArch::Qwen3 => ("qwen3", true, false),
        ModelArch::Qwen3Moe => ("qwen3moe", true, false),
        ModelArch::Mixtral => ("llama", false, false),
        ModelArch::Qwen4 => ("qwen4exp", true, true),
        ModelArch::Gemma4 => ("gemma4", true, true),
        ModelArch::DeepSeekV41 => ("deepseek41", false, true),
        ModelArch::Inkling2 => ("inkling2", false, true),
        ModelArch::Inkling2Loop => ("inkling2_loop", false, true),
        ModelArch::MiniMaxM3 => ("minimax-m3", true, true),
        ModelArch::Hy4Flash => ("hy_v4_flash", false, true),
        ModelArch::Ernie55 => ("ernie5_5", false, true),
        ModelArch::NemoChonk => ("nemochonk", false, true),
        ModelArch::MuseGlimmer => ("muse-glimmer", false, true),
        ModelArch::Ling3 => ("ling3", false, true),
        ModelArch::Llada3Live => ("llada3_live", false, true),
        ModelArch::FishOmni => ("fish_omni", false, true),
    }
}

const ALL_ARCHS: [ModelArch; 18] = [
    ModelArch::Llama,
    ModelArch::Qwen2,
    ModelArch::Qwen3,
    ModelArch::Qwen3Moe,
    ModelArch::Mixtral,
    ModelArch::Qwen4,
    ModelArch::Gemma4,
    ModelArch::DeepSeekV41,
    ModelArch::Inkling2,
    ModelArch::Inkling2Loop,
    ModelArch::MiniMaxM3,
    ModelArch::Hy4Flash,
    ModelArch::Ernie55,
    ModelArch::NemoChonk,
    ModelArch::MuseGlimmer,
    ModelArch::Ling3,
    ModelArch::Llada3Live,
    ModelArch::FishOmni,
];

#[test]
fn all_model_arch_capability_and_parse_invariants_cover_every_variant() {
    let mut prefixes = Vec::new();
    for arch in ALL_ARCHS {
        let (prefix, neox, frontier) = arch_profile(arch);
        assert_eq!(arch.prefix(), prefix, "prefix mismatch for {arch:?}");
        assert_eq!(arch.uses_neox_rope(), neox, "neox flag for {arch:?}");
        assert_eq!(arch.is_frontier(), frontier, "frontier flag for {arch:?}");

        let has_experts = matches!(arch, ModelArch::Mixtral);
        assert_eq!(
            ModelArch::from_gguf_arch(prefix, has_experts).unwrap(),
            arch,
            "prefix {prefix} did not round-trip for {arch:?}"
        );
        assert_eq!(
            ModelArch::from_gguf_arch(&prefix.to_ascii_uppercase(), has_experts).unwrap(),
            arch,
            "arch detection must be case-insensitive for {arch:?}"
        );
        prefixes.push(prefix);
    }

    // Only Llama/Mixtral intentionally share the "llama" GGUF prefix.
    prefixes.sort_unstable();
    let mut dups = Vec::new();
    for pair in prefixes.windows(2) {
        if pair[0] == pair[1] {
            dups.push(pair[0]);
        }
    }
    assert_eq!(dups, vec!["llama"]);

    let aliases = [
        ("llama", true, ModelArch::Mixtral),
        ("llama", false, ModelArch::Llama),
        ("qwen3", true, ModelArch::Qwen3Moe),
        ("qwen4", false, ModelArch::Qwen4),
        ("deepseek-v4.1", false, ModelArch::DeepSeekV41),
        ("deepseek_v4.1", false, ModelArch::DeepSeekV41),
        ("deepseek4", false, ModelArch::DeepSeekV41),
        ("inkling2-loop", false, ModelArch::Inkling2Loop),
        ("minimax_m3", false, ModelArch::MiniMaxM3),
        ("minimaxm3", false, ModelArch::MiniMaxM3),
        ("hy-v4-flash", false, ModelArch::Hy4Flash),
        ("hy4_flash", false, ModelArch::Hy4Flash),
        ("ernie55", false, ModelArch::Ernie55),
        ("ernie-5.5", false, ModelArch::Ernie55),
        ("ernie5_5_moe", false, ModelArch::Ernie55),
        ("mistral5", false, ModelArch::NemoChonk),
        ("mistral-5", false, ModelArch::NemoChonk),
        ("muse_glimmer", false, ModelArch::MuseGlimmer),
        ("museglimmer", false, ModelArch::MuseGlimmer),
        ("bailing_moe_v3", false, ModelArch::Ling3),
        ("bailing_moe_v3_vl", false, ModelArch::Ling3),
        ("bailing_hybrid", false, ModelArch::Ling3),
        ("llada3_live_text", false, ModelArch::Llada3Live),
        ("llada3-live", false, ModelArch::Llada3Live),
        ("llada_live", false, ModelArch::Llada3Live),
        ("fish_omni_text", false, ModelArch::FishOmni),
        ("drama3", false, ModelArch::FishOmni),
        ("drama-3", false, ModelArch::FishOmni),
    ];
    for (alias, has_experts, expected) in aliases {
        assert_eq!(
            ModelArch::from_gguf_arch(alias, has_experts).unwrap(),
            expected,
            "alias {alias} failed"
        );
    }
    assert!(ModelArch::from_gguf_arch("unknown_arch", false).is_err());

    // Parse a minimal GGUF config for every architecture to exercise the host-side
    // dispatch parsing path without touching GPU/NPU hardware.
    let dir = tempfile::tempdir().unwrap();
    let emb_bytes = vec![0u8; 4 * 8 * 4];
    for arch in ALL_ARCHS {
        let (prefix, neox, _) = arch_profile(arch);
        let gguf_arch = match arch {
            ModelArch::Mixtral => "mixtral",
            ModelArch::Qwen3Moe => "qwen3moe",
            _ => prefix,
        };
        let mut gw = GgufWriter::new();
        gw.add_str("general.architecture", gguf_arch);
        gw.add_u32(format!("{gguf_arch}.block_count"), 1);
        gw.add_u32(format!("{gguf_arch}.embedding_length"), 8);
        gw.add_u32(format!("{gguf_arch}.feed_forward_length"), 16);
        gw.add_u32(format!("{gguf_arch}.attention.head_count"), 1);
        gw.add_u32(format!("{gguf_arch}.attention.head_count_kv"), 1);
        gw.add_u32(format!("{gguf_arch}.attention.key_length"), 8);
        gw.add_tensor("token_embd.weight", vec![4, 8], GgmlType::F32, &emb_bytes);
        let path = dir.path().join(format!("arch_{gguf_arch}.gguf"));
        gw.write_to(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let cfg = ModelConfig::from_gguf(&gguf).unwrap_or_else(|e| {
            panic!("ModelConfig::from_gguf failed for {arch:?} ({gguf_arch}): {e}")
        });
        assert_eq!(cfg.arch, arch, "parsed arch mismatch for {arch:?}");
        assert_eq!(
            cfg.rope_neox, neox,
            "ModelConfig rope_neox must follow ModelArch::uses_neox_rope for {arch:?}"
        );
        assert_eq!(cfg.hidden_size, 8);
        assert_eq!(cfg.max_context_len, 8192);
    }
}

fn host_spilled(layout: HostMoeLayout, planes: Vec<Vec<u8>>) -> HostSpilledMoeProj {
    HostSpilledMoeProj {
        layout,
        n_experts: 4,
        rows_per_expert: 3,
        cols: 8,
        padded_rows: 4,
        planes,
    }
}

#[test]
fn packed_expert_host_spill_metadata_and_byte_accounting_invariants() {
    let n_exp = 4usize;
    let rows = 3usize;
    let cols = 8usize;
    let padded = 4usize;
    let k_used = 2usize;

    let q8_soa = HostMoeLayout::Q8_0SoA {
        qs_row_stride_u32: 2,
        scales_per_row_u32: 1,
    };
    let cases: Vec<(HostMoeLayout, Vec<Vec<u8>>, bool)> = vec![
        (
            HostMoeLayout::F32,
            vec![vec![0x11; n_exp * rows * cols * 4]],
            false,
        ),
        (
            q8_soa,
            vec![
                vec![0x22; n_exp * rows * 2 * 4],
                vec![0x33; n_exp * rows * 4],
            ],
            false,
        ),
        (
            HostMoeLayout::UProg24,
            vec![
                vec![0x44; n_exp * padded * cols * 2],
                vec![0x55; n_exp * padded * cols * 2],
                vec![0x66; n_exp * padded * 4],
            ],
            true,
        ),
        (
            HostMoeLayout::U3Sliced,
            vec![
                vec![0x77; n_exp * padded * cols * 2],
                vec![0x88; n_exp * padded * cols],
                vec![0x99; n_exp * padded * 4],
            ],
            true,
        ),
        (
            HostMoeLayout::U2I8,
            vec![
                vec![0xaa; n_exp * padded * cols],
                vec![0xbb; n_exp * padded * 4],
            ],
            true,
        ),
        (
            HostMoeLayout::GgmlRaw { dtype: DType::Q8_0 },
            vec![vec![0xcc; n_exp * rows * (cols / 32).max(1) * 34]],
            false,
        ),
    ];

    for (layout, planes, fwht) in cases {
        let total: u64 = planes.iter().map(|p| p.len() as u64).sum();
        for p in &planes {
            assert_eq!(
                p.len() % n_exp,
                0,
                "spill planes must divide evenly by n_experts for gather stride"
            );
        }
        let spill = host_spilled(layout, planes.clone());
        assert_eq!(spill.host_bytes(), total);
        assert_eq!(spill.layout, layout);

        let proj = PackedMoeProj::HostSpilled(Box::new(spill.clone()));
        assert!(proj.is_host_spilled());
        assert_eq!(proj.byte_size(), 0);
        assert_eq!(proj.n_experts(), n_exp);
        assert_eq!(proj.rows_per_expert(), rows);
        assert_eq!(proj.cols(), cols);
        assert_eq!(proj.host_bytes(), total);
        assert_eq!(proj.logical_bytes(), total);
        assert_eq!(
            proj.active_gpu_bytes(k_used),
            (total / n_exp as u64) * k_used as u64
        );
        assert_eq!(layout.expects_fwht_input(), fwht, "layout fwht flag");
        assert_eq!(proj.expects_fwht_input(), fwht, "packed fwht flag");

        // Rebuilding from identical bytes is deterministic.
        let again = host_spilled(layout, planes.clone());
        assert_eq!(again.host_bytes(), spill.host_bytes());
        assert_eq!(again.planes, spill.planes);
    }

    // F32 resident vs spill logical size parity: 4 experts * 3 rows * 8 cols * 4 bytes.
    let f32_bytes = n_exp * rows * cols * 4;
    let spill = host_spilled(HostMoeLayout::F32, vec![vec![0u8; f32_bytes]]);
    let proj = PackedMoeProj::HostSpilled(Box::new(spill));
    assert_eq!(proj.logical_bytes(), f32_bytes as u64);
    assert_eq!(proj.active_gpu_bytes(1), (cols * rows * 4) as u64);
}

#[test]
fn packed_moe_cpu_grouped_dispatch_matches_per_expert_resident_math() {
    let h = 4usize;
    let inter = 2usize;
    let n_exp = 3usize;
    let k_used = 2usize;

    let frontier = FrontierConfig {
        expert_weights_scale: 1.0,
        expert_weights_norm: false,
        expert_gating_sigmoid: false,
        ffn_activation: FfnActivation::SwiGlu,
        ..Default::default()
    };
    let cfg = ModelConfig {
        arch: ModelArch::Mixtral,
        n_layers: 1,
        hidden_size: h,
        intermediate_size: inter,
        expert_intermediate_size: inter,
        n_heads: 1,
        n_kv_heads: 1,
        head_dim: h,
        vocab_size: 16,
        max_context_len: 16,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_neox: false,
        tie_word_embeddings: true,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: n_exp,
        n_experts_used: k_used,
        frontier,
    };

    let router = vec![
        0.50, -0.25, 0.10, 0.30, // expert 0
        -0.20, 0.40, 0.35, -0.15, // expert 1
        0.15, 0.05, -0.30, 0.45, // expert 2
    ];
    let mk_expert = |seed: f32| CpuExpert {
        gate: (0..inter * h)
            .map(|i| seed * (0.1 + (i % 3) as f32 * 0.05))
            .collect(),
        up: (0..inter * h)
            .map(|i| seed * (0.2 - (i % 2) as f32 * 0.07))
            .collect(),
        down: (0..h * inter)
            .map(|i| seed * (0.15 + (i % 4) as f32 * 0.03))
            .collect(),
    };
    let ffn = CpuFrontierFfn::Moe {
        router: router.clone(),
        exp_probs_b: None,
        experts: vec![mk_expert(1.0), mk_expert(0.8), mk_expert(1.2)],
        inter,
        shared_gate: None,
        shared_up: None,
        shared_down: None,
        shared_gate_inp: None,
        shared_inter: 0,
    };

    let batch = 2usize;
    let inp: Vec<f32> = vec![0.6, -0.4, 0.9, 0.2, -0.3, 0.7, -0.8, 0.5];
    let got = cpu_forward_ffn(&cfg, &ffn, &inp, None, batch);

    // Independent scalar reference: softmax + top-2 selection + per-expert dense FFN.
    let experts = [mk_expert(1.0), mk_expert(0.8), mk_expert(1.2)];
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let sigmoid = |x: f32| -> f32 { 1.0 / (1.0 + (-x).exp()) };
    let mut want = vec![0.0f32; batch * h];
    for t in 0..batch {
        let x = &inp[t * h..(t + 1) * h];
        let logits: Vec<f32> = (0..n_exp)
            .map(|e| dot(x, &router[e * h..(e + 1) * h]))
            .collect();
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        let weights: Vec<f32> = ex.into_iter().map(|v| v / sum).collect();

        let mut scored: Vec<(usize, f32)> = weights.iter().copied().enumerate().collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(e, _w) in &scored[..k_used] {
            let ex_w = &experts[e];
            let g: Vec<f32> = (0..inter)
                .map(|r| dot(x, &ex_w.gate[r * h..(r + 1) * h]))
                .collect();
            let u: Vec<f32> = (0..inter)
                .map(|r| dot(x, &ex_w.up[r * h..(r + 1) * h]))
                .collect();
            let act: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| gv * sigmoid(gv) * uv)
                .collect();
            for d in 0..h {
                let y: f32 = (0..inter).map(|r| act[r] * ex_w.down[d * inter + r]).sum();
                want[t * h + d] += weights[e] * y;
            }
        }
    }

    let max_err = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-5,
        "grouped MoE CPU dispatch diverged from per-expert resident math: {max_err}"
    );
}

fn qwen3_like_tokenizer(control_think: bool) -> Tokenizer {
    let tokens = [
        "<|endoftext|>".to_owned(),
        "<|im_start|>".to_owned(),
        "<|im_end|>".to_owned(),
        "<think>".to_owned(),
        "</think>".to_owned(),
        "h".to_owned(),
        "i".to_owned(),
        "Okay".to_owned(),
    ];
    let mut kv = BTreeMap::new();
    kv.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    kv.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(tokens.iter().cloned().map(GgufValue::String).collect()),
    );
    if control_think {
        kv.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(vec![
                GgufValue::U32(3),
                GgufValue::U32(3),
                GgufValue::U32(3),
                GgufValue::U32(3),
                GgufValue::U32(3),
                GgufValue::U32(1),
                GgufValue::U32(1),
                GgufValue::U32(1),
            ]),
        );
    }
    kv.insert(
        "tokenizer.chat_template".into(),
        GgufValue::String(
            "{%- if enable_thinking %}Qwen3 thinking{% else %}Qwen3 chat{% endif %}".into(),
        ),
    );
    Tokenizer::from_gguf(&GgufMetadata {
        version: 3,
        alignment: 32,
        kv,
    })
    .unwrap()
}

#[test]
fn qwen3_think_marker_template_streaming_and_parser_boundaries() {
    for control_think in [false, true] {
        let tok = qwen3_like_tokenizer(control_think);
        // Fallback EOS/EOT selection for ChatML templates without explicit metadata.
        assert_eq!(tok.eos_token_id, 2, "im_end must resolve as EOS fallback");
        assert_eq!(
            tok.eot_token_id,
            Some(2),
            "im_end must resolve as EOT fallback"
        );

        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let prompt = tok.apply_chat_template(&msgs, true);
        assert_eq!(
            prompt,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let reason_prompt = tok.apply_chat_template_with_reasoning(&msgs, true, true);
        assert!(reason_prompt.starts_with("<|im_start|>user\nhi<|im_end|>\n"));
        assert!(reason_prompt.ends_with("<|im_start|>assistant\n<think>"));

        // Token IDs: 3 = <think>, 4 = </think>, 5/6 = h/i, 7 = Okay.
        let ids = [3u32, 5, 6, 4, 7];
        let keep = tok.decode(&ids, false);
        let strip = tok.decode(&ids, true);
        assert_eq!(keep, "<think>hi</think>Okay");
        // `<think>`/`</think>` are special only when GGUF token_type=CONTROL in this
        // fixture; regular decode(skip_special) drops them only in that case, while
        // StreamingDecoder preserves reasoning delimiters even when special.
        let expected_strip = if control_think {
            "hiOkay"
        } else {
            "<think>hi</think>Okay"
        };
        assert_eq!(strip, expected_strip);

        let mut stream = StreamingDecoder::new(&tok, false);
        assert_eq!(stream.push_batch(&ids), keep);
        assert_eq!(stream.flush(), "");
        let mut stream_skip = StreamingDecoder::new(&tok, true);
        assert_eq!(stream_skip.push_batch(&ids), keep);
        assert_eq!(stream_skip.flush(), "");
    }

    // Behavioral <think> parser boundaries.
    assert_eq!(extract_final_answer("  plain answer  "), "plain answer");
    assert_eq!(extract_final_answer("<think>a b</think>\n42"), "42");
    assert_eq!(extract_final_answer("<think>unterminated"), "");
    assert_eq!(extract_final_answer("<THINK>upper</THINK> done"), "done");
    assert_eq!(
        extract_final_answer("<think>x</think>mid</think> end"),
        "end"
    );
    assert_eq!(extract_final_answer(""), "");

    let m = analyze_reasoning_length("<think>a b c</think> 42", None);
    assert_eq!(
        (m.think_tokens, m.answer_tokens, m.unterminated_think),
        (3, 1, false)
    );

    let m = analyze_reasoning_length("<think>a b c</think> 42", Some(&[1u32; 10]));
    assert_eq!(
        (m.think_tokens, m.answer_tokens, m.unterminated_think),
        (7, 3, false)
    );

    let m = analyze_reasoning_length("<think>abc", None);
    assert_eq!(
        (m.think_tokens, m.answer_tokens, m.unterminated_think),
        (1, 0, true)
    );

    let m = analyze_reasoning_length("hello world", Some(&[1, 2, 3, 4, 5]));
    assert_eq!(
        (m.think_tokens, m.answer_tokens, m.unterminated_think),
        (0, 5, false)
    );

    let m = analyze_reasoning_length("", None);
    assert_eq!(
        (m.think_tokens, m.answer_tokens, m.unterminated_think),
        (0, 0, false)
    );
}
