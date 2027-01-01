use crate::dist::wire::f32_to_bf16_bits_fast;

use super::*;
use half::bf16;

#[test]
fn sum_bf16_slices_handles_more_than_two_peers_without_scratch() {
    let rows = [[1.0f32, 2.0, 3.0], [-1.0, 0.5, 4.0], [0.25, 1.5, -2.0]];
    let mut encoded = Vec::new();
    for row in rows {
        let mut bytes = vec![0u8; row.len() * 2];
        for (dst, &v) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(row.iter()) {
            *dst = bf16::from_f32(v).to_le_bytes();
        }
        encoded.push(bytes);
    }
    let slices: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let mut out = vec![0u8; 6];
    sum_bf16_slices_to_bf16(&slices, &mut out);
    let mut got = vec![0.0f32; 3];
    unpack_wire_floats(&out, WireDType::Bf16, &mut got);
    assert_eq!(got, vec![0.25, 4.0, 5.0]);
}

#[test]
fn worker_command_roundtrip() {
    let cmds = vec![
        WorkerCommand::Forward {
            tokens: vec![1, 42, 999],
            start_pos: 128,
            need_logits: true,
            need_argmax: false,
        },
        WorkerCommand::ProfileDecode {
            token: 7,
            start_pos: 5,
        },
        WorkerCommand::ProfilePrefill {
            tokens: vec![10, 20, 30, 40],
            start_pos: 0,
        },
        WorkerCommand::ResetKv,
        WorkerCommand::Shutdown,
        WorkerCommand::ForwardVerify {
            tokens: vec![11, 22, 33, 44],
            start_pos: 512,
            k_return: 4,
            need_logits: false,
        },
        WorkerCommand::ForwardDraft {
            tokens: vec![55],
            start_pos: 600,
            need_logits: false,
            need_argmax: true,
        },
        WorkerCommand::RollbackKv { target_len: 598 },
        WorkerCommand::MatchPrefix {
            hashes: vec![0xdead_beef_cafe_babe, 0x0123_4567_89ab_cdef],
        },
        WorkerCommand::CommitPrefix {
            tokens: vec![1, 2, 3],
        },
        WorkerCommand::CopyMtpHidden { tok_idx: 2 },
        WorkerCommand::ForwardMtp {
            prev_token: 42,
            mtp_pos: 17,
        },
        WorkerCommand::ForwardScoped {
            tokens: vec![10, 20],
            layer_indices: Some(vec![0, 1, 5]),
            run_embed: true,
            run_lm_head: false,
        },
        WorkerCommand::ForwardScoped {
            tokens: vec![10],
            layer_indices: None,
            run_embed: false,
            run_lm_head: true,
        },
        WorkerCommand::BatchInit { n_slots: 8 },
        WorkerCommand::BatchPrefillSlot {
            slot: 3,
            tokens: vec![1, 2, 3, 4],
            start_pos: 16,
            is_last: true,
            need_argmax: true,
        },
        WorkerCommand::BatchDecodeStep {
            active_slots: vec![0, 2, 5],
            tokens: vec![100, 200, 300],
        },
        WorkerCommand::BatchDecodePpMicro {
            micro0_slots: vec![0, 1],
            micro0_tokens: vec![11, 22],
            micro1_slots: vec![2, 3],
            micro1_tokens: vec![33, 44],
        },
        WorkerCommand::BatchFree,
        WorkerCommand::BatchPrefillPpPipeline {
            prompts: vec![vec![1, 2, 3], vec![4, 5]],
            need_argmax: true,
        },
        WorkerCommand::BatchDecodePpStream {
            micro0_slots: vec![0, 1],
            micro0_tokens: vec![11, 22],
            micro1_slots: vec![2, 3],
            micro1_tokens: vec![33, 44],
            max_steps: 16,
        },
    ];
    for c in cmds {
        let enc = c.encode();
        let dec = WorkerCommand::decode(&enc).unwrap();
        assert_eq!(dec, c);
    }
}

#[test]
fn usb4_slot_layout_non_overlapping_4_and_8_ranks() {
    let recv_len = 64 * 1024 * 1024;
    for ws in [2usize, 4, 8] {
        let (half_cap, slot_cap) = peer_slot_layout(recv_len, recv_len, ws);
        assert_eq!(half_cap, recv_len / 2);
        assert_eq!(slot_cap % 2, 0);
        if ws >= 3 {
            let mut intervals = Vec::new();
            for r in 0..ws {
                for slot in 0..2 {
                    let start = peer_slot_offset(r, slot, slot_cap);
                    let end = start + slot_cap;
                    assert!(end <= recv_len);
                    intervals.push((start, end));
                }
            }
            intervals.sort_unstable();
            for w in intervals.windows(2) {
                assert!(w[0].1 <= w[1].0, "overlapping slots: {w:?}");
            }
        }
    }
}

#[test]
fn inproc_4node_allreduce_and_bf16_peer_sum() {
    let comms = inproc::create_inproc_world(4, WireDType::Bf16);
    let handles: Vec<_> = comms
        .into_iter()
        .enumerate()
        .map(|(r, c)| {
            std::thread::spawn(move || {
                let mut v = vec![(r + 1) as f32; 8];
                c.all_reduce_sum_f32(&mut v).unwrap();
                assert_eq!(v, vec![10.0f32; 8]);

                let send_vals = [(r + 1) as f32; 6];
                let mut send_bf16 = vec![0u8; 12];
                pack_wire_floats(&send_vals, WireDType::Bf16, &mut send_bf16);
                let mut got_peer = Vec::new();
                c.exchange_all_peers_bf16_sum_in_place(&send_bf16, &mut |b| {
                    got_peer.extend_from_slice(b);
                })
                .unwrap();
                let mut peer_floats = vec![0.0f32; 6];
                unpack_wire_floats(&got_peer, WireDType::Bf16, &mut peer_floats);
                let expected = (10 - (r + 1)) as f32;
                assert_eq!(peer_floats, vec![expected; 6]);
                c.barrier().unwrap();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn tcp_4node_allreduce_and_bf16_peer_sum() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let addr = format!("127.0.0.1:{port}");
    let handles: Vec<_> = (0..4usize)
        .map(|r| {
            let addr = addr.clone();
            std::thread::spawn(move || {
                let c = tcp::TcpComm::connect(r, 4, &addr, WireDType::Bf16).unwrap();
                let mut v = vec![(r + 1) as f32; 8];
                c.all_reduce_sum_f32(&mut v).unwrap();
                assert_eq!(v, vec![10.0f32; 8]);

                let send_vals = [(r + 1) as f32; 4];
                let mut send_bf16 = vec![0u8; 8];
                pack_wire_floats(&send_vals, WireDType::Bf16, &mut send_bf16);
                let mut got_peer = Vec::new();
                c.exchange_all_peers_bf16_sum_in_place(&send_bf16, &mut |b| {
                    got_peer.extend_from_slice(b);
                })
                .unwrap();
                let mut peer_floats = vec![0.0f32; 4];
                unpack_wire_floats(&got_peer, WireDType::Bf16, &mut peer_floats);
                let expected = (10 - (r + 1)) as f32;
                assert_eq!(peer_floats, vec![expected; 4]);
                c.barrier().unwrap();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn bootstrap_peer_capability_roundtrip_rejects_truncated_frame() {
    let cap = NodeCapability {
        node_name: "gorgon-node".into(),
        device_name: "AMD Radeon 8060S (Gorgon Halo)".into(),
        backend: "rocm-hip".into(),
        family: "AmdRdnaUma".into(),
        allocatable_bytes: 180 * (1u64 << 30),
        bandwidth_gbs: 307.2,
        compute_tflops: 64.0,
        has_usb4_rdma: true,
        ..NodeCapability::default()
    };
    let peer = bootstrap::BootstrapPeer {
        rank: 2,
        endpoint_handle: [7u8; 20],
        mr_rkey: 0x1234,
        mr_len: 4096,
        tcp_addr: "192.0.2.20:42101".into(),
        capability: Some(cap.clone()),
    };
    let enc = peer.encode();
    let (dec, used) = bootstrap::BootstrapPeer::decode(&enc).unwrap();
    assert_eq!(used, enc.len());
    assert_eq!(dec.rank, 2);
    assert_eq!(dec.tcp_addr, "192.0.2.20:42101");
    assert_eq!(dec.capability.as_ref(), Some(&cap));

    // Legacy frame without trailing cap_len u32 is rejected
    let mut legacy = Vec::new();
    legacy.extend_from_slice(&1u32.to_le_bytes());
    legacy.extend_from_slice(&[3u8; 20]);
    legacy.extend_from_slice(&99u64.to_le_bytes());
    legacy.extend_from_slice(&512u64.to_le_bytes());
    let addr = b"10.0.0.2:42100";
    legacy.extend_from_slice(&(addr.len() as u32).to_le_bytes());
    legacy.extend_from_slice(addr);
    assert!(bootstrap::BootstrapPeer::decode(&legacy).is_err());
}

#[test]
fn hetero_planner_mixed_gorgon_strix_adreno_mac() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let nodes = vec![
        NodeCapability {
            node_name: "gorgon-192g".into(),
            device_name: "AMD Gorgon Halo".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 180 * GIB,
            bandwidth_gbs: 307.2,
            compute_tflops: 64.0,
            has_usb4_rdma: true,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "strix-128g".into(),
            device_name: "AMD Strix Halo".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 118 * GIB,
            bandwidth_gbs: 256.0,
            compute_tflops: 59.0,
            has_usb4_rdma: true,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "win-x2-48g".into(),
            device_name: "Adreno X2-90".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 43 * GIB,
            bandwidth_gbs: 228.0,
            compute_tflops: 12.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "mac-m4-24g".into(),
            device_name: "Apple M4".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 20 * GIB,
            bandwidth_gbs: 120.0,
            compute_tflops: 9.2,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
    ];
    // ~240 GiB 64-layer model (~3.5 GiB/layer)
    let model = ModelMemoryEstimate {
        n_layers: 64,
        embed_bytes: 2 * GIB,
        lm_head_bytes: 2 * GIB,
        per_layer_weight_bytes: 3 * GIB,
        kv_bytes_per_layer: GIB / 2,
        locked_tail_layers: 0,
    };
    let plan = compute_heterogeneous_layer_split(&model, &nodes, HeteroPolicy::Balanced).unwrap();
    assert_eq!(plan.counts.len(), 4);
    assert_eq!(plan.counts.iter().sum::<usize>(), 64);
    assert!(plan.counts.iter().all(|&c| c >= 1));
    for r in 0..4 {
        assert!(
            plan.est_stage_bytes[r] <= nodes[r].allocatable_bytes,
            "rank {r} exceeded capacity: {} > {}",
            plan.est_stage_bytes[r],
            nodes[r].allocatable_bytes
        );
    }
    // Smallest/slowest mac-m4-24g gets significantly fewer layers than gorgon-192g.
    assert!(plan.counts[0] > plan.counts[3]);
}

#[test]
fn hetero_planner_m5_ultra_and_gb10_plus_oom_and_locked_tail() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let nodes = vec![
        NodeCapability {
            node_name: "m5-ultra".into(),
            device_name: "Apple M5 Ultra".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 496 * GIB,
            bandwidth_gbs: 1200.0,
            compute_tflops: 260.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "gb10".into(),
            device_name: "NVIDIA GB10".into(),
            backend: "cuda".into(),
            family: "NvidiaGpu".into(),
            allocatable_bytes: 118 * GIB,
            bandwidth_gbs: 273.0,
            compute_tflops: 250.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
    ];
    // Gemma4-like model with 10 locked shared-KV tail layers
    let model = ModelMemoryEstimate {
        n_layers: 60,
        embed_bytes: 2 * GIB,
        lm_head_bytes: 2 * GIB,
        per_layer_weight_bytes: 4 * GIB,
        kv_bytes_per_layer: GIB / 4,
        locked_tail_layers: 10,
    };
    let plan = compute_heterogeneous_layer_split(&model, &nodes, HeteroPolicy::Bandwidth).unwrap();
    assert_eq!(plan.counts.iter().sum::<usize>(), 60);
    // Locked tail layers + donor KV layer stay co-located on final rank.
    assert!(plan.counts[1] >= 11);
    assert!(plan.counts[0] > plan.counts[1]);

    // OOM check when model doesn't fit anywhere
    let huge = ModelMemoryEstimate {
        n_layers: 200,
        embed_bytes: 4 * GIB,
        lm_head_bytes: 4 * GIB,
        per_layer_weight_bytes: 8 * GIB,
        kv_bytes_per_layer: GIB,
        locked_tail_layers: 0,
    };
    assert!(compute_heterogeneous_layer_split(&huge, &nodes, HeteroPolicy::Memory).is_err());
}

#[test]
fn recommend_parallel_mode_homogeneous_vs_heterogeneous() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let strix_a = NodeCapability {
        node_name: "halo-node-1".into(),
        device_name: "Strix Halo".into(),
        backend: "rocm-hip".into(),
        family: "AmdRdnaUma".into(),
        allocatable_bytes: 118 * GIB,
        bandwidth_gbs: 256.0,
        compute_tflops: 59.0,
        has_usb4_rdma: true,
        ..NodeCapability::default()
    };
    let strix_b = strix_a.clone();
    assert_eq!(
        recommend_parallel_mode(&[strix_a.clone(), strix_b], 100 * GIB),
        ParallelMode::TensorParallel
    );

    let mac = NodeCapability {
        node_name: "mac-node-1".into(),
        device_name: "Apple M4".into(),
        backend: "metal-native".into(),
        family: "AppleSilicon".into(),
        allocatable_bytes: 20 * GIB,
        bandwidth_gbs: 100.8,
        compute_tflops: 9.2,
        has_usb4_rdma: false,
        has_usb4_ip: true,
        usb4_link_gbps: 40.0,
        ..NodeCapability::default()
    };
    assert_eq!(
        recommend_parallel_mode(&[strix_a, mac.clone()], 100 * GIB),
        ParallelMode::PipelineParallel
    );

    let win = NodeCapability {
        node_name: "win-node-1".into(),
        device_name: "Adreno X2-90".into(),
        backend: "wgpu".into(),
        family: "QualcommAdreno".into(),
        allocatable_bytes: 43 * GIB,
        bandwidth_gbs: 118.6,
        compute_tflops: 12.0,
        has_usb4_rdma: false,
        has_usb4_ip: true,
        usb4_link_gbps: 20.0,
        ..NodeCapability::default()
    };
    // USB4-IP nodes without kernel-bypass usb4-rdma select PipelineParallel by default for decode speed.
    assert_eq!(
        recommend_parallel_mode(&[mac.clone(), win.clone()], 4 * GIB),
        ParallelMode::PipelineParallel
    );
    assert_eq!(
        recommend_parallel_mode(&[mac.clone(), win.clone()], 20 * GIB),
        ParallelMode::PipelineParallel
    );
    // Exceeding smallest node's per-rank + 15% headroom keeps PP.
    assert_eq!(
        recommend_parallel_mode(&[mac.clone(), win.clone()], 50 * GIB),
        ParallelMode::PipelineParallel
    );
    // Slow TCP LAN without USB4-IP keeps PP.
    let mut mac_lan = mac;
    mac_lan.has_usb4_ip = false;
    assert_eq!(
        recommend_parallel_mode(&[mac_lan, win], 4 * GIB),
        ParallelMode::PipelineParallel
    );
}

#[test]
fn tcp_3node_hetero_capability_exchange_and_bf16_activations() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let addr = format!("127.0.0.1:{port}");
    let caps = vec![
        NodeCapability {
            node_name: "node0".into(),
            device_name: "Gorgon".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 180 * GIB,
            bandwidth_gbs: 307.2,
            compute_tflops: 64.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "node1".into(),
            device_name: "M4".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 20 * GIB,
            bandwidth_gbs: 120.0,
            compute_tflops: 9.2,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "node2".into(),
            device_name: "X2-90".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 40 * GIB,
            bandwidth_gbs: 228.0,
            compute_tflops: 12.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
    ];

    let handles: Vec<_> = (0..3usize)
        .map(|r| {
            let addr = addr.clone();
            let my_cap = caps[r].clone();
            let exp_caps = caps.clone();
            std::thread::spawn(move || {
                let c =
                    hybrid::HybridComm::connect(r, 3, None, &addr, WireDType::Bf16, Some(my_cap))
                        .unwrap();
                assert_eq!(c.peer_capabilities(), exp_caps.as_slice());
                if r == 0 {
                    send_activations_f32(&c, 1, 0x77, &[1.5, -2.5, 3.0, 0.25]).unwrap();
                } else if r == 1 {
                    let mut rx = recv_activations_f32(&c, 0, 0x77, 4).unwrap();
                    for v in &mut rx {
                        *v += 1.0;
                    }
                    send_activations_f32(&c, 2, 0x77, &rx).unwrap();
                } else {
                    let rx = recv_activations_f32(&c, 1, 0x77, 4).unwrap();
                    for (g, e) in rx.iter().zip([2.5f32, -1.5, 4.0, 1.25]) {
                        assert!((g - e).abs() < 2e-2, "got {g} exp {e}");
                    }
                }
                c.barrier().unwrap();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn fast_bf16_conversion_matches_half_crate() {
    let mut samples = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        std::f32::consts::PI,
        1e-6,
        -1e-6,
        1e-40,
        -1e-40,
        65504.0,
        -65504.0,
        65536.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ];
    // Include exact half-way ties to check RNE tie-breaking (even vs odd LSB).
    samples.push(f32::from_bits(0x3F80_8000)); // 1.0 + 0.5 ULP (even LSB -> round down)
    samples.push(f32::from_bits(0x3F81_8000)); // odd LSB -> round up
    samples.push(f32::from_bits(0x3F81_7FFF));
    samples.push(f32::from_bits(0x3F81_8001));
    for i in 0..512 {
        let v = ((i as f32) - 256.0) * 0.0371;
        samples.push(v);
    }
    for &v in &samples {
        let fast = f32_to_bf16_bits_fast(v);
        let ref_bits = bf16::from_f32(v).to_bits();
        if v.is_nan() {
            assert!(bf16::from_bits(fast).is_nan());
        } else {
            assert_eq!(fast, ref_bits, "mismatch for v={v} ({:#010x})", v.to_bits());
        }
    }
}

#[test]
fn transport_kind_parse_and_p2p_bench_smoke() {
    assert_eq!(TransportKind::parse("auto").unwrap(), TransportKind::Auto);
    assert_eq!(TransportKind::parse("usb4").unwrap(), TransportKind::Usb4);
    assert_eq!(
        TransportKind::parse("usb4-ip").unwrap(),
        TransportKind::Usb4Ip
    );
    assert_eq!(
        TransportKind::parse("thunderbolt").unwrap(),
        TransportKind::Usb4Ip
    );
    assert_eq!(
        TransportKind::parse("usb4-rdma").unwrap(),
        TransportKind::Usb4Rdma
    );
    assert_eq!(TransportKind::parse("tcp").unwrap(), TransportKind::Tcp);

    let world = inproc::create_inproc_world(2, WireDType::Bf16);
    let c1 = std::sync::Arc::clone(&world[1]);
    let h1 = std::thread::spawn(move || {
        let rows = bench_p2p_activations(&*c1, &[64, 4096], 2).unwrap();
        assert!(rows.is_empty());
    });
    let rows0 = bench_p2p_activations(&*world[0], &[64, 4096], 2).unwrap();
    h1.join().unwrap();
    assert_eq!(rows0.len(), 2);
    assert_eq!(rows0[0].bytes, 64);
    assert_eq!(rows0[1].bytes, 4096);
}

#[test]
fn heterogeneous_3_node_future_cluster_and_calibrated_link_selection() {
    use dubu_core::core::profile::{DeviceProfile, HardwareCalibration, RdmaLinkCalibration};

    const GIB: u64 = 1024 * 1024 * 1024;

    // 3 heterogeneous future nodes built directly from calibrated DeviceProfiles:
    // Rank 0: AMD gfx1300 (128 GiB), Rank 1: Apple M6 Max (256 GiB UMA), Rank 2: NVIDIA sm_130 (96 GiB)
    let mut amd_future = DeviceProfile::detect("AMD gfx1300", "rocm-hip", 32, 65536, true, false);
    let mut cal_amd = HardwareCalibration::new_v2("hip_gfx1300", "AMD gfx1300", 980.0, 910.0);
    cal_amd.measured_tflops_fp16 = Some(180.0);
    cal_amd.rdma_link = Some(RdmaLinkCalibration {
        transport: Some("usb4-rdma".into()),
        measured_bw_gbs: Some(4.0),
        measured_rtt_us: Some(12.0),
        measured_allreduce_bw_gbs: Some(3.6),
    });
    amd_future.apply_calibration(&cal_amd);

    let apple_future = DeviceProfile::detect("Apple M6 Max", "metal-native", 32, 32768, true, true);
    let nvidia_future =
        DeviceProfile::detect("NVIDIA Rubin sm_130", "cuda", 32, 98304, true, false);

    let nodes = vec![
        NodeCapability::from_profile("linux-gfx1300", &amd_future, 110 * GIB, true, true, 80.0),
        NodeCapability::from_profile("mac-m6-max", &apple_future, 230 * GIB, false, true, 80.0),
        NodeCapability::from_profile("gpu-sm130", &nvidia_future, 88 * GIB, false, true, 80.0),
    ];

    // Heterogeneous 3-node cluster with high BW skew (> 1.35x) selects PipelineParallel.
    let model_bytes = 240 * GIB;
    assert_eq!(
        recommend_parallel_mode(&nodes, model_bytes),
        ParallelMode::PipelineParallel
    );

    let model = ModelMemoryEstimate {
        n_layers: 80,
        embed_bytes: 2 * GIB,
        lm_head_bytes: 2 * GIB,
        per_layer_weight_bytes: 3 * GIB,
        kv_bytes_per_layer: 128 * 1024 * 1024,
        locked_tail_layers: 4,
    };
    let fast_link =
        ClusterLinkMetrics::from_calibration(amd_future.calibrated_rdma_link.as_ref().unwrap())
            .expect("valid rdma link metrics");
    let slow_link = ClusterLinkMetrics {
        bw_gbs: 0.9,
        rtt_us: 180.0,
        is_rdma: false,
    };

    let plan_fast = compute_heterogeneous_layer_split_with_link(
        &model,
        &nodes,
        HeteroPolicy::Balanced,
        Some(&fast_link),
    )
    .unwrap();
    let plan_slow = compute_heterogeneous_layer_split_with_link(
        &model,
        &nodes,
        HeteroPolicy::Balanced,
        Some(&slow_link),
    )
    .unwrap();

    assert_eq!(plan_fast.counts.len(), 3);
    assert_eq!(plan_fast.counts.iter().sum::<usize>(), 80);
    // Tail rank must keep locked_tail_layers + donor layer co-located.
    assert!(plan_fast.counts[2] >= 5);
    // Every rank stays strictly within its allocatable memory ceiling.
    for (r, &stage_bytes) in plan_fast.est_stage_bytes.iter().enumerate() {
        assert!(
            stage_bytes <= nodes[r].allocatable_bytes,
            "rank {r} exceeded allocatable_bytes"
        );
    }
    // Lower-RTT interconnect yields strictly higher estimated cluster tok/s.
    assert!(plan_fast.est_cluster_tok_s > plan_slow.est_cluster_tok_s);

    // Balanced 2-node pair with calibrated low-RTT RDMA link selects TensorParallel;
    // the exact same pair over a high-RTT link falls back to PipelineParallel.
    let pair = vec![nodes[0].clone(), nodes[0].clone()];
    assert_eq!(
        recommend_parallel_mode_with_link(&pair, 100 * GIB, Some(&fast_link)),
        ParallelMode::TensorParallel
    );
    assert_eq!(
        recommend_parallel_mode_with_link(&pair, 100 * GIB, Some(&slow_link)),
        ParallelMode::PipelineParallel
    );
}

#[test]
fn pack_and_round_in_place_matches_out_of_place_and_nan_bits() {
    let src = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.5,
        std::f32::consts::PI,
        1e-6,
        65504.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x3F80_8000),
        f32::from_bits(0x3F81_8000),
    ];
    for wire in [WireDType::F32, WireDType::Bf16] {
        let nbytes = src.len() * wire_elem_bytes(wire);
        let mut dst_ref = vec![0u8; nbytes];
        let mut rounded_ref = vec![0.0f32; src.len()];
        pack_and_round_wire_floats(&src, wire, &mut dst_ref, &mut rounded_ref);

        let mut data = src.clone();
        let mut dst = vec![0u8; nbytes];
        pack_and_round_wire_floats_in_place(&mut data, wire, &mut dst);
        assert_eq!(dst, dst_ref);
        for (got, want) in data.iter().zip(rounded_ref.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
}
