use super::*;

#[test]
fn indirect_abi_layout_and_le_round_trip() {
    assert_eq!(
        std::mem::size_of::<IndirectDispatchCmd>(),
        INDIRECT_CMD_SIZE
    );
    assert_eq!(
        std::mem::size_of::<IndirectTaskHeader>(),
        INDIRECT_TASK_HEADER_SIZE
    );
    assert_eq!(
        std::mem::offset_of!(IndirectDispatchCmd, group_count_x),
        INDIRECT_CMD_OFFSET_X
    );
    assert_eq!(
        std::mem::offset_of!(IndirectDispatchCmd, group_count_y),
        INDIRECT_CMD_OFFSET_Y
    );
    assert_eq!(
        std::mem::offset_of!(IndirectDispatchCmd, group_count_z),
        INDIRECT_CMD_OFFSET_Z
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, task_id),
        INDIRECT_HEADER_OFFSET_TASK_ID
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, queue_id),
        INDIRECT_HEADER_OFFSET_QUEUE_ID
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, node_kind),
        INDIRECT_HEADER_OFFSET_NODE_KIND
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, expert_id),
        INDIRECT_HEADER_OFFSET_EXPERT_ID
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, dep_count),
        INDIRECT_HEADER_OFFSET_DEP_COUNT
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, dep_offset),
        INDIRECT_HEADER_OFFSET_DEP_OFFSET
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, cu_slot),
        INDIRECT_HEADER_OFFSET_CU_SLOT
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, flags),
        INDIRECT_HEADER_OFFSET_FLAGS
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, byte_offset),
        INDIRECT_HEADER_OFFSET_BYTE_OFFSET
    );
    assert_eq!(
        std::mem::offset_of!(IndirectTaskHeader, byte_len),
        INDIRECT_HEADER_OFFSET_BYTE_LEN
    );
    let cmd = IndirectDispatchCmd::new(0x1122_3344, 0x5566_7788, 0x99aa_bbcc);
    let bytes = cmd.to_le_bytes();
    assert_eq!(&bytes[0..4], &0x1122_3344u32.to_le_bytes());
    assert_eq!(&bytes[4..8], &0x5566_7788u32.to_le_bytes());
    assert_eq!(&bytes[8..12], &0x99aa_bbccu32.to_le_bytes());
    assert_eq!(IndirectDispatchCmd::decode_le_bytes(&bytes).unwrap(), cmd);
    assert_eq!(
        IndirectDispatchCmd::decode_le_bytes(&bytes[..11]).unwrap_err(),
        DispatchBuildError::InvalidEncodedLength {
            expected: INDIRECT_CMD_SIZE,
            actual: 11,
        }
    );

    let header = IndirectTaskHeader {
        task_id: 7,
        queue_id: 1,
        node_kind: TaskNodeKind::DownExpert.tag(),
        expert_id: 3,
        dep_count: 2,
        dep_offset: 9,
        cu_slot: 5,
        flags: FLAG_DECODE_ONLY | FLAG_PERSISTENT_GRAPH,
        byte_offset: 0x0102_0304_0506_0708,
        byte_len: 0x1112_1314_1516_1718,
    };
    let bytes = header.to_le_bytes();
    assert_eq!(&bytes[32..40], &header.byte_offset.to_le_bytes());
    assert_eq!(&bytes[40..48], &header.byte_len.to_le_bytes());
    assert_eq!(IndirectTaskHeader::decode_le_bytes(&bytes).unwrap(), header);
    let mut bad_tag = bytes;
    bad_tag[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        IndirectTaskHeader::decode_le_bytes(&bad_tag).unwrap_err(),
        DispatchBuildError::InvalidNodeKindTag { tag: 99 }
    );
}

fn valid_checked_graph() -> PersistentTaskGraph {
    let config = CuSplitConfig::gfx1151_default();
    plan_decode_cu_split(&config, 4, &spec_for(vec![0, 1, 2], true)).unwrap()
}

#[test]
fn indirect_builder_validates_dims_offsets_unchecked_and_cycles() {
    let graph = valid_checked_graph();
    let table = build_indirect_dispatch_table(&graph).unwrap();
    assert_eq!(table.commands.len(), graph.nodes.len());
    assert_eq!(table.headers.len(), graph.nodes.len());
    assert_eq!(
        table.buffer.len(),
        table.commands.len() * INDIRECT_CMD_SIZE
            + table.headers.len() * INDIRECT_TASK_HEADER_SIZE
            + table.dependency_ids.len() * 4
    );
    for (i, header) in table.headers.iter().enumerate() {
        assert!(table.commands[i].group_count_x >= 1);
        assert!(table.commands[i].group_count_y >= 1);
        assert!(table.commands[i].group_count_z >= 1);
        assert!(
            header.dep_offset as usize + header.dep_count as usize <= table.dependency_ids.len()
        );
    }

    let mut unchecked = graph.clone();
    unchecked.checked = false;
    assert_eq!(
        build_indirect_dispatch_table(&unchecked).unwrap_err(),
        DispatchBuildError::UncheckedGraph
    );

    let mut zero_dim = graph.clone();
    zero_dim.nodes[1].groups = [0, 1, 1];
    let err = build_indirect_dispatch_table(&zero_dim).unwrap_err();
    assert!(matches!(
        err,
        DispatchBuildError::ZeroGridDimension {
            task_id: TaskId(1),
            axis: 0
        }
    ));

    let mut too_large = graph.clone();
    too_large.max_grid_dim = 1;
    too_large.nodes[1].groups = [2, 1, 1];
    let err = build_indirect_dispatch_table(&too_large).unwrap_err();
    assert!(matches!(
        err,
        DispatchBuildError::GridDimensionTooLarge {
            task_id: TaskId(1),
            axis: 0,
            value: 2,
            max_grid_dim: 1
        }
    ));

    let mut overflow = graph.clone();
    overflow.nodes[0].byte_offset = u64::MAX;
    overflow.nodes[0].byte_len = 1;
    assert_eq!(
        build_indirect_dispatch_table(&overflow).unwrap_err(),
        DispatchBuildError::OffsetOverflow {
            task_id: TaskId(0),
            byte_offset: u64::MAX,
            byte_len: 1,
        }
    );

    let allocation = single_lane_allocation(0, QueuePartition::Worker, 16);
    let nodes = vec![worker_node(0, 0, vec![1]), worker_node(1, 0, vec![0])];
    let mut cyclic = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, nodes);
    assert!(cyclic.verify().is_err());
    cyclic.checked = true;
    let err = build_indirect_dispatch_table(&cyclic).unwrap_err();
    assert!(matches!(
        err,
        DispatchBuildError::GraphInvalid(MagosCycleError::DataCycle { .. })
    ));
}

#[test]
fn simulation_parity_matches_direct_reference_for_multi_expert_batches() {
    let config = CuSplitConfig::gfx1151_default();
    for batch in [1usize, 4, 8] {
        let model = ReferenceMoe::deterministic(4, 3, 8, 2, true, 0x1234_5678 + batch as u64);
        let input = deterministic_input(batch, model.hidden_size, 0xdead_beef + batch as u64);
        let active_experts = model.required_experts(&input, batch);
        assert!(!active_experts.is_empty());
        let spec = DecodePlanSpec {
            hidden_size: model.hidden_size as u32,
            intermediate_size: model.intermediate_size as u32,
            n_experts: model.n_experts as u32,
            top_k: model.top_k as u32,
            active_experts,
            include_shared_expert: model.include_shared_expert,
        };
        let graph = plan_decode_cu_split(&config, batch, &spec).unwrap();
        let schedule = check_magos_acyclic(&graph).unwrap();
        assert_eq!(schedule.order.len(), graph.nodes.len());
        let report = simulate_persistent_decode_graph(&graph, &model, &input).unwrap();
        assert_eq!(report.output.len(), batch * model.hidden_size);
        assert!(
            report.max_abs_err <= 1e-6,
            "batch={batch} err={}",
            report.max_abs_err
        );
        assert_eq!(report.max_abs_err, 0.0);
        assert_eq!(report.output, report.reference_output);
    }
}

#[test]
fn descriptor_buffers_are_byte_deterministic() {
    let graph_a = valid_checked_graph();
    let graph_b = valid_checked_graph();
    assert_eq!(graph_a, graph_b);
    let table_a = build_indirect_dispatch_table(&graph_a).unwrap();
    let table_b = build_indirect_dispatch_table(&graph_b).unwrap();
    assert_eq!(table_a, table_b);
    assert_eq!(table_a.as_bytes(), table_b.as_bytes());

    let config = CuSplitConfig::gfx1151_default();
    let spec = spec_for(vec![0, 1, 2], true);
    let planned_a = plan_decode_cu_split(&config, 4, &spec).unwrap();
    let planned_b = plan_decode_cu_split(&config, 4, &spec).unwrap();
    let table_c = build_indirect_dispatch_table(&planned_a).unwrap();
    let table_d = build_indirect_dispatch_table(&planned_b).unwrap();
    assert_eq!(table_c.as_bytes(), table_d.as_bytes());
    assert_eq!(table_c, table_a);
}

#[test]
fn selector_chooses_persistent_only_for_valid_decode_graph() {
    let cfg = CuSplitConfig::gfx1151_default();
    let spec = spec_for(vec![0, 1, 2], true);
    let path = select_decode_execution_path(&cfg, 4, true, &spec);
    assert_eq!(path, PersistentDecodeExecutionPath::PersistentMegakernel);
    assert!(path.is_persistent());
    assert_eq!(path.as_str(), "PersistentMegakernel");
    assert!(path.fallback_reason().is_none());

    let prefill = select_decode_execution_path(&cfg, 4, false, &spec);
    assert!(!prefill.is_persistent());
    assert!(matches!(
        prefill,
        PersistentDecodeExecutionPath::StandardDecodeFallback { .. }
    ));
    assert!(prefill.fallback_reason().unwrap().contains("decode-only"));

    let oversize = select_decode_execution_path(&cfg, 9, true, &spec);
    assert!(
        oversize
            .fallback_reason()
            .unwrap()
            .contains("prefill_batch_rejected")
    );

    let bad_cu_cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(37);
    let no_cus = select_decode_execution_path(&bad_cu_cfg, 4, true, &spec);
    assert!(
        no_cus
            .fallback_reason()
            .unwrap()
            .contains("cu_split_rejected")
    );
}

#[test]
fn selector_telemetry_tracks_counters_and_line() {
    let selector = PersistentDecodeSelector::new();
    let cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(4);
    let spec = spec_for(vec![0, 1, 2], true);
    assert!(selector.select(&cfg, 4, true, &spec).is_persistent());
    let snap = selector.snapshot();
    assert_eq!(snap.selected_persistent, 1);
    assert_eq!(snap.selected_fallback, 0);
    assert_eq!(snap.worker_cus, 34);
    assert_eq!(snap.scheduler_cus, 2);
    assert_eq!(snap.reserved_media_cus, 4);
    assert!(snap.total_tasks > 0);
    assert!(snap.max_wave_depth > 0);

    let _ = selector.select(&cfg, 4, false, &spec);
    let _ = selector.select(&cfg, 9, true, &spec);
    let bad_cu_cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(37);
    let _ = selector.select(&bad_cu_cfg, 4, true, &spec);
    selector.telemetry().record_rejected_cycle();
    let snap = selector.snapshot();
    assert_eq!(snap.selected_persistent, 1);
    assert_eq!(snap.selected_fallback, 3);
    assert_eq!(snap.rejected_prefill, 2);
    assert_eq!(snap.rejected_cus, 1);
    assert_eq!(snap.rejected_cycle, 1);

    let line = selector.telemetry_line();
    assert!(line.starts_with("[dubu-persistent-decode] "));
    for field in [
        "selected_persistent=1",
        "selected_fallback=3",
        "rejected_prefill=2",
        "rejected_cycle=1",
        "rejected_cus=1",
        "worker_cus=34",
        "scheduler_cus=2",
        "reserved_media_cus=4",
        "total_tasks=",
        "max_wave_depth=",
    ] {
        assert!(line.contains(field), "missing {field} in {line}");
    }
    assert!(persistent_decode_profile_enabled_from_lookup(|key| {
        (key == "DUBU_PERSISTENT_DECODE_PROFILE").then(|| "1".to_owned())
    }));
    assert!(!persistent_decode_profile_enabled_from_lookup(|_| None));
    selector.telemetry().reset();
    assert_eq!(
        selector.snapshot(),
        PersistentDecodeProfileSnapshot::default()
    );
}

#[test]
fn profile_probe_is_deterministic_and_json_friendly() {
    let first = run_persistent_decode_profile_probe(4, 8, 2, 4);
    let second = run_persistent_decode_profile_probe(4, 8, 2, 4);
    assert_eq!(first, second);
    assert_eq!(first.selected_path, "PersistentMegakernel");
    assert_eq!(first.selected_persistent, 1);
    assert_eq!(first.selected_fallback, 0);
    assert_eq!(first.worker_cus, 34);
    assert_eq!(first.scheduler_cus, 2);
    assert_eq!(first.reserved_media_cus, 4);
    assert!(first.total_tasks > 0);
    assert!(first.max_wave_depth > 0);
    assert_eq!(first.hidden_size, PERSISTENT_DECODE_PROBE_HIDDEN_SIZE);
    assert_eq!(
        first.intermediate_size,
        PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE
    );
    let json = serde_json::to_string(&first).unwrap();
    assert!(json.contains("\"selected_path\":\"PersistentMegakernel\""));

    let prefill = run_persistent_decode_profile_probe(16, 8, 2, 4);
    assert_eq!(prefill.selected_path, "StandardDecodeFallback");
    assert_eq!(prefill.rejected_prefill, 1);
    assert!(prefill.fallback_reason.is_some());
}
