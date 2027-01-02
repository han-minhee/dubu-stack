use super::sim::pseudo_weight;
use super::*;

fn worker_lanes(queues: &[u16]) -> CuSplitAllocation {
    let lanes = queues
        .iter()
        .map(|&q| QueueLane {
            id: QueueId(q),
            partition: QueuePartition::Worker,
            cu_budget: 8,
            capacity: 16,
        })
        .collect();
    CuSplitAllocation {
        total_cus: 24,
        scheduler_cus: 0,
        worker_cus: 24,
        reserved_media_audio_cus: 0,
        lanes,
    }
}

fn worker_node(id: u32, queue: u16, deps: Vec<u32>) -> PersistentTaskNode {
    PersistentTaskNode {
        id: TaskId(id),
        kind: TaskNodeKind::GateUpExpert,
        queue: QueueId(queue),
        deps: deps.into_iter().map(TaskId).collect(),
        expert_id: id,
        groups: [1, 1, 1],
        cu_slot: id % 8,
        flags: TaskNodeKind::GateUpExpert.default_flags(),
        byte_offset: u64::from(id) * 256,
        byte_len: 256,
    }
}

fn spec_for(active_experts: Vec<u32>, include_shared: bool) -> DecodePlanSpec {
    DecodePlanSpec {
        hidden_size: 4,
        intermediate_size: 3,
        n_experts: 8,
        top_k: 2,
        active_experts,
        include_shared_expert: include_shared,
    }
}

fn deterministic_input(batch: usize, hidden: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(batch * hidden);
    for _ in 0..batch * hidden {
        out.push(pseudo_weight(&mut state));
    }
    out
}

#[test]
fn gfx1151_default_split_is_two_scheduler_thirty_eight_worker() {
    let config = CuSplitConfig::gfx1151_default();
    let allocation = CuSplitAllocation::compute(&config).unwrap();
    assert_eq!(allocation.total_cus, 40);
    assert_eq!(allocation.scheduler_cus, 2);
    assert_eq!(allocation.worker_cus, 38);
    assert_eq!(allocation.reserved_media_audio_cus, 0);
    assert_eq!(allocation.lanes.len(), 3);
    assert_eq!(allocation.lanes[0].id, SCHEDULER_QUEUE);
    assert_eq!(allocation.lanes[0].partition, QueuePartition::Scheduler);
    assert_eq!(allocation.lanes[0].cu_budget, 2);
    assert_eq!(allocation.lanes[1].id, WORKER_QUEUE);
    assert_eq!(allocation.lanes[1].partition, QueuePartition::Worker);
    assert_eq!(allocation.lanes[1].cu_budget, 38);
    assert_eq!(allocation.lanes[2].id, MEDIA_AUDIO_QUEUE);
    assert_eq!(allocation.lanes[2].partition, QueuePartition::MediaAudio);
    assert_eq!(allocation.lanes[2].cu_budget, 0);

    let graph = plan_decode_cu_split(&config, 4, &spec_for(vec![0, 1, 3], true)).unwrap();
    assert!(graph.checked);
    assert_eq!(graph.allocation, allocation);
    check_magos_acyclic(&graph).unwrap();
}

#[test]
fn colocated_audio_reserves_worker_cus_first() {
    let config = CuSplitConfig::gfx1151_default().with_reserved_media_audio(8);
    let allocation = CuSplitAllocation::compute(&config).unwrap();
    assert_eq!(allocation.total_cus, 40);
    assert_eq!(allocation.scheduler_cus, 2);
    assert_eq!(allocation.worker_cus, 30);
    assert_eq!(allocation.reserved_media_audio_cus, 8);
    assert_eq!(allocation.lanes[2].cu_budget, 8);
    assert_eq!(
        allocation.scheduler_cus + allocation.worker_cus + allocation.reserved_media_audio_cus,
        allocation.total_cus
    );
}

#[test]
fn infeasible_audio_reservation_is_rejected() {
    let config = CuSplitConfig::gfx1151_default().with_reserved_media_audio(37);
    let err = CuSplitAllocation::compute(&config).unwrap_err();
    assert_eq!(
        err,
        PersistentDecodeError::InsufficientCus {
            total_cus: 40,
            scheduler_cus: 2,
            min_worker_cus: 2,
            reserved_media_audio_cus: 37,
            required_cus: 41,
        }
    );

    let overflow = CuSplitConfig::gfx1151_default().with_reserved_media_audio(u32::MAX);
    assert!(matches!(
        CuSplitAllocation::compute(&overflow).unwrap_err(),
        PersistentDecodeError::CuBudgetOverflow { .. }
    ));
}

#[test]
fn prefill_batches_are_rejected_and_decode_batches_accepted() {
    let config = CuSplitConfig::gfx1151_default();
    let spec = spec_for(vec![0, 1], true);
    let err = plan_decode_cu_split(&config, 16, &spec).unwrap_err();
    assert_eq!(
        err,
        PersistentDecodeError::PrefillRejected {
            batch: 16,
            max_decode_batch: 8,
        }
    );
    for batch in [1usize, 4, 8] {
        let graph = plan_decode_cu_split(&config, batch, &spec).unwrap();
        assert_eq!(graph.batch, batch as u32);
        assert!(graph.checked);
        check_magos_acyclic(&graph).unwrap();
    }
    assert_eq!(
        plan_decode_cu_split(&config, 0, &spec).unwrap_err(),
        PersistentDecodeError::EmptyBatch
    );
}

fn single_lane_allocation(
    queue: u16,
    partition: QueuePartition,
    capacity: u32,
) -> CuSplitAllocation {
    CuSplitAllocation {
        total_cus: 8,
        scheduler_cus: 0,
        worker_cus: 8,
        reserved_media_audio_cus: 0,
        lanes: vec![QueueLane {
            id: QueueId(queue),
            partition,
            cu_budget: 8,
            capacity,
        }],
    }
}

#[test]
fn magos_rejects_two_node_data_cycle_with_exact_path() {
    let nodes = vec![worker_node(0, 1, vec![1]), worker_node(1, 1, vec![0])];
    let allocation = single_lane_allocation(1, QueuePartition::Worker, 16);
    let mut graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, nodes);
    let err = check_magos_acyclic(&graph).unwrap_err();
    assert_eq!(
        err,
        MagosCycleError::DataCycle {
            path: vec![TaskId(0), TaskId(1), TaskId(0)],
        }
    );
    assert!(graph.verify().is_err());
    assert!(!graph.checked);
}

#[test]
fn magos_rejects_three_hop_and_self_loop_data_cycles() {
    let allocation = single_lane_allocation(1, QueuePartition::Worker, 16);
    let nodes = vec![
        worker_node(0, 1, vec![2]),
        worker_node(1, 1, vec![0]),
        worker_node(2, 1, vec![1]),
    ];
    let graph = PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, nodes);
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::DataCycle {
            path: vec![TaskId(0), TaskId(1), TaskId(2), TaskId(0)],
        }
    );

    let self_loop = vec![worker_node(5, 1, vec![5])];
    let graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, self_loop);
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::DataCycle {
            path: vec![TaskId(5), TaskId(5)],
        }
    );
}

#[test]
fn magos_rejects_cross_queue_wait_signal_cycles() {
    let allocation = worker_lanes(&[0, 1, 2]);
    let two_queue_nodes = vec![
        worker_node(0, 1, vec![]),
        worker_node(1, 0, vec![0]),
        worker_node(2, 1, vec![1]),
    ];
    let graph =
        PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, two_queue_nodes);
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::QueueWaitCycle {
            path: vec![QueueId(0), QueueId(1), QueueId(0)],
        }
    );

    let three_queue_nodes = vec![
        worker_node(0, 1, vec![]),
        worker_node(1, 0, vec![0]),
        worker_node(2, 2, vec![1]),
        worker_node(3, 1, vec![2]),
    ];
    let graph = PersistentTaskGraph::new(
        1,
        allocation.clone(),
        DEFAULT_MAX_GRID_DIM,
        three_queue_nodes,
    );
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::QueueWaitCycle {
            path: vec![QueueId(0), QueueId(1), QueueId(2), QueueId(0)],
        }
    );

    let self_wait_nodes = vec![worker_node(0, 0, vec![])];
    let graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, self_wait_nodes)
        .with_explicit_queue_wait(QueueId(0), QueueId(0));
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::QueueWaitCycle {
            path: vec![QueueId(0), QueueId(0)],
        }
    );
}

#[test]
fn magos_rejects_duplicate_ids_dangling_deps_and_queue_overflow() {
    let allocation = single_lane_allocation(0, QueuePartition::Worker, 1);
    let duplicate = vec![worker_node(0, 0, vec![]), worker_node(0, 0, vec![])];
    let graph = PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, duplicate);
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::DuplicateTaskId { task_id: TaskId(0) }
    );

    let dangling = vec![worker_node(0, 0, vec![9])];
    let graph = PersistentTaskGraph::new(1, allocation.clone(), DEFAULT_MAX_GRID_DIM, dangling);
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::UnknownDependency {
            task_id: TaskId(0),
            missing_dep: TaskId(9),
        }
    );

    let overflow = vec![worker_node(0, 0, vec![]), worker_node(1, 0, vec![0])];
    let graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, overflow);
    assert_eq!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::QueueCapacityOverflow {
            queue: QueueId(0),
            tasks: 2,
            capacity: 1,
        }
    );

    let media_allocation =
        CuSplitAllocation::compute(&CuSplitConfig::gfx1151_default().with_reserved_media_audio(4))
            .unwrap();
    let media_misuse = vec![PersistentTaskNode {
        id: TaskId(0),
        kind: TaskNodeKind::GateUpExpert,
        queue: MEDIA_AUDIO_QUEUE,
        deps: vec![],
        expert_id: 0,
        groups: [1, 1, 1],
        cu_slot: 0,
        flags: 0,
        byte_offset: 0,
        byte_len: 64,
    }];
    let graph = PersistentTaskGraph::new(1, media_allocation, DEFAULT_MAX_GRID_DIM, media_misuse);
    assert!(matches!(
        check_magos_acyclic(&graph).unwrap_err(),
        MagosCycleError::QueuePartitionMismatch { .. }
    ));
}

#[test]
fn magos_accepts_diamond_dag_and_multi_queue_producer_consumer() {
    let allocation = single_lane_allocation(0, QueuePartition::Worker, 16);
    let diamond = vec![
        worker_node(0, 0, vec![]),
        worker_node(1, 0, vec![0]),
        worker_node(2, 0, vec![0]),
        worker_node(3, 0, vec![1, 2]),
    ];
    let mut graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, diamond);
    let schedule = graph.verify().unwrap();
    assert_eq!(
        schedule.order,
        vec![TaskId(0), TaskId(1), TaskId(2), TaskId(3)]
    );
    assert_eq!(
        schedule.node_waves,
        vec![
            (TaskId(0), 0),
            (TaskId(1), 1),
            (TaskId(2), 1),
            (TaskId(3), 2),
        ]
    );
    assert_eq!(schedule.queue_wave_depths, vec![(QueueId(0), 3)]);

    let allocation = CuSplitAllocation::compute(&CuSplitConfig::gfx1151_default()).unwrap();
    let nodes = vec![
        PersistentTaskNode {
            id: TaskId(0),
            kind: TaskNodeKind::QueueDispatch,
            queue: SCHEDULER_QUEUE,
            deps: vec![],
            expert_id: NO_EXPERT,
            groups: [1, 1, 1],
            cu_slot: 0,
            flags: TaskNodeKind::QueueDispatch.default_flags(),
            byte_offset: 0,
            byte_len: 64,
        },
        PersistentTaskNode {
            id: TaskId(1),
            kind: TaskNodeKind::Router,
            queue: WORKER_QUEUE,
            deps: vec![TaskId(0)],
            expert_id: NO_EXPERT,
            groups: [1, 1, 1],
            cu_slot: 0,
            flags: TaskNodeKind::Router.default_flags(),
            byte_offset: 256,
            byte_len: 64,
        },
    ];
    let mut graph = PersistentTaskGraph::new(1, allocation, DEFAULT_MAX_GRID_DIM, nodes);
    let schedule = graph.verify().unwrap();
    assert_eq!(schedule.order, vec![TaskId(0), TaskId(1)]);
    assert_eq!(
        schedule.queue_wave_depths,
        vec![(QueueId(0), 1), (QueueId(1), 2)]
    );
}

mod extended;
