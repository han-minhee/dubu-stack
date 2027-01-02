//! Static MAGOS data-dependency and cross-queue wait/signal cycle verification.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use super::config::*;
use super::graph::*;

/// Static MAGOS verification failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MagosCycleError {
    DataCycle {
        /// Closed cycle path, e.g. `[A, B, A]`.
        path: Vec<TaskId>,
    },
    QueueWaitCycle {
        /// Closed queue wait/signal cycle, e.g. `[Q0, Q1, Q0]`.
        path: Vec<QueueId>,
    },
    DuplicateTaskId {
        task_id: TaskId,
    },
    DuplicateDependency {
        task_id: TaskId,
        dep: TaskId,
    },
    UnknownDependency {
        task_id: TaskId,
        missing_dep: TaskId,
    },
    UnknownQueue {
        task_id: TaskId,
        queue: QueueId,
    },
    DuplicateQueueId {
        queue: QueueId,
    },
    QueuePartitionMismatch {
        task_id: TaskId,
        kind: TaskNodeKind,
        queue: QueueId,
        expected_partition: QueuePartition,
        actual_partition: QueuePartition,
    },
    QueueCapacityOverflow {
        queue: QueueId,
        tasks: u32,
        capacity: u32,
    },
    UnknownExplicitQueueWait {
        waiter: QueueId,
        producer: QueueId,
    },
}

/// Verified topological schedule and deterministic wave depths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopologicalSchedule {
    /// Deterministic Kahn topological order (ascending `TaskId` tie-break).
    pub order: Vec<TaskId>,
    /// Global dependency wave index for each task, sorted by `TaskId`.
    pub node_waves: Vec<(TaskId, u32)>,
    /// Number of waves observed per queue, sorted by `QueueId`.
    pub queue_wave_depths: Vec<(QueueId, u32)>,
}

fn find_cycle<T: Copy + Ord>(nodes: &[T], adjacency: &BTreeMap<T, BTreeSet<T>>) -> Option<Vec<T>> {
    // Iterative 3-color DFS prevents stack overflow on deep task graphs.
    let mut color: BTreeMap<T, u8> = BTreeMap::new();
    let mut path_stack: Vec<T> = Vec::new();
    let mut frame_stack: Vec<(T, Vec<T>, usize)> = Vec::new();

    for &start in nodes {
        if color.get(&start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let neighbors = adjacency
            .get(&start)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        color.insert(start, 1);
        path_stack.push(start);
        frame_stack.push((start, neighbors, 0));

        while let Some((u, neighbors, next_idx)) = frame_stack.last_mut() {
            if *next_idx >= neighbors.len() {
                color.insert(*u, 2);
                path_stack.pop();
                frame_stack.pop();
                continue;
            }
            let v = neighbors[*next_idx];
            *next_idx += 1;
            match color.get(&v).copied().unwrap_or(0) {
                0 => {
                    let v_neighbors = adjacency
                        .get(&v)
                        .map(|set| set.iter().copied().collect())
                        .unwrap_or_default();
                    color.insert(v, 1);
                    path_stack.push(v);
                    frame_stack.push((v, v_neighbors, 0));
                }
                1 => {
                    if let Some(pos) = path_stack.iter().position(|&x| x == v) {
                        let mut cycle = path_stack[pos..].to_vec();
                        cycle.push(v);
                        return Some(cycle);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Verify a persistent graph is structurally valid, the data-dependency DAG is
/// acyclic, and the MAGOS cross-queue wait/signal graph is acyclic.
pub fn check_magos_acyclic(
    graph: &PersistentTaskGraph,
) -> Result<TopologicalSchedule, MagosCycleError> {
    let mut lanes: BTreeMap<QueueId, &QueueLane> = BTreeMap::new();
    for lane in &graph.allocation.lanes {
        if lanes.insert(lane.id, lane).is_some() {
            return Err(MagosCycleError::DuplicateQueueId { queue: lane.id });
        }
    }

    let mut node_map: BTreeMap<TaskId, &PersistentTaskNode> = BTreeMap::new();
    for node in &graph.nodes {
        if node_map.insert(node.id, node).is_some() {
            return Err(MagosCycleError::DuplicateTaskId { task_id: node.id });
        }
    }

    let mut sorted_ids: Vec<TaskId> = node_map.keys().copied().collect();
    sorted_ids.sort_unstable();

    for &id in &sorted_ids {
        let node = node_map[&id];
        let Some(lane) = lanes.get(&node.queue) else {
            return Err(MagosCycleError::UnknownQueue {
                task_id: node.id,
                queue: node.queue,
            });
        };
        let expected_partition = node.kind.required_partition();
        if lane.partition != expected_partition {
            return Err(MagosCycleError::QueuePartitionMismatch {
                task_id: node.id,
                kind: node.kind,
                queue: node.queue,
                expected_partition,
                actual_partition: lane.partition,
            });
        }
        let mut seen_deps: BTreeSet<TaskId> = BTreeSet::new();
        for &dep in &node.deps {
            if !node_map.contains_key(&dep) {
                return Err(MagosCycleError::UnknownDependency {
                    task_id: node.id,
                    missing_dep: dep,
                });
            }
            if !seen_deps.insert(dep) {
                return Err(MagosCycleError::DuplicateDependency {
                    task_id: node.id,
                    dep,
                });
            }
        }
    }

    let mut counts: BTreeMap<QueueId, u32> = BTreeMap::new();
    for node in &graph.nodes {
        let count = counts.entry(node.queue).or_insert(0);
        *count = count.saturating_add(1);
    }
    for (&queue, &tasks) in &counts {
        let capacity = lanes[&queue].capacity;
        if tasks > capacity {
            return Err(MagosCycleError::QueueCapacityOverflow {
                queue,
                tasks,
                capacity,
            });
        }
    }

    for &(waiter, producer) in &graph.explicit_queue_waits {
        if !lanes.contains_key(&waiter) || !lanes.contains_key(&producer) {
            return Err(MagosCycleError::UnknownExplicitQueueWait { waiter, producer });
        }
    }

    let mut indegree: BTreeMap<TaskId, usize> = BTreeMap::new();
    let mut adjacency: BTreeMap<TaskId, BTreeSet<TaskId>> = BTreeMap::new();
    for &id in &sorted_ids {
        indegree.insert(id, node_map[&id].deps.len());
        adjacency.entry(id).or_default();
    }
    for &id in &sorted_ids {
        for &dep in &node_map[&id].deps {
            adjacency.entry(dep).or_default().insert(id);
        }
    }

    let mut ready: BinaryHeap<Reverse<TaskId>> = BinaryHeap::new();
    for &id in &sorted_ids {
        if indegree[&id] == 0 {
            ready.push(Reverse(id));
        }
    }
    let mut order: Vec<TaskId> = Vec::with_capacity(sorted_ids.len());
    while let Some(Reverse(id)) = ready.pop() {
        order.push(id);
        if let Some(consumers) = adjacency.get(&id) {
            for &consumer in consumers {
                if let Some(indeg) = indegree.get_mut(&consumer) {
                    *indeg -= 1;
                    if *indeg == 0 {
                        ready.push(Reverse(consumer));
                    }
                }
            }
        }
    }
    if order.len() != sorted_ids.len() {
        let cycle = find_cycle(&sorted_ids, &adjacency)
            .unwrap_or_else(|| vec![sorted_ids[0], sorted_ids[0]]);
        return Err(MagosCycleError::DataCycle { path: cycle });
    }

    // Conservative queue-level projection: reject any bidirectional cross-queue dependency
    // (including `Q1:A -> Q0:B -> Q1:C`) so queues form a strict DAG without ping-pong waits.
    let mut wait_adjacency: BTreeMap<QueueId, BTreeSet<QueueId>> = BTreeMap::new();
    let mut queue_ids: BTreeSet<QueueId> = lanes.keys().copied().collect();
    for &id in &sorted_ids {
        let node = node_map[&id];
        wait_adjacency.entry(node.queue).or_default();
        for &dep in &node.deps {
            let producer_queue = node_map[&dep].queue;
            if producer_queue != node.queue {
                wait_adjacency
                    .entry(node.queue)
                    .or_default()
                    .insert(producer_queue);
                queue_ids.insert(producer_queue);
            }
        }
    }
    for &(waiter, producer) in &graph.explicit_queue_waits {
        wait_adjacency.entry(waiter).or_default().insert(producer);
        queue_ids.insert(waiter);
        queue_ids.insert(producer);
    }
    let sorted_queues: Vec<QueueId> = queue_ids.into_iter().collect();
    if let Some(cycle) = find_cycle(&sorted_queues, &wait_adjacency) {
        return Err(MagosCycleError::QueueWaitCycle { path: cycle });
    }

    // Recompute effective scheduling order including explicit queue waits as edges from
    // every task on `producer` queue to every task on `waiter` queue.
    if !graph.explicit_queue_waits.is_empty() {
        let mut queue_tasks: BTreeMap<QueueId, Vec<TaskId>> = BTreeMap::new();
        for &id in &sorted_ids {
            queue_tasks.entry(node_map[&id].queue).or_default().push(id);
        }
        let mut eff_adj: BTreeMap<TaskId, BTreeSet<TaskId>> = adjacency.clone();
        let mut eff_indeg: BTreeMap<TaskId, usize> =
            sorted_ids.iter().map(|&id| (id, 0usize)).collect();
        for &(waiter, producer) in &graph.explicit_queue_waits {
            if let (Some(prods), Some(waits)) =
                (queue_tasks.get(&producer), queue_tasks.get(&waiter))
            {
                for &p in prods {
                    for &w in waits {
                        if p != w {
                            eff_adj.entry(p).or_default().insert(w);
                        }
                    }
                }
            }
        }
        for consumers in eff_adj.values() {
            for &c in consumers {
                *eff_indeg.entry(c).or_insert(0) += 1;
            }
        }
        let mut eff_ready: BinaryHeap<Reverse<TaskId>> = eff_indeg
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(Reverse(id)))
            .collect();
        let mut eff_order = Vec::with_capacity(sorted_ids.len());
        while let Some(Reverse(id)) = eff_ready.pop() {
            eff_order.push(id);
            if let Some(consumers) = eff_adj.get(&id) {
                for &consumer in consumers {
                    if let Some(indeg) = eff_indeg.get_mut(&consumer) {
                        *indeg -= 1;
                        if *indeg == 0 {
                            eff_ready.push(Reverse(consumer));
                        }
                    }
                }
            }
        }
        if eff_order.len() != sorted_ids.len() {
            let cycle = find_cycle(&sorted_ids, &eff_adj)
                .unwrap_or_else(|| vec![sorted_ids[0], sorted_ids[0]]);
            return Err(MagosCycleError::DataCycle { path: cycle });
        }
        order = eff_order;
    }

    let mut levels: BTreeMap<TaskId, u32> = BTreeMap::new();
    for &id in &order {
        let level = node_map[&id]
            .deps
            .iter()
            .filter_map(|dep| levels.get(dep).copied())
            .max()
            .map_or(0, |max_dep| max_dep.saturating_add(1));
        levels.insert(id, level);
    }
    let node_waves: Vec<(TaskId, u32)> = sorted_ids
        .iter()
        .map(|&id| (id, levels.get(&id).copied().unwrap_or(0)))
        .collect();
    let mut queue_depth: BTreeMap<QueueId, u32> = BTreeMap::new();
    for &id in &sorted_ids {
        let queue = node_map[&id].queue;
        let depth = levels.get(&id).copied().unwrap_or(0).saturating_add(1);
        queue_depth
            .entry(queue)
            .and_modify(|current| *current = (*current).max(depth))
            .or_insert(depth);
    }
    let queue_wave_depths: Vec<(QueueId, u32)> = queue_depth.into_iter().collect();

    Ok(TopologicalSchedule {
        order,
        node_waves,
        queue_wave_depths,
    })
}
