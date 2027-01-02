//! ABI-safe GPU indirect dispatch command and task header serialization.

use std::collections::{BTreeMap, BTreeSet};

use super::acyclic::{MagosCycleError, check_magos_acyclic};
use super::config::*;
use super::graph::*;

/// ABI-safe GPU indirect dispatch command (12 bytes, `#[repr(C)]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndirectDispatchCmd {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

pub const INDIRECT_CMD_SIZE: usize = 12;
pub const INDIRECT_CMD_OFFSET_X: usize = 0;
pub const INDIRECT_CMD_OFFSET_Y: usize = 4;
pub const INDIRECT_CMD_OFFSET_Z: usize = 8;

impl IndirectDispatchCmd {
    pub const fn new(group_count_x: u32, group_count_y: u32, group_count_z: u32) -> Self {
        Self {
            group_count_x,
            group_count_y,
            group_count_z,
        }
    }

    /// Serialize in fixed little-endian ABI order.
    pub fn to_le_bytes(self) -> [u8; INDIRECT_CMD_SIZE] {
        let mut out = [0u8; INDIRECT_CMD_SIZE];
        out[INDIRECT_CMD_OFFSET_X..INDIRECT_CMD_OFFSET_X + 4]
            .copy_from_slice(&self.group_count_x.to_le_bytes());
        out[INDIRECT_CMD_OFFSET_Y..INDIRECT_CMD_OFFSET_Y + 4]
            .copy_from_slice(&self.group_count_y.to_le_bytes());
        out[INDIRECT_CMD_OFFSET_Z..INDIRECT_CMD_OFFSET_Z + 4]
            .copy_from_slice(&self.group_count_z.to_le_bytes());
        out
    }

    /// Decode a little-endian ABI command, rejecting wrong lengths and zero dimensions.
    pub fn decode_le_bytes(bytes: &[u8]) -> Result<Self, DispatchBuildError> {
        if bytes.len() != INDIRECT_CMD_SIZE {
            return Err(DispatchBuildError::InvalidEncodedLength {
                expected: INDIRECT_CMD_SIZE,
                actual: bytes.len(),
            });
        }
        let group_count_x = read_u32(bytes, INDIRECT_CMD_OFFSET_X);
        let group_count_y = read_u32(bytes, INDIRECT_CMD_OFFSET_Y);
        let group_count_z = read_u32(bytes, INDIRECT_CMD_OFFSET_Z);
        for (axis, value) in [group_count_x, group_count_y, group_count_z]
            .into_iter()
            .enumerate()
        {
            if value == 0 {
                return Err(DispatchBuildError::ZeroGridDimension {
                    task_id: TaskId(0),
                    axis: axis as u8,
                });
            }
        }
        Ok(Self {
            group_count_x,
            group_count_y,
            group_count_z,
        })
    }
}

/// ABI-safe persistent task header stored alongside each indirect dispatch command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndirectTaskHeader {
    pub task_id: u32,
    pub queue_id: u32,
    pub node_kind: u32,
    pub expert_id: u32,
    pub dep_count: u32,
    pub dep_offset: u32,
    pub cu_slot: u32,
    pub flags: u32,
    pub byte_offset: u64,
    pub byte_len: u64,
}

pub const INDIRECT_TASK_HEADER_SIZE: usize = 48;
pub const INDIRECT_HEADER_OFFSET_TASK_ID: usize = 0;
pub const INDIRECT_HEADER_OFFSET_QUEUE_ID: usize = 4;
pub const INDIRECT_HEADER_OFFSET_NODE_KIND: usize = 8;
pub const INDIRECT_HEADER_OFFSET_EXPERT_ID: usize = 12;
pub const INDIRECT_HEADER_OFFSET_DEP_COUNT: usize = 16;
pub const INDIRECT_HEADER_OFFSET_DEP_OFFSET: usize = 20;
pub const INDIRECT_HEADER_OFFSET_CU_SLOT: usize = 24;
pub const INDIRECT_HEADER_OFFSET_FLAGS: usize = 28;
pub const INDIRECT_HEADER_OFFSET_BYTE_OFFSET: usize = 32;
pub const INDIRECT_HEADER_OFFSET_BYTE_LEN: usize = 40;

impl IndirectTaskHeader {
    /// Serialize in fixed little-endian ABI order (48 bytes).
    pub fn to_le_bytes(self) -> [u8; INDIRECT_TASK_HEADER_SIZE] {
        let mut out = [0u8; INDIRECT_TASK_HEADER_SIZE];
        out[INDIRECT_HEADER_OFFSET_TASK_ID..INDIRECT_HEADER_OFFSET_TASK_ID + 4]
            .copy_from_slice(&self.task_id.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_QUEUE_ID..INDIRECT_HEADER_OFFSET_QUEUE_ID + 4]
            .copy_from_slice(&self.queue_id.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_NODE_KIND..INDIRECT_HEADER_OFFSET_NODE_KIND + 4]
            .copy_from_slice(&self.node_kind.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_EXPERT_ID..INDIRECT_HEADER_OFFSET_EXPERT_ID + 4]
            .copy_from_slice(&self.expert_id.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_DEP_COUNT..INDIRECT_HEADER_OFFSET_DEP_COUNT + 4]
            .copy_from_slice(&self.dep_count.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_DEP_OFFSET..INDIRECT_HEADER_OFFSET_DEP_OFFSET + 4]
            .copy_from_slice(&self.dep_offset.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_CU_SLOT..INDIRECT_HEADER_OFFSET_CU_SLOT + 4]
            .copy_from_slice(&self.cu_slot.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_FLAGS..INDIRECT_HEADER_OFFSET_FLAGS + 4]
            .copy_from_slice(&self.flags.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_BYTE_OFFSET..INDIRECT_HEADER_OFFSET_BYTE_OFFSET + 8]
            .copy_from_slice(&self.byte_offset.to_le_bytes());
        out[INDIRECT_HEADER_OFFSET_BYTE_LEN..INDIRECT_HEADER_OFFSET_BYTE_LEN + 8]
            .copy_from_slice(&self.byte_len.to_le_bytes());
        out
    }

    /// Decode a little-endian ABI task header with length, tag, and overflow validation.
    pub fn decode_le_bytes(bytes: &[u8]) -> Result<Self, DispatchBuildError> {
        if bytes.len() != INDIRECT_TASK_HEADER_SIZE {
            return Err(DispatchBuildError::InvalidEncodedLength {
                expected: INDIRECT_TASK_HEADER_SIZE,
                actual: bytes.len(),
            });
        }
        let task_id = read_u32(bytes, INDIRECT_HEADER_OFFSET_TASK_ID);
        let node_kind = read_u32(bytes, INDIRECT_HEADER_OFFSET_NODE_KIND);
        if TaskNodeKind::from_tag(node_kind).is_none() {
            return Err(DispatchBuildError::InvalidNodeKindTag { tag: node_kind });
        }
        let dep_count = read_u32(bytes, INDIRECT_HEADER_OFFSET_DEP_COUNT);
        let dep_offset = read_u32(bytes, INDIRECT_HEADER_OFFSET_DEP_OFFSET);
        if dep_offset.checked_add(dep_count).is_none() {
            return Err(DispatchBuildError::DependencyTableOverflow {
                task_id: TaskId(task_id),
            });
        }
        let byte_offset = read_u64(bytes, INDIRECT_HEADER_OFFSET_BYTE_OFFSET);
        let byte_len = read_u64(bytes, INDIRECT_HEADER_OFFSET_BYTE_LEN);
        if byte_offset.checked_add(byte_len).is_none() {
            return Err(DispatchBuildError::OffsetOverflow {
                task_id: TaskId(task_id),
                byte_offset,
                byte_len,
            });
        }
        Ok(Self {
            task_id,
            queue_id: read_u32(bytes, INDIRECT_HEADER_OFFSET_QUEUE_ID),
            node_kind,
            expert_id: read_u32(bytes, INDIRECT_HEADER_OFFSET_EXPERT_ID),
            dep_count,
            dep_offset,
            cu_slot: read_u32(bytes, INDIRECT_HEADER_OFFSET_CU_SLOT),
            flags: read_u32(bytes, INDIRECT_HEADER_OFFSET_FLAGS),
            byte_offset,
            byte_len,
        })
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(raw)
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(raw)
}

/// Descriptor table construction and decoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchBuildError {
    UncheckedGraph,
    GraphInvalid(MagosCycleError),
    ZeroGridDimension {
        task_id: TaskId,
        axis: u8,
    },
    GridDimensionTooLarge {
        task_id: TaskId,
        axis: u8,
        value: u32,
        max_grid_dim: u32,
    },
    OffsetOverflow {
        task_id: TaskId,
        byte_offset: u64,
        byte_len: u64,
    },
    CuSlotOutOfRange {
        task_id: TaskId,
        cu_slot: u32,
        cu_budget: u32,
    },
    DependencyTableOverflow {
        task_id: TaskId,
    },
    InvalidEncodedLength {
        expected: usize,
        actual: usize,
    },
    InvalidNodeKindTag {
        tag: u32,
    },
}

/// Encoded persistent decode indirect dispatch table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentDecodeDescriptorTable {
    pub commands: Vec<IndirectDispatchCmd>,
    pub headers: Vec<IndirectTaskHeader>,
    pub dependency_ids: Vec<u32>,
    /// Packed little-endian buffer: commands, then headers, then dependency ids.
    pub buffer: Vec<u8>,
}

impl PersistentDecodeDescriptorTable {
    /// Packed little-endian descriptor bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer
    }
}

/// Build checked GPU indirect dispatch commands and task headers. Fails closed on
/// cyclic/invalid graphs, unchecked graphs, bad workgroup dimensions, offset
/// overflow, or out-of-range CU slots.
pub fn build_indirect_dispatch_table(
    graph: &PersistentTaskGraph,
) -> Result<PersistentDecodeDescriptorTable, DispatchBuildError> {
    let schedule = check_magos_acyclic(graph).map_err(DispatchBuildError::GraphInvalid)?;
    if !graph.checked {
        return Err(DispatchBuildError::UncheckedGraph);
    }

    let node_map: BTreeMap<TaskId, &PersistentTaskNode> =
        graph.nodes.iter().map(|node| (node.id, node)).collect();
    let lane_map: BTreeMap<QueueId, &QueueLane> = graph
        .allocation
        .lanes
        .iter()
        .map(|lane| (lane.id, lane))
        .collect();

    let mut commands = Vec::with_capacity(schedule.order.len());
    let mut headers = Vec::with_capacity(schedule.order.len());
    let mut dependency_ids = Vec::new();

    for &task_id in &schedule.order {
        let node = node_map[&task_id];
        for (axis, &value) in node.groups.iter().enumerate() {
            if value == 0 {
                return Err(DispatchBuildError::ZeroGridDimension {
                    task_id,
                    axis: axis as u8,
                });
            }
            if value > graph.max_grid_dim {
                return Err(DispatchBuildError::GridDimensionTooLarge {
                    task_id,
                    axis: axis as u8,
                    value,
                    max_grid_dim: graph.max_grid_dim,
                });
            }
        }
        let end_offset = node.byte_offset.checked_add(node.byte_len).ok_or(
            DispatchBuildError::OffsetOverflow {
                task_id,
                byte_offset: node.byte_offset,
                byte_len: node.byte_len,
            },
        )?;
        if end_offset < node.byte_offset {
            return Err(DispatchBuildError::OffsetOverflow {
                task_id,
                byte_offset: node.byte_offset,
                byte_len: node.byte_len,
            });
        }
        let lane = lane_map[&node.queue];
        if node.cu_slot >= lane.cu_budget {
            return Err(DispatchBuildError::CuSlotOutOfRange {
                task_id,
                cu_slot: node.cu_slot,
                cu_budget: lane.cu_budget,
            });
        }
        let mut effective_deps: BTreeSet<TaskId> = node.deps.iter().copied().collect();
        for &(waiter, producer) in &graph.explicit_queue_waits {
            if waiter == node.queue {
                for other in &graph.nodes {
                    if other.queue == producer && other.id != node.id {
                        effective_deps.insert(other.id);
                    }
                }
            }
        }
        let dep_offset_u32 = u32::try_from(dependency_ids.len())
            .map_err(|_| DispatchBuildError::DependencyTableOverflow { task_id })?;
        let dep_count_u32 = u32::try_from(effective_deps.len())
            .map_err(|_| DispatchBuildError::DependencyTableOverflow { task_id })?;
        dep_offset_u32
            .checked_add(dep_count_u32)
            .ok_or(DispatchBuildError::DependencyTableOverflow { task_id })?;
        dependency_ids.extend(effective_deps.into_iter().map(|dep| dep.0));

        commands.push(IndirectDispatchCmd::new(
            node.groups[0],
            node.groups[1],
            node.groups[2],
        ));
        headers.push(IndirectTaskHeader {
            task_id: node.id.0,
            queue_id: u32::from(node.queue.0),
            node_kind: node.kind.tag(),
            expert_id: node.expert_id,
            dep_count: dep_count_u32,
            dep_offset: dep_offset_u32,
            cu_slot: node.cu_slot,
            flags: node.flags,
            byte_offset: node.byte_offset,
            byte_len: node.byte_len,
        });
    }

    let mut buffer = Vec::with_capacity(
        commands.len() * INDIRECT_CMD_SIZE
            + headers.len() * INDIRECT_TASK_HEADER_SIZE
            + dependency_ids.len() * 4,
    );
    for cmd in &commands {
        buffer.extend_from_slice(&cmd.to_le_bytes());
    }
    for header in &headers {
        buffer.extend_from_slice(&header.to_le_bytes());
    }
    for dep in &dependency_ids {
        buffer.extend_from_slice(&dep.to_le_bytes());
    }

    Ok(PersistentDecodeDescriptorTable {
        commands,
        headers,
        dependency_ids,
        buffer,
    })
}
