use std::collections::BTreeMap;

use crate::topo::AllocDomainId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AllocError {
    #[error("unknown allocator domain {0:?}")]
    UnknownDomain(AllocDomainId),
    #[error("domain {domain:?} out of pool space: requested {len} B (align {align})")]
    OutOfSpace {
        domain: AllocDomainId,
        len: u64,
        align: u64,
    },
    #[error("invalid free range [{offset}..+{len}) in domain {domain:?}")]
    InvalidFree {
        domain: AllocDomainId,
        offset: u64,
        len: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainPoolStats {
    pub domain: AllocDomainId,
    pub capacity_bytes: u64,
    pub allocated_bytes: u64,
    pub free_bytes: u64,
    pub free_segments: usize,
}

struct DomainPool {
    capacity: u64,
    allocated: u64,
    /// Disjoint, sorted, coalesced free spans `(offset, len)`.
    free_list: Vec<(u64, u64)>,
}

impl DomainPool {
    fn new(capacity: u64) -> Self {
        let free_list = if capacity > 0 {
            vec![(0, capacity)]
        } else {
            Vec::new()
        };
        Self {
            capacity,
            allocated: 0,
            free_list,
        }
    }

    fn allocate(&mut self, len: u64, alignment: u64) -> Option<u64> {
        let align = alignment.max(1);
        assert!(align.is_power_of_two(), "alignment must be power of two");
        let len = len.max(1);
        for idx in 0..self.free_list.len() {
            let (seg_start, seg_len) = self.free_list[idx];
            let seg_end = seg_start + seg_len;
            let rem = seg_start & (align - 1);
            let aligned_start = if rem == 0 {
                seg_start
            } else {
                seg_start.checked_add(align - rem)?
            };
            let end = aligned_start.checked_add(len)?;
            if end <= seg_end {
                self.free_list.remove(idx);
                let mut insert_pos = idx;
                if aligned_start > seg_start {
                    self.free_list
                        .insert(insert_pos, (seg_start, aligned_start - seg_start));
                    insert_pos += 1;
                }
                if end < seg_end {
                    self.free_list.insert(insert_pos, (end, seg_end - end));
                }
                self.allocated = self.allocated.saturating_add(len);
                return Some(aligned_start);
            }
        }
        None
    }

    fn free(&mut self, offset: u64, len: u64) -> bool {
        let len = len.max(1);
        let end = match offset.checked_add(len) {
            Some(e) if e <= self.capacity => e,
            _ => return false,
        };
        // Reject overlaps with existing free segments (double-free detection).
        let insert_idx = match self.free_list.binary_search_by_key(&offset, |&(s, _)| s) {
            Ok(_) => return false,
            Err(idx) => idx,
        };
        if insert_idx > 0 {
            let (ps, pl) = self.free_list[insert_idx - 1];
            if ps + pl > offset {
                return false;
            }
        }
        if insert_idx < self.free_list.len() && end > self.free_list[insert_idx].0 {
            return false;
        }
        self.free_list.insert(insert_idx, (offset, len));
        // Coalesce with next segment.
        if insert_idx + 1 < self.free_list.len() {
            let (cs, cl) = self.free_list[insert_idx];
            let (ns, nl) = self.free_list[insert_idx + 1];
            if cs + cl == ns {
                self.free_list[insert_idx] = (cs, cl + nl);
                self.free_list.remove(insert_idx + 1);
            }
        }
        // Coalesce with previous segment.
        if insert_idx > 0 {
            let (ps, pl) = self.free_list[insert_idx - 1];
            let (cs, cl) = self.free_list[insert_idx];
            if ps + pl == cs {
                self.free_list[insert_idx - 1] = (ps, pl + cl);
                self.free_list.remove(insert_idx);
            }
        }
        self.allocated = self.allocated.saturating_sub(len);
        true
    }

    fn free_bytes(&self) -> u64 {
        self.free_list
            .iter()
            .fold(0u64, |acc, &(_, l)| acc.saturating_add(l))
    }
}

/// Per-[`AllocDomainId`] aligned free-list pool with strict byte conservation.
#[derive(Default)]
pub struct PoolAllocator {
    domains: BTreeMap<AllocDomainId, DomainPool>,
}

impl PoolAllocator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_domain(&mut self, domain: AllocDomainId, capacity_bytes: u64) {
        self.domains.insert(domain, DomainPool::new(capacity_bytes));
    }

    pub fn allocate(
        &mut self,
        domain: AllocDomainId,
        len: u64,
        alignment: u64,
    ) -> Result<u64, AllocError> {
        let pool = self
            .domains
            .get_mut(&domain)
            .ok_or(AllocError::UnknownDomain(domain))?;
        pool.allocate(len, alignment).ok_or(AllocError::OutOfSpace {
            domain,
            len,
            align: alignment,
        })
    }

    pub fn free_slot(
        &mut self,
        domain: AllocDomainId,
        offset: u64,
        len: u64,
    ) -> Result<(), AllocError> {
        let pool = self
            .domains
            .get_mut(&domain)
            .ok_or(AllocError::UnknownDomain(domain))?;
        if !pool.free(offset, len) {
            return Err(AllocError::InvalidFree {
                domain,
                offset,
                len,
            });
        }
        Ok(())
    }

    pub fn stats(&self, domain: AllocDomainId) -> Option<DomainPoolStats> {
        let pool = self.domains.get(&domain)?;
        Some(DomainPoolStats {
            domain,
            capacity_bytes: pool.capacity,
            allocated_bytes: pool.allocated,
            free_bytes: pool.free_bytes(),
            free_segments: pool.free_list.len(),
        })
    }

    pub fn verify_conservation(&self) -> Result<(), String> {
        for (&dom, pool) in &self.domains {
            let free = pool.free_bytes();
            if pool.allocated.saturating_add(free) != pool.capacity {
                return Err(format!(
                    "pool conservation violated on {dom:?}: allocated({}) + free({free}) != cap({})",
                    pool.allocated, pool.capacity
                ));
            }
        }
        Ok(())
    }
}
