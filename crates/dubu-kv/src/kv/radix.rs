//! Compressed, LoRA-scoped radix prefix index for read-only prefix matching and residency tracking.

use std::collections::HashMap;

use crate::kv::{EvictionClass, PrefixKey, PrefixMatchInfo};

#[derive(Debug, Clone, Copy)]
struct RadixBlockMeta {
    in_ram: bool,
    in_ssd: bool,
    eviction_class: EvictionClass,
    hits: u32,
}

impl RadixBlockMeta {
    fn is_live(self) -> bool {
        self.in_ram || self.in_ssd
    }
}

#[derive(Debug, Clone)]
struct RadixEdge {
    hashes: Vec<u64>,
    child: usize,
}

#[derive(Debug, Default)]
struct RadixNode {
    children: HashMap<u64, RadixEdge>,
}

/// Path-compressed radix tree partitioned by `lora_scope` (`0` = base model).
///
/// Edge compression collapses unbranched system-prompt spans into single `Vec<u64>` segments
/// while `key_to_meta` remains the O(1) single source of truth for RAM/SSD residency,
/// eviction class, and hit counts so read-only queries never mutate LRU state.
#[derive(Debug, Default)]
pub struct RadixPrefixIndex {
    block_size: usize,
    nodes: Vec<RadixNode>,
    roots: HashMap<u64, usize>,
    key_to_meta: HashMap<PrefixKey, RadixBlockMeta>,
}

impl RadixPrefixIndex {
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            nodes: Vec::new(),
            roots: HashMap::new(),
            key_to_meta: HashMap::new(),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of tracked `(lora_scope, block_hash)` entries currently live in RAM or SSD.
    pub fn len(&self) -> usize {
        self.key_to_meta.len()
    }

    pub fn is_empty(&self) -> bool {
        self.key_to_meta.is_empty()
    }

    /// Number of compressed tree nodes allocated (useful for validating path compression).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn ensure_root(&mut self, lora_scope: u64) -> usize {
        if let Some(&root) = self.roots.get(&lora_scope) {
            return root;
        }
        let id = self.nodes.len();
        self.nodes.push(RadixNode::default());
        self.roots.insert(lora_scope, id);
        id
    }

    /// Insert or update a contiguous chain of cumulative prefix block hashes starting at block 0.
    pub fn insert_chain(
        &mut self,
        lora_scope: u64,
        hashes: &[u64],
        in_ram: bool,
        in_ssd: bool,
        class: EvictionClass,
        bump_hits: bool,
    ) {
        if hashes.is_empty() || (!in_ram && !in_ssd) {
            return;
        }
        for &h in hashes {
            let key = (lora_scope, h);
            let entry = self.key_to_meta.entry(key).or_insert(RadixBlockMeta {
                in_ram,
                in_ssd,
                eviction_class: class,
                hits: 0,
            });
            entry.in_ram |= in_ram;
            entry.in_ssd |= in_ssd;
            if class > entry.eviction_class {
                entry.eviction_class = class;
            }
            if bump_hits {
                entry.hits = entry.hits.saturating_add(1);
            }
        }

        let mut cur = self.ensure_root(lora_scope);
        let mut idx = 0usize;
        while idx < hashes.len() {
            let first = hashes[idx];
            if !self.nodes[cur].children.contains_key(&first) {
                let child = self.nodes.len();
                self.nodes.push(RadixNode::default());
                self.nodes[cur].children.insert(
                    first,
                    RadixEdge {
                        hashes: hashes[idx..].to_vec(),
                        child,
                    },
                );
                return;
            }

            let common = {
                let edge = &self.nodes[cur].children[&first];
                edge.hashes
                    .iter()
                    .zip(&hashes[idx..])
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            let edge_len = self.nodes[cur].children[&first].hashes.len();
            if common == edge_len {
                cur = self.nodes[cur].children[&first].child;
                idx += common;
                continue;
            }

            // Split the compressed edge at `common` where the new chain diverges or terminates.
            let old_edge = self.nodes[cur].children.remove(&first).expect("checked");
            let mid = self.nodes.len();
            self.nodes.push(RadixNode::default());
            let remainder = old_edge.hashes[common..].to_vec();
            let rem_first = remainder[0];
            self.nodes[mid].children.insert(
                rem_first,
                RadixEdge {
                    hashes: remainder,
                    child: old_edge.child,
                },
            );
            if idx + common < hashes.len() {
                let new_leaf = self.nodes.len();
                self.nodes.push(RadixNode::default());
                let new_rem = hashes[idx + common..].to_vec();
                let new_first = new_rem[0];
                self.nodes[mid].children.insert(
                    new_first,
                    RadixEdge {
                        hashes: new_rem,
                        child: new_leaf,
                    },
                );
            }
            self.nodes[cur].children.insert(
                first,
                RadixEdge {
                    hashes: old_edge.hashes[..common].to_vec(),
                    child: mid,
                },
            );
            return;
        }
    }

    /// Register a single block residency update when full parent chain is already known.
    pub fn mark_ram_state(&mut self, key: PrefixKey, in_ram: bool) {
        if let Some(meta) = self.key_to_meta.get_mut(&key) {
            meta.in_ram = in_ram;
            if !meta.is_live() {
                self.key_to_meta.remove(&key);
            }
        }
    }

    /// Update SSD residency state for an existing key (removing metadata when neither RAM nor SSD).
    pub fn mark_ssd_state(&mut self, key: PrefixKey, in_ssd: bool) {
        if let Some(meta) = self.key_to_meta.get_mut(&key) {
            meta.in_ssd = in_ssd;
            if !meta.is_live() {
                self.key_to_meta.remove(&key);
            }
        }
    }

    /// Upgrade the stored eviction class for an already-tracked key without modifying tree edges.
    pub fn set_eviction_class(&mut self, key: PrefixKey, class: EvictionClass) {
        if let Some(meta) = self.key_to_meta.get_mut(&key)
            && class > meta.eviction_class
        {
            meta.eviction_class = class;
        }
    }

    /// Restore or raise the recorded hit count for an already-tracked key.
    pub fn set_hits(&mut self, key: PrefixKey, hits: u32) {
        if let Some(meta) = self.key_to_meta.get_mut(&key)
            && hits > meta.hits
        {
            meta.hits = hits;
        }
    }

    /// Remove a key from RAM/SSD residency tracking without restructuring the compressed tree.
    pub fn remove_key(&mut self, key: PrefixKey) {
        self.key_to_meta.remove(&key);
    }

    /// Drop RAM residency flags across all tracked keys while keeping SSD-backed entries live.
    pub fn clear_ram_keep_ssd(&mut self) {
        self.key_to_meta.retain(|_, meta| {
            meta.in_ram = false;
            meta.in_ssd
        });
    }

    /// Read-only contiguous prefix match over cumulative block hashes (does NOT mutate LRU state).
    pub fn match_hashes(&self, lora_scope: u64, hashes: &[u64]) -> PrefixMatchInfo {
        let Some(&root) = self.roots.get(&lora_scope) else {
            return PrefixMatchInfo::default();
        };
        let mut cur = root;
        let mut idx = 0usize;
        let mut ram_blocks = 0usize;
        let mut ssd_blocks = 0usize;

        'outer: while idx < hashes.len() {
            let Some(edge) = self.nodes[cur].children.get(&hashes[idx]) else {
                break;
            };
            for &edge_h in &edge.hashes {
                if idx >= hashes.len() || hashes[idx] != edge_h {
                    break 'outer;
                }
                let Some(meta) = self.key_to_meta.get(&(lora_scope, edge_h)) else {
                    break 'outer;
                };
                if meta.in_ram {
                    ram_blocks += 1;
                } else if meta.in_ssd {
                    ssd_blocks += 1;
                } else {
                    break 'outer;
                }
                idx += 1;
            }
            cur = edge.child;
        }

        let ram_tokens = ram_blocks * self.block_size;
        let ssd_tokens = ssd_blocks * self.block_size;
        PrefixMatchInfo {
            ram_tokens,
            ssd_tokens,
            total_tokens: ram_tokens + ssd_tokens,
        }
    }

    /// Return metadata hit count for `key` if tracked.
    pub fn hits(&self, key: PrefixKey) -> u32 {
        self.key_to_meta.get(&key).map_or(0, |m| m.hits)
    }

    /// Return eviction class for `key` if tracked.
    pub fn eviction_class(&self, key: PrefixKey) -> Option<EvictionClass> {
        self.key_to_meta.get(&key).map(|m| m.eviction_class)
    }
}
