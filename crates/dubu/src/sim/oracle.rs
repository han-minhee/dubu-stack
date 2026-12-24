use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BeladyResult {
    pub hits: u64,
    pub misses: u64,
    pub compulsory_bytes: u64,
    pub capacity_miss_bytes: u64,
    pub total_migration_bytes: u64,
    pub hit_rate: f64,
}

/// Exact offline Belady MIN (furthest-next-use) cache oracle isolating capacity effects from policy.
pub fn belady_min_oracle(
    trace: &[u64],
    item_sizes: &HashMap<u64, u64>,
    fast_capacity_bytes: u64,
) -> BeladyResult {
    let mut future_positions: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, &item) in trace.iter().enumerate().rev() {
        future_positions.entry(item).or_default().push(idx);
    }

    let mut resident: BTreeMap<u64, u64> = BTreeMap::new();
    let mut seen: HashMap<u64, bool> = HashMap::new();
    let mut used = 0u64;
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut compulsory_bytes = 0u64;
    let mut capacity_miss_bytes = 0u64;

    for &item in trace {
        if let Some(pos_list) = future_positions.get_mut(&item) {
            let _ = pos_list.pop();
        }
        let size = item_sizes.get(&item).copied().unwrap_or(1);
        if resident.contains_key(&item) {
            hits += 1;
            continue;
        }
        misses += 1;
        if seen.insert(item, true).is_none() {
            compulsory_bytes = compulsory_bytes.saturating_add(size);
        } else {
            capacity_miss_bytes = capacity_miss_bytes.saturating_add(size);
        }
        if size > fast_capacity_bytes {
            continue;
        }
        while used.saturating_add(size) > fast_capacity_bytes {
            let victim = resident.keys().copied().max_by_key(|k| {
                future_positions
                    .get(k)
                    .and_then(|v| v.last().copied())
                    .unwrap_or(usize::MAX)
            });
            let Some(v) = victim else {
                break;
            };
            let v_size = resident.remove(&v).unwrap_or(0);
            used = used.saturating_sub(v_size);
        }
        resident.insert(item, size);
        used = used.saturating_add(size);
    }

    let total = hits + misses;
    BeladyResult {
        hits,
        misses,
        compulsory_bytes,
        capacity_miss_bytes,
        total_migration_bytes: compulsory_bytes.saturating_add(capacity_miss_bytes),
        hit_rate: if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        },
    }
}
