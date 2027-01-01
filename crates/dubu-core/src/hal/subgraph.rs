use std::collections::HashMap;
use std::sync::Arc;

use crate::objects::{FenceToken, LayoutEncoding, Lease};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::hal::progress::{HalError, Queue};

/// Compilation and on-chip memory contract for an NPU or fixed-shape subgraph executor (RFC TQ9).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubgraphContract {
    pub shape_buckets: Vec<(u32, u32, u32)>,
    pub input_layout: LayoutEncoding,
    pub weight_layout: LayoutEncoding,
    pub lram_scratch_bytes: u64,
    pub dma_staging_bytes: u64,
    pub compile_cache_key: [u8; 32],
    pub expected_compile_ms: u64,
    pub parallel_slices: u8,
}

impl SubgraphContract {
    pub fn compute_cache_key(
        op_signature: &str,
        bucket: (u32, u32, u32),
        driver_rev: &str,
    ) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(op_signature.as_bytes());
        h.update(b"|");
        h.update(bucket.0.to_le_bytes());
        h.update(bucket.1.to_le_bytes());
        h.update(bucket.2.to_le_bytes());
        h.update(b"|");
        h.update(driver_rev.as_bytes());
        let out = h.finalize();
        let mut key = [0u8; 32];
        key.copy_from_slice(&out);
        key
    }

    pub fn supports_shape(&self, m: u32, n: u32, k: u32) -> bool {
        self.shape_buckets.contains(&(m, n, k))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpCost {
    pub exec_us: f64,
    pub dma_us: f64,
    pub energy_mj: f64,
    pub mem_bw_bytes_per_sec: f64,
}

impl OpCost {
    pub fn total_us(&self) -> f64 {
        self.exec_us + self.dma_us
    }
}

/// Split-submit subgraph interface preventing `start -> wait -> start -> wait` slice serialization.
pub trait CompiledSubgraph: Send + Sync {
    fn contract(&self) -> &SubgraphContract;

    fn supports_shape(&self, m: u32, n: u32, k: u32) -> bool {
        self.contract().supports_shape(m, n, k)
    }

    fn submit(
        &self,
        inputs: &[Lease],
        outputs: &[Lease],
        scratch: &Lease,
        q: &mut dyn Queue,
    ) -> Result<FenceToken, HalError>;

    fn estimated_cost(&self, batch: u32, seq_len: u32, contention_factor: f64) -> OpCost;
}

/// Pre-compiled NPU subgraph cache. Hot lookups NEVER trigger synchronous compilation.
#[derive(Default)]
pub struct SubgraphRegistry {
    by_key: HashMap<[u8; 32], Arc<dyn CompiledSubgraph>>,
}

impl SubgraphRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, subgraph: Arc<dyn CompiledSubgraph>) {
        self.by_key
            .insert(subgraph.contract().compile_cache_key, subgraph);
    }

    /// Look up a cached subgraph matching `(key, m, n, k)`.
    ///
    /// Returns [`HalError::CompileCacheMiss`] or [`HalError::SubgraphBucketMiss`] immediately
    /// so the caller routes to GPU/CPU instead of blocking inference on compilation.
    pub fn lookup_hot(
        &self,
        cache_key: &[u8; 32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Arc<dyn CompiledSubgraph>, HalError> {
        let Some(sg) = self.by_key.get(cache_key) else {
            return Err(HalError::CompileCacheMiss);
        };
        if !sg.supports_shape(m, n, k) {
            return Err(HalError::SubgraphBucketMiss { m, n, k });
        }
        Ok(Arc::clone(sg))
    }
}
