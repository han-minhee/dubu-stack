//! Pluggable N-tier block channel cascade (`RamLruChannel`, `DirectBlockChannel`, custom registry)
//! with Gandalf daily NVMe write-endurance guarding.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use super::config::{SpillAccessPath, SpillTierConfig, SpillTierKind};
use crate::core::dtype::{CoreError, Result, align_up};
use crate::core::ssd::{BlockIoEngine, BlockReadOp, DirectBlockFile, KV_BLOCK_ALIGN_BYTES};

static CHANNEL_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Metadata identifying a live [`TierBlockChannel`] instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierChannelInfo {
    pub tier_id: String,
    pub kind: SpillTierKind,
    pub access: SpillAccessPath,
    pub capacity_bytes: u64,
    pub is_volatile: bool,
}

/// Per-tier runtime I/O, residency, and TBW-guard statistics.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierChannelStats {
    pub tier_id: String,
    pub kind: SpillTierKind,
    pub hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub tbw_suppressed_puts: u64,
    pub stored_blocks: usize,
    pub used_bytes: u64,
    pub capacity_bytes: u64,
    pub direct_io_active: bool,
}

/// Promotion behavior when a lookup hits a lower tier in a [`TieredBlockCascade`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PromotionPolicy {
    None,
    #[default]
    PromoteOneLevel,
    PromoteToTop,
}

/// Uniform block-storage channel interface implemented by RAM, NVMe/SATA SSD, and custom tiers.
pub trait TierBlockChannel: Send + Sync {
    fn info(&self) -> TierChannelInfo;
    fn contains(&self, key: u64) -> bool;
    fn get(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>>;

    fn get_batch(&self, keys: &[u64]) -> Result<Vec<Option<Arc<Vec<u8>>>>> {
        keys.iter().map(|&k| self.get(k)).collect()
    }

    /// Insert `(key, payload)`, returning any evicted `(victim_key, victim_payload)` for cascading.
    fn put(&self, key: u64, payload: Arc<Vec<u8>>) -> Result<Option<(u64, Arc<Vec<u8>>)>>;

    fn remove(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>>;

    fn flush(&self) -> Result<()> {
        Ok(())
    }

    fn stats(&self) -> TierChannelStats;
}

#[derive(Default)]
struct LruMap {
    seq: u64,
    gen_map: HashMap<u64, u64>,
    queue: VecDeque<(u64, u64)>,
}

impl LruMap {
    fn touch(&mut self, key: u64) {
        self.seq = self.seq.wrapping_add(1);
        self.gen_map.insert(key, self.seq);
        self.queue.push_back((key, self.seq));
        if self.queue.len() > self.gen_map.len().saturating_mul(4).saturating_add(256) {
            let gm = &self.gen_map;
            self.queue.retain(|(k, g)| gm.get(k) == Some(g));
        }
    }

    fn remove(&mut self, key: u64) {
        self.gen_map.remove(&key);
    }

    fn pop_oldest_present(&mut self, mut is_present: impl FnMut(u64) -> bool) -> Option<u64> {
        while let Some((k, g)) = self.queue.pop_front() {
            if self.gen_map.get(&k) != Some(&g) {
                continue;
            }
            if is_present(k) {
                self.gen_map.remove(&k);
                return Some(k);
            }
        }
        None
    }
}

struct RamLruInner {
    entries: HashMap<u64, Arc<Vec<u8>>>,
    lru: LruMap,
    used_bytes: u64,
    hits: u64,
    misses: u64,
    puts: u64,
    evictions: u64,
    bytes_read: u64,
    bytes_written: u64,
}

/// Bounded in-memory LRU channel for volatile tiers (e.g. slow-RAM spill cache).
pub struct RamLruChannel {
    info: TierChannelInfo,
    inner: Mutex<RamLruInner>,
}

impl RamLruChannel {
    pub fn new(tier: &SpillTierConfig, capacity_bytes: u64) -> Self {
        Self {
            info: TierChannelInfo {
                tier_id: tier.id.clone(),
                kind: tier.kind,
                access: tier.effective_access(),
                capacity_bytes,
                is_volatile: true,
            },
            inner: Mutex::new(RamLruInner {
                entries: HashMap::new(),
                lru: LruMap::default(),
                used_bytes: 0,
                hits: 0,
                misses: 0,
                puts: 0,
                evictions: 0,
                bytes_read: 0,
                bytes_written: 0,
            }),
        }
    }
}

impl TierBlockChannel for RamLruChannel {
    fn info(&self) -> TierChannelInfo {
        self.info.clone()
    }

    fn contains(&self, key: u64) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .contains_key(&key)
    }

    fn get(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>> {
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(val) = st.entries.get(&key).cloned() {
            st.lru.touch(key);
            st.hits += 1;
            st.bytes_read = st.bytes_read.saturating_add(val.len() as u64);
            Ok(Some(val))
        } else {
            st.misses += 1;
            Ok(None)
        }
    }

    fn put(&self, key: u64, payload: Arc<Vec<u8>>) -> Result<Option<(u64, Arc<Vec<u8>>)>> {
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let new_len = payload.len() as u64;
        if self.info.capacity_bytes == 0 || new_len > self.info.capacity_bytes {
            return Ok(Some((key, payload)));
        }
        if let Some(prev) = st.entries.remove(&key) {
            st.used_bytes = st.used_bytes.saturating_sub(prev.len() as u64);
            st.lru.remove(key);
        }
        let mut evicted = None;
        while st.used_bytes.saturating_add(new_len) > self.info.capacity_bytes {
            let victim_key = {
                let inner = &mut *st;
                let entries = &inner.entries;
                inner.lru.pop_oldest_present(|k| entries.contains_key(&k))
            };
            let Some(victim_key) = victim_key else {
                break;
            };
            if let Some(victim_val) = st.entries.remove(&victim_key) {
                st.used_bytes = st.used_bytes.saturating_sub(victim_val.len() as u64);
                st.evictions += 1;
                evicted = Some((victim_key, victim_val));
            }
        }
        st.used_bytes = st.used_bytes.saturating_add(new_len);
        st.bytes_written = st.bytes_written.saturating_add(new_len);
        st.puts += 1;
        st.entries.insert(key, payload);
        st.lru.touch(key);
        Ok(evicted)
    }

    fn remove(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>> {
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.lru.remove(key);
        if let Some(val) = st.entries.remove(&key) {
            st.used_bytes = st.used_bytes.saturating_sub(val.len() as u64);
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }

    fn stats(&self) -> TierChannelStats {
        let st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        TierChannelStats {
            tier_id: self.info.tier_id.clone(),
            kind: self.info.kind,
            hits: st.hits,
            misses: st.misses,
            puts: st.puts,
            evictions: st.evictions,
            bytes_read: st.bytes_read,
            bytes_written: st.bytes_written,
            tbw_suppressed_puts: 0,
            stored_blocks: st.entries.len(),
            used_bytes: st.used_bytes,
            capacity_bytes: self.info.capacity_bytes,
            direct_io_active: false,
        }
    }
}

struct BlockChannelInner {
    map: HashMap<u64, (usize, usize)>, // key -> (slot, actual_len)
    lru: LruMap,
    next_slot: usize,
    free_slots: Vec<usize>,
    hits: u64,
    misses: u64,
    puts: u64,
    evictions: u64,
    bytes_read: u64,
    bytes_written: u64,
    tbw_suppressed_puts: u64,
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// 4 KiB-aligned disk block channel backed by [`DirectBlockFile`] and [`BlockIoEngine`],
/// enforcing an optional daily TBW endurance budget.
pub struct DirectBlockChannel {
    info: TierChannelInfo,
    file: Arc<DirectBlockFile>,
    engine: BlockIoEngine,
    slot_bytes: usize,
    max_slots: usize,
    daily_tbw_budget_bytes: Option<u64>,
    inner: Mutex<BlockChannelInner>,
    // Declared last so `file` closes before unlinking on Windows.
    _guard: TempFileGuard,
}

impl DirectBlockChannel {
    pub fn create_in_dir(
        tier: &SpillTierConfig,
        record_bytes: usize,
        file_prefix: &str,
    ) -> Result<Self> {
        let dir = tier.path.as_ref().ok_or_else(|| {
            CoreError::CacheError(format!(
                "tier '{}' ({}) requires a configured path for block I/O",
                tier.id,
                tier.kind.as_str()
            ))
        })?;
        std::fs::create_dir_all(dir).map_err(|e| {
            CoreError::CacheError(format!(
                "create tier '{}' directory {}: {e}",
                tier.id,
                dir.display()
            ))
        })?;
        let seq = CHANNEL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let safe_id: String = tier
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = dir.join(format!(
            "{file_prefix}-{safe_id}-{}-{seq}.bin",
            std::process::id()
        ));
        let access = tier.effective_access();
        let use_direct_io = match access {
            SpillAccessPath::DirectBlockIo => tier.direct_io.unwrap_or(true),
            SpillAccessPath::BufferedFileIo => false,
            other => {
                return Err(CoreError::CacheError(format!(
                    "tier '{}' access path '{}' is not valid for DirectBlockChannel",
                    tier.id,
                    other.as_str()
                )));
            }
        };
        let file = Arc::new(
            DirectBlockFile::create_new(&path, use_direct_io).map_err(|e| {
                CoreError::CacheError(format!(
                    "open tier '{}' block file {}: {e}",
                    tier.id,
                    path.display()
                ))
            })?,
        );
        let io_threads = tier.io_threads.unwrap_or(4).clamp(1, 16);
        let engine = BlockIoEngine::new(io_threads, 1);
        let slot_bytes = align_up(record_bytes.max(1), KV_BLOCK_ALIGN_BYTES);
        let capacity_bytes = tier.effective_capacity_bytes();
        let max_slots = (capacity_bytes as usize) / slot_bytes;
        Ok(Self {
            info: TierChannelInfo {
                tier_id: tier.id.clone(),
                kind: tier.kind,
                access,
                capacity_bytes: (max_slots as u64).saturating_mul(slot_bytes as u64),
                is_volatile: false,
            },
            file,
            engine,
            slot_bytes,
            max_slots,
            daily_tbw_budget_bytes: tier.effective_tbw_budget_bytes(),
            inner: Mutex::new(BlockChannelInner {
                map: HashMap::new(),
                lru: LruMap::default(),
                next_slot: 0,
                free_slots: Vec::new(),
                hits: 0,
                misses: 0,
                puts: 0,
                evictions: 0,
                bytes_read: 0,
                bytes_written: 0,
                tbw_suppressed_puts: 0,
            }),
            _guard: TempFileGuard(path),
        })
    }
}

impl TierBlockChannel for DirectBlockChannel {
    fn info(&self) -> TierChannelInfo {
        self.info.clone()
    }

    fn contains(&self, key: u64) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map
            .contains_key(&key)
    }

    fn get(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>> {
        let loc = {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&(slot, len)) = st.map.get(&key) {
                st.lru.touch(key);
                Some((slot, len))
            } else {
                st.misses += 1;
                None
            }
        };
        let Some((slot, len)) = loc else {
            return Ok(None);
        };
        let mut buf = vec![0u8; len];
        let offset = (slot as u64).saturating_mul(self.slot_bytes as u64);
        self.file.read_block_at(offset, &mut buf).map_err(|e| {
            CoreError::CacheError(format!("read tier '{}': {e}", self.info.tier_id))
        })?;
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.hits += 1;
        st.bytes_read = st.bytes_read.saturating_add(len as u64);
        Ok(Some(Arc::new(buf)))
    }

    fn get_batch(&self, keys: &[u64]) -> Result<Vec<Option<Arc<Vec<u8>>>>> {
        let mut ops = Vec::new();
        let mut op_positions = Vec::new();
        let mut results: Vec<Option<Arc<Vec<u8>>>> = vec![None; keys.len()];
        {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (idx, &key) in keys.iter().enumerate() {
                if let Some(&(slot, len)) = st.map.get(&key) {
                    st.lru.touch(key);
                    ops.push(BlockReadOp {
                        offset: (slot as u64).saturating_mul(self.slot_bytes as u64),
                        byte_len: len,
                    });
                    op_positions.push(idx);
                } else {
                    st.misses += 1;
                }
            }
        }
        if ops.is_empty() {
            return Ok(results);
        }
        let batch = self.engine.submit_reads(&self.file, &ops);
        let payloads = batch.finish();
        let mut hits = 0u64;
        let mut bytes_read = 0u64;
        for (pos, res) in op_positions.into_iter().zip(payloads) {
            let bytes = res.map_err(|e| {
                CoreError::CacheError(format!("batch read tier '{}': {e}", self.info.tier_id))
            })?;
            bytes_read = bytes_read.saturating_add(bytes.len() as u64);
            hits += 1;
            results[pos] = Some(Arc::new(bytes));
        }
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.hits += hits;
        st.bytes_read = st.bytes_read.saturating_add(bytes_read);
        Ok(results)
    }

    fn put(&self, key: u64, payload: Arc<Vec<u8>>) -> Result<Option<(u64, Arc<Vec<u8>>)>> {
        if self.max_slots == 0 || payload.len() > self.slot_bytes {
            return Ok(Some((key, payload)));
        }
        let payload_len = payload.len() as u64;
        let (slot, victim_meta) = {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(budget) = self.daily_tbw_budget_bytes
                && st.bytes_written.saturating_add(payload_len) > budget
            {
                st.tbw_suppressed_puts += 1;
                return Ok(None);
            }
            if let Some(&(existing, _)) = st.map.get(&key) {
                (existing, None)
            } else if let Some(s) = st.free_slots.pop() {
                (s, None)
            } else if st.next_slot < self.max_slots {
                let s = st.next_slot;
                st.next_slot += 1;
                (s, None)
            } else {
                let old_key = {
                    let inner = &mut *st;
                    let map = &inner.map;
                    inner.lru.pop_oldest_present(|k| map.contains_key(&k))
                };
                let Some(old_key) = old_key else {
                    return Ok(Some((key, payload)));
                };
                let (old_slot, old_len) = st.map.remove(&old_key).expect("present in map");
                (old_slot, Some((old_key, old_len)))
            }
        };

        let offset = (slot as u64).saturating_mul(self.slot_bytes as u64);
        let evicted = if let Some((old_key, old_len)) = victim_meta {
            let mut old_buf = vec![0u8; old_len];
            self.file.read_block_at(offset, &mut old_buf).map_err(|e| {
                CoreError::CacheError(format!(
                    "read evicted victim from tier '{}': {e}",
                    self.info.tier_id
                ))
            })?;
            Some((old_key, Arc::new(old_buf)))
        } else {
            None
        };

        self.file.write_block_at(offset, &payload).map_err(|e| {
            CoreError::CacheError(format!("write tier '{}': {e}", self.info.tier_id))
        })?;

        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.map.insert(key, (slot, payload.len()));
        st.lru.touch(key);
        st.puts += 1;
        st.bytes_written = st.bytes_written.saturating_add(payload_len);
        if evicted.is_some() {
            st.evictions += 1;
        }
        Ok(evicted)
    }

    fn remove(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>> {
        let loc = {
            let mut st = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.lru.remove(key);
            st.map.remove(&key).map(|(slot, len)| {
                st.free_slots.push(slot);
                (slot, len)
            })
        };
        let Some((slot, len)) = loc else {
            return Ok(None);
        };
        let mut buf = vec![0u8; len];
        let offset = (slot as u64).saturating_mul(self.slot_bytes as u64);
        self.file.read_block_at(offset, &mut buf).map_err(|e| {
            CoreError::CacheError(format!("remove/read tier '{}': {e}", self.info.tier_id))
        })?;
        Ok(Some(Arc::new(buf)))
    }

    fn stats(&self) -> TierChannelStats {
        let st = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let used_bytes = (st.map.len() as u64).saturating_mul(self.slot_bytes as u64);
        TierChannelStats {
            tier_id: self.info.tier_id.clone(),
            kind: self.info.kind,
            hits: st.hits,
            misses: st.misses,
            puts: st.puts,
            evictions: st.evictions,
            bytes_read: st.bytes_read,
            bytes_written: st.bytes_written,
            tbw_suppressed_puts: st.tbw_suppressed_puts,
            stored_blocks: st.map.len(),
            used_bytes,
            capacity_bytes: self.info.capacity_bytes,
            direct_io_active: self.file.is_direct_io(),
        }
    }
}

/// Factory closure creating a concrete [`TierBlockChannel`] for a configured spill tier.
pub type TierChannelBuilder =
    Arc<dyn Fn(&SpillTierConfig, usize, &str) -> Result<Box<dyn TierBlockChannel>> + Send + Sync>;

/// Pluggable factory registry mapping tier IDs and kinds to runtime block channel backends.
#[derive(Default, Clone)]
pub struct TierChannelRegistry {
    by_id: HashMap<String, TierChannelBuilder>,
    by_kind: HashMap<SpillTierKind, TierChannelBuilder>,
}

impl TierChannelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_id(&mut self, id: impl Into<String>, builder: TierChannelBuilder) {
        self.by_id.insert(id.into(), builder);
    }

    pub fn register_kind(&mut self, kind: SpillTierKind, builder: TierChannelBuilder) {
        self.by_kind.insert(kind, builder);
    }

    pub fn has_override(&self, tier: &SpillTierConfig) -> bool {
        self.by_id.contains_key(&tier.id) || self.by_kind.contains_key(&tier.kind)
    }

    pub fn open_channel(
        &self,
        tier: &SpillTierConfig,
        record_bytes: usize,
        file_prefix: &str,
    ) -> Result<Box<dyn TierBlockChannel>> {
        if let Some(builder) = self.by_id.get(&tier.id) {
            return builder(tier, record_bytes, file_prefix);
        }
        if let Some(builder) = self.by_kind.get(&tier.kind) {
            return builder(tier, record_bytes, file_prefix);
        }
        let access = tier.effective_access();
        if !access.is_implemented() {
            return Err(CoreError::CacheError(format!(
                "tier '{}' ({}) uses unimplemented access path",
                tier.id,
                tier.kind.as_str()
            )));
        }
        if tier.kind.is_volatile() {
            return Ok(Box::new(RamLruChannel::new(
                tier,
                tier.effective_capacity_bytes(),
            )));
        }
        match access {
            SpillAccessPath::DirectBlockIo | SpillAccessPath::BufferedFileIo => Ok(Box::new(
                DirectBlockChannel::create_in_dir(tier, record_bytes, file_prefix)?,
            )),
            other => Err(CoreError::CacheError(format!(
                "tier '{}' ({}) access path '{}' is not supported for block spill channels",
                tier.id,
                tier.kind.as_str(),
                other.as_str()
            ))),
        }
    }

    /// Open every enabled tier with an implemented backend (or registered override) as a cascade.
    pub fn open_cascade(
        &self,
        tiers: &[&SpillTierConfig],
        record_bytes: usize,
        file_prefix: &str,
        promotion: PromotionPolicy,
    ) -> Result<TieredBlockCascade> {
        let mut channels = Vec::new();
        for &tier in tiers {
            if !tier.is_enabled() {
                continue;
            }
            if !tier.effective_access().is_implemented() && !self.has_override(tier) {
                continue;
            }
            channels.push(self.open_channel(tier, record_bytes, file_prefix)?);
        }
        Ok(TieredBlockCascade::new(channels, promotion))
    }
}

/// Ordered N-tier block cache cascade supporting eviction demotion and optional hit promotion.
pub struct TieredBlockCascade {
    channels: Vec<Box<dyn TierBlockChannel>>,
    promotion: PromotionPolicy,
}

impl TieredBlockCascade {
    pub fn new(channels: Vec<Box<dyn TierBlockChannel>>, promotion: PromotionPolicy) -> Self {
        Self {
            channels,
            promotion,
        }
    }

    pub fn len(&self) -> usize {
        self.channels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    pub fn infos(&self) -> Vec<TierChannelInfo> {
        self.channels.iter().map(|c| c.info()).collect()
    }

    pub fn stats(&self) -> Vec<TierChannelStats> {
        self.channels.iter().map(|c| c.stats()).collect()
    }

    pub fn contains(&self, key: u64) -> bool {
        self.channels.iter().any(|c| c.contains(key))
    }

    pub fn put(&self, key: u64, payload: Arc<Vec<u8>>) -> Result<()> {
        if self.channels.is_empty() {
            return Ok(());
        }
        for ch in &self.channels {
            if ch.contains(key) {
                let _ = ch.remove(key)?;
            }
        }
        self.insert_cascading(0, key, payload)
    }

    fn insert_cascading(&self, start_tier: usize, key: u64, payload: Arc<Vec<u8>>) -> Result<()> {
        let mut cur = Some((key, payload));
        for ch in self.channels.iter().skip(start_tier) {
            let Some((k, v)) = cur.take() else {
                break;
            };
            cur = ch.put(k, v)?;
        }
        Ok(())
    }

    pub fn get(&self, key: u64) -> Result<Option<(usize, Arc<Vec<u8>>)>> {
        for (idx, ch) in self.channels.iter().enumerate() {
            if let Some(payload) = ch.get(key)? {
                if idx > 0 {
                    match self.promotion {
                        PromotionPolicy::None => {}
                        PromotionPolicy::PromoteOneLevel => {
                            let _ = ch.remove(key)?;
                            self.insert_cascading(idx - 1, key, Arc::clone(&payload))?;
                        }
                        PromotionPolicy::PromoteToTop => {
                            let _ = ch.remove(key)?;
                            self.insert_cascading(0, key, Arc::clone(&payload))?;
                        }
                    }
                }
                return Ok(Some((idx, payload)));
            }
        }
        Ok(None)
    }

    pub fn remove(&self, key: u64) -> Result<Option<Arc<Vec<u8>>>> {
        for ch in &self.channels {
            if let Some(val) = ch.remove(key)? {
                return Ok(Some(val));
            }
        }
        Ok(None)
    }

    pub fn flush(&self) -> Result<()> {
        for ch in &self.channels {
            ch.flush()?;
        }
        Ok(())
    }
}
