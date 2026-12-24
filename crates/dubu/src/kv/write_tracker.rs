use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::Arc;

use crate::core::PrefetchHandle;

use crate::kv::{KvError, LruIndex, Result};

pub(crate) struct InflightWrite {
    pub slot: usize,
    pub payload: Arc<Vec<u8>>,
    pub handle: PrefetchHandle<std::io::Result<()>>,
}

pub(crate) struct AsyncWriteTracker<K> {
    inflight_writes: HashMap<K, InflightWrite>,
    inflight_order: VecDeque<K>,
    slot_writers: HashMap<usize, PrefetchHandle<std::io::Result<()>>>,
    max_inflight_writes: usize,
}

fn rollback_failed_write<K: Eq + Hash + Copy>(
    key: K,
    slot: usize,
    map: &mut HashMap<K, usize>,
    lru: &mut LruIndex<K>,
    free_slots: &mut Vec<usize>,
) {
    if map.get(&key) == Some(&slot) {
        map.remove(&key);
        lru.remove(key);
        free_slots.push(slot);
    }
}

impl<K: Eq + Hash + Copy> AsyncWriteTracker<K> {
    pub(crate) fn new(max_inflight_writes: usize) -> Self {
        Self {
            inflight_writes: HashMap::new(),
            inflight_order: VecDeque::new(),
            slot_writers: HashMap::new(),
            max_inflight_writes: max_inflight_writes.max(1),
        }
    }

    pub(crate) fn active_count(&self) -> usize {
        self.inflight_writes
            .values()
            .filter(|iw| !iw.handle.is_ready())
            .count()
    }

    pub(crate) fn get_payload(&self, key: &K) -> Option<Arc<Vec<u8>>> {
        self.inflight_writes
            .get(key)
            .map(|iw| Arc::clone(&iw.payload))
    }

    pub(crate) fn reap_completed(
        &mut self,
        map: &mut HashMap<K, usize>,
        lru: &mut LruIndex<K>,
        free_slots: &mut Vec<usize>,
    ) -> Result<()> {
        let mut first_err: Option<KvError> = None;

        let ready_slots: Vec<(usize, std::io::Result<()>)> = self
            .slot_writers
            .iter()
            .filter_map(|(&slot, h)| h.try_take().map(|res| (slot, res)))
            .collect();
        for (slot, res) in ready_slots {
            self.slot_writers.remove(&slot);
            if let Err(e) = res
                && first_err.is_none()
            {
                first_err = Some(KvError::SpillIo(e.to_string()));
            }
        }

        let ready_keys: Vec<(K, std::io::Result<()>)> = self
            .inflight_writes
            .iter()
            .filter_map(|(&k, iw)| iw.handle.try_take().map(|res| (k, res)))
            .collect();
        if !ready_keys.is_empty() {
            for (k, res) in ready_keys {
                if let Some(iw) = self.inflight_writes.remove(&k)
                    && let Err(e) = res
                {
                    rollback_failed_write(k, iw.slot, map, lru, free_slots);
                    if first_err.is_none() {
                        first_err = Some(KvError::SpillIo(e.to_string()));
                    }
                }
            }
            let inflight = &self.inflight_writes;
            self.inflight_order.retain(|k| inflight.contains_key(k));
        }

        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub(crate) fn wait_slot_idle(
        &mut self,
        slot: usize,
        map: &mut HashMap<K, usize>,
        lru: &mut LruIndex<K>,
        free_slots: &mut Vec<usize>,
    ) -> Result<()> {
        if let Some(handle) = self.slot_writers.remove(&slot) {
            handle.wait().map_err(|e| KvError::SpillIo(e.to_string()))?;
        }
        let matching = self
            .inflight_writes
            .iter()
            .find(|(_, iw)| iw.slot == slot)
            .map(|(&k, _)| k);
        if let Some(k) = matching
            && let Some(iw) = self.inflight_writes.remove(&k)
        {
            self.inflight_order.retain(|&x| x != k);
            if let Err(e) = iw.handle.wait() {
                rollback_failed_write(k, iw.slot, map, lru, free_slots);
                return Err(KvError::SpillIo(e.to_string()));
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        map: &mut HashMap<K, usize>,
        lru: &mut LruIndex<K>,
        free_slots: &mut Vec<usize>,
    ) -> Result<()> {
        self.reap_completed(map, lru, free_slots)?;
        while self.inflight_writes.len() >= self.max_inflight_writes {
            let mut drained_one = false;
            while let Some(key) = self.inflight_order.pop_front() {
                if let Some(iw) = self.inflight_writes.remove(&key) {
                    if let Err(e) = iw.handle.wait() {
                        rollback_failed_write(key, iw.slot, map, lru, free_slots);
                        return Err(KvError::SpillIo(e.to_string()));
                    }
                    drained_one = true;
                    break;
                }
            }
            if !drained_one {
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn flush(
        &mut self,
        map: &mut HashMap<K, usize>,
        lru: &mut LruIndex<K>,
        free_slots: &mut Vec<usize>,
    ) -> Result<()> {
        let mut first_err: Option<KvError> = None;
        for (_, handle) in self.slot_writers.drain() {
            if let Err(e) = handle.wait()
                && first_err.is_none()
            {
                first_err = Some(KvError::SpillIo(e.to_string()));
            }
        }
        self.inflight_order.clear();
        for (key, iw) in self.inflight_writes.drain() {
            if let Err(e) = iw.handle.wait() {
                rollback_failed_write(key, iw.slot, map, lru, free_slots);
                if first_err.is_none() {
                    first_err = Some(KvError::SpillIo(e.to_string()));
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub(crate) fn cancel_key_and_wait(&mut self, key: &K) {
        if let Some(old) = self.inflight_writes.remove(key) {
            self.inflight_order.retain(|k| k != key);
            let _ = old.handle.wait();
        }
    }

    pub(crate) fn record_write(
        &mut self,
        key: K,
        slot: usize,
        payload: Arc<Vec<u8>>,
        handle: PrefetchHandle<std::io::Result<()>>,
    ) {
        self.inflight_writes.insert(
            key,
            InflightWrite {
                slot,
                payload,
                handle,
            },
        );
        self.inflight_order.push_back(key);
    }

    pub(crate) fn take_inflight_for_read(&mut self, key: &K) -> Option<(usize, Arc<Vec<u8>>)> {
        let iw = self.inflight_writes.remove(key)?;
        self.inflight_order.retain(|k| k != key);
        if let Some(prev) = self.slot_writers.insert(iw.slot, iw.handle) {
            let _ = prev.wait();
        }
        Some((iw.slot, iw.payload))
    }

    pub(crate) fn wait_slot_writer(&mut self, slot: usize) -> Result<()> {
        if let Some(handle) = self.slot_writers.remove(&slot) {
            handle.wait().map_err(|e| KvError::SpillIo(e.to_string()))?;
        }
        Ok(())
    }
}
