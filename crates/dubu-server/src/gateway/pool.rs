use crate::{auth, compact::epoch_secs, media::MediaService};
use anyhow::{Result, ensure};
use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

const PREFIX_CHUNK_BYTES: usize = 64;
const MAX_PREFIX_BLOCKS_PER_MODEL: usize = 2048;
const MAX_STICKY_RESPONSES: usize = 2048;
const DEFAULT_LOAD_PENALTY_BETA: f64 = 0.30;
const DEFAULT_KV_PRESSURE_GAMMA: f64 = 0.45;
const DEFAULT_QUEUE_PRESSURE_DELTA: f64 = 0.25;
const KV_SATURATION_THRESHOLD: f64 = 0.92;
const KV_SATURATION_PENALTY: f64 = 1.50;
const CIRCUIT_FAILURE_THRESHOLD: u32 = 2;
const MAX_BACKOFF_EXP_SHIFT: u32 = 4;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    url: String,
    models: Vec<String>,
    max_in_flight: usize,
    key_file: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BreakerState {
    Closed,
    Open { until: Instant },
    HalfOpen,
}

pub(super) struct Node {
    pub(super) origin: String,
    pub(super) key: Option<String>,
    pub(super) slots: Arc<Semaphore>,
    pub(super) limit: usize,
    pub(super) missing: Mutex<BTreeMap<String, Instant>>,
    pub(super) breaker: Mutex<(BreakerState, u32)>,
    pub(super) consecutive_opens: AtomicU32,
    pub(super) half_open_probe_active: AtomicBool,
    pub(super) requests: AtomicUsize,
    pub(super) failures: AtomicUsize,
    pub(super) prefix_hits: AtomicU64,
    pub(super) prefix_queries: AtomicU64,
    pub(super) remote_kv_usage_ppm: AtomicU64,
    pub(super) remote_queue_depth: AtomicU64,
    pub(super) remote_running: AtomicU64,
}

/// Releases the single half-open probe slot if the request ends before `record_success`/`record_failure`.
pub(super) struct HalfOpenProbeGuard {
    node: Arc<Node>,
    armed: bool,
}

impl Drop for HalfOpenProbeGuard {
    fn drop(&mut self) {
        if self.armed {
            self.node
                .half_open_probe_active
                .store(false, Ordering::Release);
        }
    }
}

impl Node {
    pub(super) fn is_open(&self) -> bool {
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        match guard.0 {
            BreakerState::Open { until } if Instant::now() < until => true,
            BreakerState::Open { .. } => {
                // Cooldown elapsed: allow one half-open probe request.
                guard.0 = BreakerState::HalfOpen;
                self.half_open_probe_active.store(false, Ordering::Release);
                false
            }
            BreakerState::Closed | BreakerState::HalfOpen => false,
        }
    }

    pub(super) fn breaker_state_code(&self) -> u8 {
        let _ = self.is_open();
        let guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        match guard.0 {
            BreakerState::Closed => 0,
            BreakerState::HalfOpen => 1,
            BreakerState::Open { .. } => 2,
        }
    }

    pub(super) fn cooling(&self) -> bool {
        self.is_open()
    }

    pub(super) fn kv_usage_ratio(&self) -> f64 {
        (self
            .remote_kv_usage_ppm
            .load(Ordering::Relaxed)
            .min(1_000_000) as f64)
            / 1_000_000.0
    }

    pub(super) fn eligible(&self, id: &str) -> bool {
        !self.is_open()
            && self
                .missing
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(id)
                .is_none_or(|until| *until <= Instant::now())
    }

    /// Admit a request against the circuit breaker. In `HalfOpen` state, only a single
    /// probe is admitted at a time so recovering replicas are not stampeded.
    pub(super) fn try_admit(self: &Arc<Self>, model_id: &str) -> Option<HalfOpenProbeGuard> {
        if !self.eligible(model_id) {
            return None;
        }
        let is_half_open = {
            let guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
            matches!(guard.0, BreakerState::HalfOpen)
        };
        if is_half_open {
            if self
                .half_open_probe_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return None;
            }
            return Some(HalfOpenProbeGuard {
                node: Arc::clone(self),
                armed: true,
            });
        }
        Some(HalfOpenProbeGuard {
            node: Arc::clone(self),
            armed: false,
        })
    }

    pub(super) fn record_success(&self) {
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = BreakerState::Closed;
        guard.1 = 0;
        self.consecutive_opens.store(0, Ordering::Relaxed);
        self.half_open_probe_active.store(false, Ordering::Release);
    }

    pub(super) fn record_failure(&self, seconds: u64, force_open: bool) {
        self.record_failure_with_hint(seconds, force_open, false);
    }

    pub(super) fn record_failure_with_hint(
        &self,
        seconds: u64,
        force_open: bool,
        explicit_retry_after: bool,
    ) {
        self.failures.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        let consec = guard.1.saturating_add(1);
        guard.1 = consec;
        let was_half_open = matches!(guard.0, BreakerState::HalfOpen);
        if force_open || was_half_open || consec >= CIRCUIT_FAILURE_THRESHOLD {
            let opens = self
                .consecutive_opens
                .fetch_add(1, Ordering::Relaxed)
                .saturating_add(1);
            let effective_secs = if explicit_retry_after {
                seconds
            } else {
                let shift = opens.saturating_sub(1).min(MAX_BACKOFF_EXP_SHIFT);
                seconds.saturating_mul(1u64 << shift)
            }
            .clamp(1, 3600);
            let until = Instant::now() + Duration::from_secs(effective_secs);
            let next_until = match guard.0 {
                BreakerState::Open { until: prev } => prev.max(until),
                _ => until,
            };
            guard.0 = BreakerState::Open { until: next_until };
            self.half_open_probe_active.store(false, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(super) fn backoff(&self, seconds: u64) {
        self.record_failure_with_hint(seconds, true, true);
    }

    async fn scrape_telemetry(&self, client: &reqwest::Client) {
        let mut req = client
            .get(format!("{}/metrics?format=json", self.origin))
            .timeout(Duration::from_secs(1));
        if let Some(key) = &self.key {
            req = req.bearer_auth(key);
        }
        let Ok(resp) = req.send().await else {
            return;
        };
        if !resp.status().is_success() {
            return;
        }
        let Ok(v) = resp.json::<Value>().await else {
            return;
        };
        let Some(models) = v.get("models").and_then(Value::as_array) else {
            return;
        };
        let mut max_kv_ratio = 0.0f64;
        let mut total_waiting = 0u64;
        let mut total_running = 0u64;
        for m in models {
            let kv_ratio = m
                .get("kv_usage_ratio")
                .and_then(Value::as_f64)
                .or_else(|| {
                    let used = m.get("kv_used_blocks").and_then(Value::as_u64)?;
                    let max = m.get("kv_max_blocks").and_then(Value::as_u64)?;
                    (max > 0).then_some(used as f64 / max as f64)
                })
                .unwrap_or(0.0);
            if kv_ratio.is_finite() && kv_ratio > max_kv_ratio {
                max_kv_ratio = kv_ratio;
            }
            if let Some(b) = m.get("batcher") {
                total_waiting = total_waiting.saturating_add(
                    b.get("queued_requests")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                );
                total_running = total_running
                    .saturating_add(b.get("active_slots").and_then(Value::as_u64).unwrap_or(0));
            }
        }
        let ppm = (max_kv_ratio.clamp(0.0, 1.0) * 1_000_000.0).round() as u64;
        self.remote_kv_usage_ppm.store(ppm, Ordering::Relaxed);
        self.remote_queue_depth
            .store(total_waiting, Ordering::Relaxed);
        self.remote_running.store(total_running, Ordering::Relaxed);
    }

    async fn probe(&self, client: &reqwest::Client) -> Option<BTreeSet<String>> {
        let mut req = client
            .get(format!("{}/v1/models", self.origin))
            .header("x-dubu-discovery", "1")
            .timeout(Duration::from_secs(3));
        if let Some(key) = &self.key {
            req = req.bearer_auth(key);
        }
        if let Ok(response) = req.send().await {
            // An inference-only endpoint can omit discovery. Report unknown
            // readiness without disabling an otherwise usable POST route.
            if matches!(
                response.status(),
                StatusCode::NOT_FOUND
                    | StatusCode::METHOD_NOT_ALLOWED
                    | StatusCode::NOT_IMPLEMENTED
            ) {
                return None;
            }
            if response.status().is_success()
                && let Ok(v) = response.json::<Value>().await
                && let Some(data) = v["data"].as_array()
            {
                // Preserve an active open cooldown (e.g. HTTP 429 Retry-After) during model probes.
                if !self.is_open() {
                    self.record_success();
                }
                self.scrape_telemetry(client).await;
                return Some(
                    data.iter()
                        .filter(|m| {
                            m.pointer("/status/failed").and_then(Value::as_bool) != Some(true)
                        })
                        .filter_map(|m| m["id"].as_str().map(str::to_owned))
                        .collect(),
                );
            }
        }
        self.record_failure(3, false);
        None
    }
}

pub(super) fn node_metrics_json(index: usize, node: &Node) -> Value {
    let queries = node.prefix_queries.load(Ordering::Relaxed);
    let hits = node.prefix_hits.load(Ordering::Relaxed);
    let prefix_hit_ratio = if queries > 0 {
        hits as f64 / queries as f64
    } else {
        0.0
    };
    let breaker_state = match node.breaker_state_code() {
        0 => "closed",
        1 => "half_open",
        _ => "open",
    };
    json!({
        "node": index,
        "cooling": node.cooling(),
        "breaker_state": breaker_state,
        "in_flight": node.limit - node.slots.available_permits(),
        "capacity": node.limit,
        "requests": node.requests.load(Ordering::Relaxed),
        "failures": node.failures.load(Ordering::Relaxed),
        "prefix_hits": hits,
        "prefix_queries": queries,
        "prefix_hit_ratio": prefix_hit_ratio,
        "kv_usage_ratio": node.kv_usage_ratio(),
        "remote_queue_depth": node.remote_queue_depth.load(Ordering::Relaxed),
        "remote_running": node.remote_running.load(Ordering::Relaxed),
    })
}

pub(super) struct PrefixTable {
    entries: BTreeMap<(String, u64), Vec<String>>,
    order: VecDeque<(String, u64)>,
    max_entries: usize,
}

impl PrefixTable {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(16),
        }
    }

    fn match_counts(&self, model: &str, blocks: &[u64]) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for &h in blocks {
            if let Some(origins) = self.entries.get(&(model.to_owned(), h)) {
                for origin in origins {
                    *counts.entry(origin.clone()).or_insert(0) += 1;
                }
            }
        }
        counts
    }

    pub(super) fn record(&mut self, model: &str, blocks: &[u64], origin: &str) {
        for &h in blocks {
            let key = (model.to_owned(), h);
            if let Some(origins) = self.entries.get_mut(&key) {
                if !origins.iter().any(|o| o == origin) {
                    origins.push(origin.to_owned());
                    if origins.len() > 8 {
                        origins.remove(0);
                    }
                }
            } else {
                while self.order.len() >= self.max_entries {
                    if let Some(old) = self.order.pop_front() {
                        self.entries.remove(&old);
                    }
                }
                self.order.push_back(key.clone());
                self.entries.insert(key, vec![origin.to_owned()]);
            }
        }
    }
}

pub(super) struct StickyMap {
    map: BTreeMap<String, String>,
    order: VecDeque<String>,
    max_entries: usize,
}

impl StickyMap {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            map: BTreeMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(16),
        }
    }

    pub(super) fn get(&self, id: &str) -> Option<String> {
        self.map.get(id).cloned()
    }

    pub(super) fn insert(&mut self, id: String, origin: String) {
        if !self.map.contains_key(&id) {
            while self.order.len() >= self.max_entries {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
            self.order.push_back(id.clone());
        }
        self.map.insert(id, origin);
    }

    pub(super) fn remove(&mut self, id: &str) {
        self.map.remove(id);
        self.order.retain(|queued| queued != id);
    }
}

pub(crate) fn extract_prefix_block_hashes(body: &Value) -> Vec<u64> {
    let mut canonical = String::new();
    if let Some(pck) = body
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        canonical.push_str("prompt_cache_key:");
        canonical.push_str(pck);
        canonical.push('\n');
    }
    if let Some(sys) = body.get("system") {
        canonical.push_str(&sys.to_string());
        canonical.push('\n');
    }
    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        canonical.push_str(inst);
        canonical.push('\n');
    }
    if let Some(tools) = body.get("tools") {
        canonical.push_str(&tools.to_string());
        canonical.push('\n');
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for m in msgs.iter().take(16) {
            canonical.push_str(m.get("role").and_then(Value::as_str).unwrap_or(""));
            canonical.push(':');
            if let Some(c) = m.get("content") {
                canonical.push_str(&c.to_string());
            }
            canonical.push('\n');
        }
    } else if let Some(prompt) = body.get("prompt").and_then(Value::as_str) {
        canonical.push_str(prompt);
    } else if let Some(input) = body.get("input") {
        canonical.push_str(&input.to_string());
    } else if let Some(prefix) = body.get("input_prefix").and_then(Value::as_str) {
        canonical.push_str(prefix);
    }
    if canonical.is_empty() {
        return Vec::new();
    }
    let bytes = canonical.as_bytes();
    let max_bytes = bytes.len().min(PREFIX_CHUNK_BYTES * 64);
    let mut out = Vec::with_capacity(max_bytes.div_ceil(PREFIX_CHUNK_BYTES));
    let mut running = Sha256::new();
    for chunk in bytes[..max_bytes].chunks(PREFIX_CHUNK_BYTES) {
        running.update(chunk);
        let digest = running.clone().finalize();
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&digest[..8]);
        out.push(u64::from_le_bytes(buf));
    }
    out
}

#[derive(Default)]
pub(super) struct Replicas {
    pub(super) nodes: Vec<Arc<Node>>,
    cursor: AtomicUsize,
}

pub(super) struct Pool {
    pub(super) models: BTreeMap<String, Replicas>,
    pub(super) default_model: Option<String>,
    created_at: u64,
    pub(super) client: reqwest::Client,
    pub(super) key: Option<String>,
    pub(super) media: Option<Arc<MediaService>>,
    pub(super) prefix_table: Mutex<PrefixTable>,
    pub(super) sticky_responses: Mutex<StickyMap>,
    pub(super) sticky_cache_keys: Mutex<StickyMap>,
    pub(super) draining: AtomicBool,
    beta: f64,
    gamma: f64,
    delta: f64,
}

impl Pool {
    pub(super) fn load(
        path: &Path,
        key: Option<String>,
        media: Option<Arc<MediaService>>,
        timeout: Duration,
    ) -> Result<Self> {
        let specs: Vec<Spec> = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(!specs.is_empty(), "empty node inventory");
        let mut models = BTreeMap::<String, Replicas>::new();
        let mut seen = BTreeSet::new();
        for spec in specs {
            let url = reqwest::Url::parse(&spec.url)?;
            ensure!(
                matches!(url.scheme(), "http" | "https")
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.path() == "/"
                    && url.query().is_none()
                    && url.fragment().is_none(),
                "expected an HTTP(S) node origin"
            );
            let origin = url.origin().ascii_serialization();
            ensure!(seen.insert(origin.clone()), "duplicate node origin");
            ensure!(
                !spec.models.is_empty()
                    && (1..=Semaphore::MAX_PERMITS).contains(&spec.max_in_flight),
                "node needs models and positive capacity"
            );
            let node = Arc::new(Node {
                origin,
                key: spec
                    .key_file
                    .map(|p| {
                        auth::read_secret_file(&path.parent().unwrap_or(Path::new(".")).join(p))
                    })
                    .transpose()?,
                slots: Arc::new(Semaphore::new(spec.max_in_flight)),
                limit: spec.max_in_flight,
                missing: Default::default(),
                breaker: Mutex::new((BreakerState::Closed, 0)),
                consecutive_opens: AtomicU32::new(0),
                half_open_probe_active: AtomicBool::new(false),
                requests: AtomicUsize::new(0),
                failures: AtomicUsize::new(0),
                prefix_hits: AtomicU64::new(0),
                prefix_queries: AtomicU64::new(0),
                remote_kv_usage_ppm: AtomicU64::new(0),
                remote_queue_depth: AtomicU64::new(0),
                remote_running: AtomicU64::new(0),
            });
            let mut ids = BTreeSet::new();
            for id in spec.models {
                ensure!(
                    !id.trim().is_empty() && id == id.trim() && ids.insert(id.clone()),
                    "invalid or duplicate model ID"
                );
                models.entry(id).or_default().nodes.push(node.clone());
            }
        }
        let default_model = (models.len() == 1)
            .then(|| models.keys().next().cloned())
            .flatten()
            .or_else(|| models.keys().next().cloned());
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(timeout)
            .build()?;
        Ok(Self {
            models,
            default_model,
            created_at: epoch_secs(),
            client,
            key,
            media,
            prefix_table: Mutex::new(PrefixTable::new(MAX_PREFIX_BLOCKS_PER_MODEL)),
            sticky_responses: Mutex::new(StickyMap::new(MAX_STICKY_RESPONSES)),
            sticky_cache_keys: Mutex::new(StickyMap::new(MAX_STICKY_RESPONSES)),
            draining: AtomicBool::new(false),
            beta: DEFAULT_LOAD_PENALTY_BETA,
            gamma: DEFAULT_KV_PRESSURE_GAMMA,
            delta: DEFAULT_QUEUE_PRESSURE_DELTA,
        })
    }

    pub(super) fn unique_nodes(&self) -> BTreeMap<&str, Arc<Node>> {
        self.models
            .values()
            .flat_map(|r| r.nodes.iter().map(|n| (n.origin.as_str(), Arc::clone(n))))
            .collect()
    }

    pub(super) fn catalog(&self) -> Vec<Value> {
        let mut entries: Vec<_> = self
            .models
            .iter()
            .map(|(id, replicas)| {
                json!({
                    "id": id,
                    "object": "model",
                    "created": self.created_at,
                    "owned_by": "dubu",
                    "replicas": replicas.nodes.len(),
                    "supports_prefix_cache": true,
                    "supports_compaction": true,
                    "supports_tools": true,
                    "supports_reasoning_effort": true,
                })
            })
            .collect();
        if let Some(media) = &self.media {
            entries.extend(media.models_status());
        }
        entries
    }

    pub(super) fn rank_candidates(
        &self,
        model_id: &str,
        replicas: &Replicas,
        blocks: &[u64],
        sticky_origin: Option<&str>,
    ) -> (Vec<Arc<Node>>, BTreeMap<String, usize>) {
        let mut candidates: Vec<Arc<Node>> = replicas.nodes.to_vec();
        let rr = replicas.cursor.fetch_add(1, Ordering::Relaxed) % candidates.len();
        candidates.rotate_left(rr);
        let hits = if blocks.is_empty() {
            BTreeMap::new()
        } else {
            self.prefix_table
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .match_counts(model_id, blocks)
        };
        let total = blocks.len().max(1) as f64;
        let mut scored: Vec<(Arc<Node>, f64, bool)> = candidates
            .into_iter()
            .map(|n| {
                let prefix_hit = hits.get(&n.origin).copied().unwrap_or(0) as f64 / total;
                let local_load =
                    (n.limit - n.slots.available_permits()) as f64 / n.limit.max(1) as f64;
                let kv_pressure = n.kv_usage_ratio();
                let queue_pressure = (n.remote_queue_depth.load(Ordering::Relaxed) as f64
                    / n.limit.max(1) as f64)
                    .min(2.0);
                let kv_overflow = if kv_pressure >= KV_SATURATION_THRESHOLD {
                    KV_SATURATION_PENALTY
                } else {
                    0.0
                };
                let score = prefix_hit
                    - self.beta * local_load
                    - self.gamma * kv_pressure
                    - self.delta * queue_pressure
                    - kv_overflow;
                let sticky = sticky_origin.is_some_and(|s| s == n.origin)
                    && kv_pressure < KV_SATURATION_THRESHOLD;
                (n, score, sticky)
            })
            .collect();
        scored.sort_by(|a, b| {
            if a.2 != b.2 {
                return b.2.cmp(&a.2);
            }
            b.1.total_cmp(&a.1)
        });
        let candidates = scored.into_iter().map(|(node, _, _)| node).collect();
        (candidates, hits)
    }

    pub(super) async fn probe_all(&self) -> (BTreeMap<String, usize>, Vec<Value>, bool) {
        let nodes = self.unique_nodes();
        let probes =
            futures_util::future::join_all(nodes.values().map(|node| node.probe(&self.client)))
                .await;
        let inventory: BTreeMap<_, _> = nodes.keys().copied().zip(probes).collect();
        let available: BTreeMap<_, _> = self
            .models
            .iter()
            .map(|(id, group)| {
                let count = group
                    .nodes
                    .iter()
                    .filter(|node| {
                        let Some(ids) = &inventory[node.origin.as_str()] else {
                            return false;
                        };
                        let present = ids.contains(id);
                        let mut missing = node.missing.lock().unwrap_or_else(|e| e.into_inner());
                        if present {
                            missing.remove(id);
                        } else {
                            missing.insert(id.clone(), Instant::now() + Duration::from_secs(3));
                        }
                        present && !node.cooling()
                    })
                    .count();
                (id.clone(), count)
            })
            .collect();
        let metrics: Vec<_> = nodes
            .values()
            .enumerate()
            .map(|(i, node)| node_metrics_json(i, node))
            .collect();
        let ready = available.values().all(|&n| n > 0);
        (available, metrics, ready)
    }
}
