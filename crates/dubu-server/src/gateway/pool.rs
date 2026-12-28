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
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

const PREFIX_CHUNK_BYTES: usize = 64;
const MAX_PREFIX_BLOCKS_PER_MODEL: usize = 2048;
const MAX_STICKY_RESPONSES: usize = 2048;
const DEFAULT_LOAD_PENALTY_BETA: f64 = 0.25;
const CIRCUIT_FAILURE_THRESHOLD: u32 = 2;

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
    pub(super) requests: AtomicUsize,
    pub(super) failures: AtomicUsize,
    pub(super) prefix_hits: AtomicU64,
    pub(super) prefix_queries: AtomicU64,
}

impl Node {
    pub(super) fn is_open(&self) -> bool {
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        match guard.0 {
            BreakerState::Open { until } if Instant::now() < until => true,
            BreakerState::Open { .. } => {
                // Cooldown elapsed: allow one half-open probe request.
                guard.0 = BreakerState::HalfOpen;
                false
            }
            BreakerState::Closed | BreakerState::HalfOpen => false,
        }
    }

    pub(super) fn cooling(&self) -> bool {
        self.is_open()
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

    pub(super) fn record_success(&self) {
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = BreakerState::Closed;
        guard.1 = 0;
    }

    pub(super) fn record_failure(&self, seconds: u64, force_open: bool) {
        self.failures.fetch_add(1, Ordering::Relaxed);
        let dur = Duration::from_secs(seconds.clamp(1, 3600));
        let mut guard = self.breaker.lock().unwrap_or_else(|e| e.into_inner());
        let consec = guard.1.saturating_add(1);
        guard.1 = consec;
        let was_half_open = matches!(guard.0, BreakerState::HalfOpen);
        if force_open || was_half_open || consec >= CIRCUIT_FAILURE_THRESHOLD {
            let until = Instant::now() + dur;
            let next_until = match guard.0 {
                BreakerState::Open { until: prev } => prev.max(until),
                _ => until,
            };
            guard.0 = BreakerState::Open { until: next_until };
        }
    }

    #[cfg(test)]
    pub(super) fn backoff(&self, seconds: u64) {
        self.record_failure(seconds, true);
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
    json!({
        "node": index,
        "cooling": node.cooling(),
        "in_flight": node.limit - node.slots.available_permits(),
        "capacity": node.limit,
        "requests": node.requests.load(Ordering::Relaxed),
        "failures": node.failures.load(Ordering::Relaxed),
        "prefix_hits": node.prefix_hits.load(Ordering::Relaxed),
        "prefix_queries": node.prefix_queries.load(Ordering::Relaxed),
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
    fn new(max_entries: usize) -> Self {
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
    }
}

pub(crate) fn extract_prefix_block_hashes(body: &Value) -> Vec<u64> {
    let mut canonical = String::new();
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
    beta: f64,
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
                requests: AtomicUsize::new(0),
                failures: AtomicUsize::new(0),
                prefix_hits: AtomicU64::new(0),
                prefix_queries: AtomicU64::new(0),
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
            beta: DEFAULT_LOAD_PENALTY_BETA,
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
        candidates.sort_by(|a, b| {
            let sticky_a = sticky_origin.is_some_and(|s| s == a.origin);
            let sticky_b = sticky_origin.is_some_and(|s| s == b.origin);
            if sticky_a != sticky_b {
                return sticky_b.cmp(&sticky_a);
            }
            let ha = hits.get(&a.origin).copied().unwrap_or(0) as f64 / total;
            let hb = hits.get(&b.origin).copied().unwrap_or(0) as f64 / total;
            let load_a = (a.limit - a.slots.available_permits()) as f64 / a.limit.max(1) as f64;
            let load_b = (b.limit - b.slots.available_permits()) as f64 / b.limit.max(1) as f64;
            let score_a = ha - self.beta * load_a;
            let score_b = hb - self.beta * load_b;
            score_b.total_cmp(&score_a)
        });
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
