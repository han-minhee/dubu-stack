use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::serving::GenerationStats;
use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;
use tracing::Instrument;
use uuid::Uuid;

use crate::state::ServerState;

pub(crate) const LATENCY_BUCKETS_S: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

pub(crate) const ITL_BUCKETS_S: &[f64] = &[
    0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0,
];

pub(crate) const QUEUE_BUCKETS_S: &[f64] = &[
    0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0,
];

/// Append a JSON-escaped string (including surrounding quotes) into `out` without
/// allocating intermediate `serde_json::Value` trees on the per-token SSE hot path.
pub(crate) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Clone, Debug)]
pub(crate) struct RequestId(#[allow(dead_code)] pub(crate) String);

pub(crate) struct LatencyHistogram {
    bounds: &'static [f64],
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    sum_us: AtomicU64,
}

impl LatencyHistogram {
    pub(crate) fn new(bounds: &'static [f64]) -> Self {
        let mut buckets = Vec::with_capacity(bounds.len() + 1);
        for _ in 0..=bounds.len() {
            buckets.push(AtomicU64::new(0));
        }
        Self {
            bounds,
            buckets,
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub(crate) fn observe_seconds(&self, seconds: f64) {
        if !seconds.is_finite() || seconds < 0.0 {
            return;
        }
        let mut placed = false;
        for (idx, bound) in self.bounds.iter().enumerate() {
            if seconds <= *bound {
                self.buckets[idx].fetch_add(1, Ordering::Relaxed);
                placed = true;
                break;
            }
        }
        if !placed {
            self.buckets[self.bounds.len()].fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        let us = (seconds * 1_000_000.0).round().max(0.0) as u64;
        self.sum_us.fetch_add(us, Ordering::Relaxed);
    }

    pub(crate) fn write_prometheus(&self, out: &mut String, name: &str, labels: &str) {
        let mut cumulative = 0u64;
        let sep = if labels.is_empty() { "" } else { "," };
        for (idx, bound) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[idx].load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "{name}_bucket{{{labels}{sep}le=\"{bound}\"}} {cumulative}"
            );
        }
        cumulative += self.buckets[self.bounds.len()].load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {cumulative}"
        );
        let sum_s = self.sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        if labels.is_empty() {
            let _ = writeln!(out, "{name}_sum {sum_s:.6}");
            let _ = writeln!(out, "{name}_count {}", self.count.load(Ordering::Relaxed));
        } else {
            let _ = writeln!(out, "{name}_sum{{{labels}}} {sum_s:.6}");
            let _ = writeln!(
                out,
                "{name}_count{{{labels}}} {}",
                self.count.load(Ordering::Relaxed)
            );
        }
    }
}

pub(crate) struct ModelMetrics {
    pub(crate) requests_total: AtomicU64,
    pub(crate) requests_failed: AtomicU64,
    pub(crate) prompt_tokens: AtomicU64,
    pub(crate) generation_tokens: AtomicU64,
    pub(crate) prefix_queried_tokens: AtomicU64,
    pub(crate) prefix_hit_tokens: AtomicU64,
    pub(crate) spec_proposed_tokens: AtomicU64,
    pub(crate) spec_accepted_tokens: AtomicU64,
    pub(crate) ttft: LatencyHistogram,
    pub(crate) tpot: LatencyHistogram,
    pub(crate) itl: LatencyHistogram,
    pub(crate) e2e_latency: LatencyHistogram,
    pub(crate) queue_time: LatencyHistogram,
    pub(crate) prefill_time: LatencyHistogram,
    pub(crate) decode_time: LatencyHistogram,
}

impl Default for ModelMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            generation_tokens: AtomicU64::new(0),
            prefix_queried_tokens: AtomicU64::new(0),
            prefix_hit_tokens: AtomicU64::new(0),
            spec_proposed_tokens: AtomicU64::new(0),
            spec_accepted_tokens: AtomicU64::new(0),
            ttft: LatencyHistogram::new(LATENCY_BUCKETS_S),
            tpot: LatencyHistogram::new(LATENCY_BUCKETS_S),
            itl: LatencyHistogram::new(ITL_BUCKETS_S),
            e2e_latency: LatencyHistogram::new(LATENCY_BUCKETS_S),
            queue_time: LatencyHistogram::new(QUEUE_BUCKETS_S),
            prefill_time: LatencyHistogram::new(LATENCY_BUCKETS_S),
            decode_time: LatencyHistogram::new(LATENCY_BUCKETS_S),
        }
    }
}

#[derive(Default)]
pub(crate) struct MetricsRegistry {
    models: Mutex<BTreeMap<String, Arc<ModelMetrics>>>,
}

impl MetricsRegistry {
    pub(crate) fn model_entry(&self, model_id: &str) -> Arc<ModelMetrics> {
        let mut guard = self
            .models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entry(model_id.to_owned())
            .or_insert_with(|| Arc::new(ModelMetrics::default()))
            .clone()
    }

    #[cfg(feature = "realtime")]
    pub(crate) fn record_generation(
        &self,
        model_id: &str,
        stats: &GenerationStats,
        prefix_queried_tokens: usize,
    ) {
        self.record_generation_with_elapsed(model_id, stats, None, prefix_queried_tokens);
    }

    pub(crate) fn record_generation_with_elapsed(
        &self,
        model_id: &str,
        stats: &GenerationStats,
        wall_elapsed_s: Option<f64>,
        prefix_queried_tokens: usize,
    ) {
        let m = self.model_entry(model_id);
        m.requests_total.fetch_add(1, Ordering::Relaxed);
        m.prompt_tokens
            .fetch_add(stats.prompt_tokens as u64, Ordering::Relaxed);
        m.generation_tokens
            .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
        m.prefix_queried_tokens
            .fetch_add(prefix_queried_tokens as u64, Ordering::Relaxed);
        m.prefix_hit_tokens
            .fetch_add(stats.prefix_reused_tokens as u64, Ordering::Relaxed);
        m.spec_proposed_tokens
            .fetch_add(stats.draft_proposed_tokens as u64, Ordering::Relaxed);
        m.spec_accepted_tokens
            .fetch_add(stats.draft_accepted_tokens as u64, Ordering::Relaxed);
        let prefill_s = if stats.ttft_ms > 0.0 {
            let s = stats.ttft_ms / 1000.0;
            m.ttft.observe_seconds(s);
            m.prefill_time.observe_seconds(s);
            s
        } else {
            0.0
        };
        if stats.tpot_ms > 0.0 {
            m.tpot.observe_seconds(stats.tpot_ms / 1000.0);
        }
        let mut itl_sum_s = 0.0f64;
        for &itl_ms in &stats.itl_ms {
            if itl_ms > 0.0 {
                let s = itl_ms / 1000.0;
                m.itl.observe_seconds(s);
                itl_sum_s += s;
            }
        }
        let decode_s = if itl_sum_s > 0.0 {
            itl_sum_s
        } else if stats.generated_tokens > 1 && stats.tpot_ms > 0.0 {
            (stats.generated_tokens.saturating_sub(1) as f64 * stats.tpot_ms) / 1000.0
        } else if stats.generated_tokens > 0 && stats.decode_tok_s > 0.0 {
            stats.generated_tokens as f64 / stats.decode_tok_s
        } else {
            0.0
        };
        if decode_s > 0.0 {
            m.decode_time.observe_seconds(decode_s);
        }
        let e2e_s = wall_elapsed_s
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(prefill_s + decode_s);
        if e2e_s > 0.0 {
            m.e2e_latency.observe_seconds(e2e_s);
        }
        if let Some(wall_s) = wall_elapsed_s.filter(|v| v.is_finite() && *v >= 0.0) {
            let queue_s = (wall_s - prefill_s - decode_s).max(0.0);
            m.queue_time.observe_seconds(queue_s);
        }
    }

    pub(crate) fn record_model_failure(&self, model_id: &str) {
        let m = self.model_entry(model_id);
        m.requests_total.fetch_add(1, Ordering::Relaxed);
        m.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn snapshot_models(&self) -> Vec<(String, Arc<ModelMetrics>)> {
        self.models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect()
    }
}

pub(crate) fn escape_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn extract_or_new_request_id(headers: &HeaderMap) -> String {
    if let Some(raw) = headers.get("x-request-id").and_then(|v| v.to_str().ok()) {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 128
            && trimmed.bytes().all(|b| (0x21..=0x7e).contains(&b))
        {
            return trimmed.to_owned();
        }
    }
    format!("req_{}", Uuid::new_v4().simple())
}

pub(crate) async fn request_observability_middleware(
    axum::extract::State(state): axum::extract::State<Arc<ServerState>>,
    mut req: Request,
    next: Next,
) -> Response {
    let req_id = extract_or_new_request_id(req.headers());
    let path = req.uri().path().to_owned();
    let method = req.method().as_str().to_owned();
    if !crate::idle::is_exempt_path(&path) {
        state.idle.touch();
    }
    req.extensions_mut().insert(RequestId(req_id.clone()));
    let span = tracing::info_span!(
        "http_request",
        request_id = %req_id,
        method = %method,
        path = %path,
    );
    let started = Instant::now();
    let mut resp = next.run(req).instrument(span).await;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Ok(val) = HeaderValue::from_str(&req_id) {
        resp.headers_mut().insert("x-request-id", val);
    }
    if let Ok(val) = HeaderValue::from_str(&format!("total;dur={elapsed_ms:.2}")) {
        resp.headers_mut().insert("server-timing", val);
    }
    resp
}

pub(crate) fn render_prometheus_text(state: &ServerState) -> String {
    let mut out = String::with_capacity(4096);
    let snap = state.metrics_snapshot();

    let _ = writeln!(out, "# HELP dubu:requests_total Total inference requests.");
    let _ = writeln!(out, "# TYPE dubu:requests_total counter");
    let _ = writeln!(out, "dubu:requests_total {}", snap.requests_total);

    let _ = writeln!(
        out,
        "# HELP dubu:requests_in_flight Requests currently executing."
    );
    let _ = writeln!(out, "# TYPE dubu:requests_in_flight gauge");
    let _ = writeln!(out, "dubu:requests_in_flight {}", snap.requests_in_flight);

    let _ = writeln!(
        out,
        "# HELP dubu:admission_queue_waiting Requests currently waiting in the HTTP/KV admission queue."
    );
    let _ = writeln!(out, "# TYPE dubu:admission_queue_waiting gauge");
    let _ = writeln!(
        out,
        "dubu:admission_queue_waiting {}",
        snap.requests_waiting_admission
    );

    let _ = writeln!(
        out,
        "# HELP dubu:requests_queued_total Requests absorbed via bounded admission queue wait."
    );
    let _ = writeln!(out, "# TYPE dubu:requests_queued_total counter");
    let _ = writeln!(
        out,
        "dubu:requests_queued_total {}",
        snap.requests_queued_total
    );

    let _ = writeln!(
        out,
        "# HELP dubu:requests_rejected_busy_total Requests rejected due to saturation."
    );
    let _ = writeln!(out, "# TYPE dubu:requests_rejected_busy_total counter");
    let _ = writeln!(
        out,
        "dubu:requests_rejected_busy_total {}",
        snap.requests_rejected_busy
    );

    let _ = writeln!(
        out,
        "# HELP dubu:requests_timed_out_total Requests that timed out."
    );
    let _ = writeln!(out, "# TYPE dubu:requests_timed_out_total counter");
    let _ = writeln!(
        out,
        "dubu:requests_timed_out_total {}",
        snap.requests_timed_out
    );

    let _ = writeln!(
        out,
        "# HELP dubu:requests_failed_total Requests that failed."
    );
    let _ = writeln!(out, "# TYPE dubu:requests_failed_total counter");
    let _ = writeln!(out, "dubu:requests_failed_total {}", snap.requests_failed);

    let _ = writeln!(
        out,
        "# HELP dubu:requests_cancelled_total Requests cancelled by client disconnect."
    );
    let _ = writeln!(out, "# TYPE dubu:requests_cancelled_total counter");
    let _ = writeln!(
        out,
        "dubu:requests_cancelled_total {}",
        snap.requests_cancelled
    );

    let _ = writeln!(
        out,
        "# HELP dubu:available_request_slots Available HTTP concurrency permits."
    );
    let _ = writeln!(out, "# TYPE dubu:available_request_slots gauge");
    let _ = writeln!(
        out,
        "dubu:available_request_slots {}",
        state.concurrency.available_permits()
    );

    let _ = writeln!(
        out,
        "# HELP dubu:device_lost 1 if GPU or transport fault was observed."
    );
    let _ = writeln!(out, "# TYPE dubu:device_lost gauge");
    let _ = writeln!(
        out,
        "dubu:device_lost {}",
        u8::from(state.device_lost.load(Ordering::Relaxed))
    );

    let _ = writeln!(
        out,
        "# HELP dubu:server_draining 1 if server is draining for graceful shutdown."
    );
    let _ = writeln!(out, "# TYPE dubu:server_draining gauge");
    let _ = writeln!(
        out,
        "dubu:server_draining {}",
        u8::from(state.is_draining())
    );

    let _ = writeln!(
        out,
        "# HELP dubu:time_to_first_token_seconds Time to first token histogram."
    );
    let _ = writeln!(out, "# TYPE dubu:time_to_first_token_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:time_per_output_token_seconds Time per output token histogram."
    );
    let _ = writeln!(out, "# TYPE dubu:time_per_output_token_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:inter_token_latency_seconds Inter-token latency histogram."
    );
    let _ = writeln!(out, "# TYPE dubu:inter_token_latency_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:e2e_request_latency_seconds End-to-end request latency histogram."
    );
    let _ = writeln!(out, "# TYPE dubu:e2e_request_latency_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:request_queue_time_seconds Time spent queued prior to execution."
    );
    let _ = writeln!(out, "# TYPE dubu:request_queue_time_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:request_prefill_time_seconds Request prefill phase latency histogram."
    );
    let _ = writeln!(out, "# TYPE dubu:request_prefill_time_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:request_decode_time_seconds Request decode phase latency histogram."
    );
    let _ = writeln!(out, "# TYPE dubu:request_decode_time_seconds histogram");
    let _ = writeln!(
        out,
        "# HELP dubu:model_requests_total Total inference requests per model."
    );
    let _ = writeln!(out, "# TYPE dubu:model_requests_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:model_requests_failed_total Failed inference requests per model."
    );
    let _ = writeln!(out, "# TYPE dubu:model_requests_failed_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:prompt_tokens_total Prompt tokens processed per model."
    );
    let _ = writeln!(out, "# TYPE dubu:prompt_tokens_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:generation_tokens_total Generated tokens per model."
    );
    let _ = writeln!(out, "# TYPE dubu:generation_tokens_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:prefix_cache_tokens_queried_total Tokens queried against prefix cache."
    );
    let _ = writeln!(out, "# TYPE dubu:prefix_cache_tokens_queried_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:prefix_cache_tokens_hit_total Tokens served from prefix cache."
    );
    let _ = writeln!(out, "# TYPE dubu:prefix_cache_tokens_hit_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:prefix_cache_hit_ratio Prefix cache hit ratio per model."
    );
    let _ = writeln!(out, "# TYPE dubu:prefix_cache_hit_ratio gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:speculative_draft_proposed_total Speculative draft tokens proposed."
    );
    let _ = writeln!(out, "# TYPE dubu:speculative_draft_proposed_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:speculative_draft_accepted_total Speculative draft tokens accepted."
    );
    let _ = writeln!(out, "# TYPE dubu:speculative_draft_accepted_total counter");

    for (id, m) in state.metrics_registry.snapshot_models() {
        let lbl = format!("model=\"{}\"", escape_label(&id));
        m.ttft
            .write_prometheus(&mut out, "dubu:time_to_first_token_seconds", &lbl);
        m.tpot
            .write_prometheus(&mut out, "dubu:time_per_output_token_seconds", &lbl);
        m.itl
            .write_prometheus(&mut out, "dubu:inter_token_latency_seconds", &lbl);
        m.e2e_latency
            .write_prometheus(&mut out, "dubu:e2e_request_latency_seconds", &lbl);
        m.queue_time
            .write_prometheus(&mut out, "dubu:request_queue_time_seconds", &lbl);
        m.prefill_time
            .write_prometheus(&mut out, "dubu:request_prefill_time_seconds", &lbl);
        m.decode_time
            .write_prometheus(&mut out, "dubu:request_decode_time_seconds", &lbl);
        let _ = writeln!(
            out,
            "dubu:model_requests_total{{{lbl}}} {}",
            m.requests_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:model_requests_failed_total{{{lbl}}} {}",
            m.requests_failed.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:prompt_tokens_total{{{lbl}}} {}",
            m.prompt_tokens.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:generation_tokens_total{{{lbl}}} {}",
            m.generation_tokens.load(Ordering::Relaxed)
        );
        let queried = m.prefix_queried_tokens.load(Ordering::Relaxed);
        let hits = m.prefix_hit_tokens.load(Ordering::Relaxed);
        let ratio = if queried > 0 {
            hits as f64 / queried as f64
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "dubu:prefix_cache_tokens_queried_total{{{lbl}}} {queried}"
        );
        let _ = writeln!(out, "dubu:prefix_cache_tokens_hit_total{{{lbl}}} {hits}");
        let _ = writeln!(out, "dubu:prefix_cache_hit_ratio{{{lbl}}} {ratio:.6}");
        let _ = writeln!(
            out,
            "dubu:speculative_draft_proposed_total{{{lbl}}} {}",
            m.spec_proposed_tokens.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "dubu:speculative_draft_accepted_total{{{lbl}}} {}",
            m.spec_accepted_tokens.load(Ordering::Relaxed)
        );
    }

    let slots: Vec<_> = {
        let guard = state
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .values()
            .map(|s| {
                (
                    s.spec.id.clone(),
                    s.engine.clone(),
                    s.batcher.as_ref().map(|b| b.stats()),
                )
            })
            .collect()
    };

    let _ = writeln!(
        out,
        "# HELP dubu:kv_cache_usage_ratio Fraction of KV cache blocks currently in use."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_cache_usage_ratio gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_used_blocks Currently allocated KV blocks."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_used_blocks gauge");
    let _ = writeln!(out, "# HELP dubu:kv_max_blocks Total physical KV blocks.");
    let _ = writeln!(out, "# TYPE dubu:kv_max_blocks gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:num_requests_running Active batcher decode slots."
    );
    let _ = writeln!(out, "# TYPE dubu:num_requests_running gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:num_requests_waiting Queued requests waiting in batcher."
    );
    let _ = writeln!(out, "# TYPE dubu:num_requests_waiting gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:num_requests_prefilling Slots currently prefilling."
    );
    let _ = writeln!(out, "# TYPE dubu:num_requests_prefilling gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:num_preemptions_total KV preemptions executed."
    );
    let _ = writeln!(out, "# TYPE dubu:num_preemptions_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_deferrals_total Requests deferred due to KV pressure."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_deferrals_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_ssd_spills_total KV prefix blocks spilled to SSD."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_ssd_spills_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_ssd_restores_total KV prefix blocks restored from SSD."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_ssd_restores_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_tbw_suppressed_total Spills suppressed by NVMe TBW guard."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_tbw_suppressed_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_stale_cqe_drops_total Stale async spill CQEs dropped."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_stale_cqe_drops_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_compactions_total KV compaction passes performed."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_compactions_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:kv_compaction_evicted_tokens_total Tokens evicted by compaction."
    );
    let _ = writeln!(
        out,
        "# TYPE dubu:kv_compaction_evicted_tokens_total counter"
    );
    let _ = writeln!(
        out,
        "# HELP dubu:kv_compaction_blocks_freed_total KV blocks freed by compaction."
    );
    let _ = writeln!(out, "# TYPE dubu:kv_compaction_blocks_freed_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_gemm_ops_offloaded_total GEMM operations offloaded to an NPU."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_gemm_ops_offloaded_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_concurrent_branch_ops_total Concurrent GPU || NPU linear branch operations."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_concurrent_branch_ops_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_measured_gflops Measured NPU throughput in GFLOPS."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_measured_gflops gauge");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_fallback_total NPU offload calls that fell back to GPU/CPU."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_fallback_total counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_zero_copy_ops NPU operations executed via zero-copy shared buffers."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_zero_copy_ops counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_quant_ops NPU native quantized GEMM operations."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_quant_ops counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_fused_ffn_ops NPU fused FFN subgraph operations."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_fused_ffn_ops counter");
    let _ = writeln!(
        out,
        "# HELP dubu:npu_cpu_moe_ops MoE operations executed on the CPU co-processing lane."
    );
    let _ = writeln!(out, "# TYPE dubu:npu_cpu_moe_ops counter");

    for (id, eng_opt, b_opt) in slots {
        let lbl = format!("model=\"{}\"", escape_label(&id));
        if let Some(eng) = eng_opt {
            let used = eng.kv_used_blocks();
            let max = eng.kv_max_blocks();
            let ratio = if max > 0 {
                used as f64 / max as f64
            } else {
                0.0
            };
            let _ = writeln!(out, "dubu:kv_cache_usage_ratio{{{lbl}}} {ratio:.6}");
            let _ = writeln!(out, "dubu:kv_used_blocks{{{lbl}}} {used}");
            let _ = writeln!(out, "dubu:kv_max_blocks{{{lbl}}} {max}");

            let off = eng.kv_offload_stats();
            let _ = writeln!(out, "dubu:kv_ssd_spills_total{{{lbl}}} {}", off.ssd_spills);
            let _ = writeln!(
                out,
                "dubu:kv_ssd_restores_total{{{lbl}}} {}",
                off.ssd_restores
            );
            let _ = writeln!(
                out,
                "dubu:kv_tbw_suppressed_total{{{lbl}}} {}",
                off.tbw_suppressed_spills
            );
            let _ = writeln!(
                out,
                "dubu:kv_stale_cqe_drops_total{{{lbl}}} {}",
                off.stale_cqe_drops
            );

            let cmp = eng.kv_compaction_stats();
            let _ = writeln!(
                out,
                "dubu:kv_compactions_total{{{lbl}}} {}",
                cmp.compactions
            );
            let _ = writeln!(
                out,
                "dubu:kv_compaction_evicted_tokens_total{{{lbl}}} {}",
                cmp.total_tokens_evicted
            );
            let _ = writeln!(
                out,
                "dubu:kv_compaction_blocks_freed_total{{{lbl}}} {}",
                cmp.total_blocks_freed
            );

            let npu = eng.npu.stats();
            let _ = writeln!(
                out,
                "dubu:npu_gemm_ops_offloaded_total{{{lbl}}} {}",
                npu.gemm_ops_offloaded
            );
            let _ = writeln!(
                out,
                "dubu:npu_concurrent_branch_ops_total{{{lbl}}} {}",
                npu.concurrent_branch_ops
            );
            let _ = writeln!(
                out,
                "dubu:npu_measured_gflops{{{lbl}}} {:.3}",
                npu.npu_measured_gflops
            );
            let _ = writeln!(
                out,
                "dubu:npu_fallback_total{{{lbl}}} {}",
                npu.fallback_count
            );
            let _ = writeln!(out, "dubu:npu_zero_copy_ops{{{lbl}}} {}", npu.zero_copy_ops);
            let _ = writeln!(out, "dubu:npu_quant_ops{{{lbl}}} {}", npu.quant_ops);
            let _ = writeln!(out, "dubu:npu_fused_ffn_ops{{{lbl}}} {}", npu.fused_ffn_ops);
            let _ = writeln!(out, "dubu:npu_cpu_moe_ops{{{lbl}}} {}", npu.cpu_moe_ops);
        }
        if let Some(b) = b_opt {
            let _ = writeln!(out, "dubu:num_requests_running{{{lbl}}} {}", b.active_slots);
            let _ = writeln!(
                out,
                "dubu:num_requests_waiting{{{lbl}}} {}",
                b.queued_requests
            );
            let _ = writeln!(
                out,
                "dubu:num_requests_prefilling{{{lbl}}} {}",
                b.prefilling_slots
            );
            let _ = writeln!(
                out,
                "dubu:num_preemptions_total{{{lbl}}} {}",
                b.total_kv_preemptions
            );
            let _ = writeln!(
                out,
                "dubu:kv_deferrals_total{{{lbl}}} {}",
                b.total_kv_deferrals
            );
        }
    }

    out
}

pub(crate) fn wants_json_metrics(headers: &HeaderMap, query: Option<&str>) -> bool {
    if let Some(q) = query {
        for pair in q.split('&') {
            if pair.eq_ignore_ascii_case("format=json") {
                return true;
            }
            if pair.eq_ignore_ascii_case("format=prometheus") {
                return false;
            }
        }
    }
    if let Some(accept) = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
    {
        return accept.contains("application/json") && !accept.contains("text/plain");
    }
    false
}

pub(crate) fn build_timings_json(stats: &GenerationStats) -> serde_json::Value {
    let prompt_per_token_ms = if stats.prefill_tok_s > 0.0 {
        1000.0 / stats.prefill_tok_s
    } else {
        0.0
    };
    let prompt_ms = prompt_per_token_ms * stats.prompt_tokens as f64;
    let predicted_per_token_ms = if stats.tpot_ms > 0.0 {
        stats.tpot_ms
    } else if stats.decode_tok_s > 0.0 {
        1000.0 / stats.decode_tok_s
    } else {
        0.0
    };
    let predicted_ms = predicted_per_token_ms * stats.generated_tokens as f64;
    serde_json::json!({
        "prompt_n": stats.prompt_tokens,
        "cache_n": stats.prefix_reused_tokens,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": prompt_per_token_ms,
        "prompt_per_second": stats.prefill_tok_s,
        "predicted_n": stats.generated_tokens,
        "predicted_ms": predicted_ms,
        "predicted_per_token_ms": predicted_per_token_ms,
        "predicted_per_second": stats.decode_tok_s,
        "ttft_ms": stats.ttft_ms,
    })
}
