use serde::{Deserialize, Serialize};

/// Sample of Linux cgroup v2 memory accounting collected on a 1-second cadence (DUAL-BLADE pattern).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CgroupMemorySample {
    pub current_bytes: u64,
    pub high_bytes: Option<u64>,
    pub max_bytes: Option<u64>,
    pub file_bytes: u64,
    pub active_file_bytes: u64,
    pub inactive_file_bytes: u64,
    pub sampled_at_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressureLevel {
    Low,
    Moderate,
    High,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualPathRoutingAdvice {
    pub page_cache_budget_bytes: u64,
    pub direct_bypass_fraction: f64,
    pub pressure_level: MemoryPressureLevel,
}

/// 1 s sampled cgroup v2 page-cache controller with high/low watermark hysteresis.
pub struct PageCacheBudgetController {
    sample_interval_ms: u64,
    high_watermark: f64,
    low_watermark: f64,
    last_sample_ms: Option<u64>,
    last_advice: DualPathRoutingAdvice,
}

impl Default for PageCacheBudgetController {
    fn default() -> Self {
        Self::new(1000, 0.85, 0.70)
    }
}

impl PageCacheBudgetController {
    pub fn new(sample_interval_ms: u64, high_watermark: f64, low_watermark: f64) -> Self {
        let hi = if high_watermark.is_finite() {
            high_watermark.clamp(0.50, 0.98)
        } else {
            0.85
        };
        let lo_bound = (hi - 0.05).max(0.20);
        let lo = if low_watermark.is_finite() {
            low_watermark.clamp(0.20, lo_bound)
        } else {
            0.70_f64.clamp(0.20, lo_bound)
        };
        Self {
            sample_interval_ms: sample_interval_ms.max(100),
            high_watermark: hi,
            low_watermark: lo,
            last_sample_ms: None,
            last_advice: DualPathRoutingAdvice {
                page_cache_budget_bytes: 0,
                direct_bypass_fraction: 0.0,
                pressure_level: MemoryPressureLevel::Low,
            },
        }
    }

    pub fn last_advice(&self) -> DualPathRoutingAdvice {
        self.last_advice
    }

    /// Update page-cache vs direct-bypass routing advice if the sampling interval has elapsed.
    pub fn ingest_sample(&mut self, sample: CgroupMemorySample) -> DualPathRoutingAdvice {
        if let Some(prev) = self.last_sample_ms
            && sample.sampled_at_ms.saturating_sub(prev) < self.sample_interval_ms
        {
            return self.last_advice;
        }
        self.last_sample_ms = Some(sample.sampled_at_ms);

        let limit = match (sample.high_bytes, sample.max_bytes) {
            (Some(h), Some(m)) => Some(h.min(m)),
            (Some(h), None) => Some(h),
            (None, Some(m)) => Some(m),
            (None, None) => None,
        };

        let advice = match limit {
            None | Some(0) => DualPathRoutingAdvice {
                page_cache_budget_bytes: sample.file_bytes.saturating_add(256 * 1024 * 1024),
                direct_bypass_fraction: 0.0,
                pressure_level: MemoryPressureLevel::Low,
            },
            Some(cap) => {
                let anon_and_kernel = sample.current_bytes.saturating_sub(sample.file_bytes);
                let ratio = sample.current_bytes as f64 / cap as f64;
                let prev_high = matches!(
                    self.last_advice.pressure_level,
                    MemoryPressureLevel::High | MemoryPressureLevel::Critical
                );

                let (level, bypass_frac, budget_frac) = if ratio >= 0.95 {
                    (MemoryPressureLevel::Critical, 1.0, 0.0)
                } else if ratio >= self.high_watermark || (prev_high && ratio > self.low_watermark)
                {
                    (MemoryPressureLevel::High, 0.85, 0.15)
                } else if ratio >= self.low_watermark {
                    (MemoryPressureLevel::Moderate, 0.40, 0.60)
                } else {
                    (MemoryPressureLevel::Low, 0.0, 1.0)
                };

                let total_headroom = cap.saturating_sub(anon_and_kernel);
                let page_cache_budget_bytes = (total_headroom as f64 * budget_frac) as u64;
                DualPathRoutingAdvice {
                    page_cache_budget_bytes,
                    direct_bypass_fraction: bypass_frac,
                    pressure_level: level,
                }
            }
        };

        self.last_advice = advice;
        advice
    }
}
