//! Layer-partitioning plan: which stage runs which span of transformer blocks.
//!
//! Milestone 1 uses a manual split point. The Phase 3 asymmetric scheduler will
//! produce `PipelinePlan`s from profiled node capabilities instead.

/// Half-open range of transformer blocks `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSpan {
    pub start: usize,
    pub end: usize,
}

impl LayerSpan {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

#[derive(Clone, Debug)]
pub struct StageAssignment {
    pub span: LayerSpan,
    /// This stage also performs the token-embedding lookup.
    pub owns_embedding: bool,
    /// This stage also performs the final RMSNorm + LM head.
    pub owns_head: bool,
}

#[derive(Clone, Debug)]
pub struct PipelinePlan {
    pub stages: Vec<StageAssignment>,
}

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("split point {split} out of range for {n_layers}-layer model (need 1..{})", n_layers - 1)]
    SplitOutOfRange { split: usize, n_layers: usize },
}

impl PipelinePlan {
    /// Single stage running everything.
    pub fn single(n_layers: usize) -> Self {
        Self {
            stages: vec![StageAssignment {
                span: LayerSpan {
                    start: 0,
                    end: n_layers,
                },
                owns_embedding: true,
                owns_head: true,
            }],
        }
    }

    /// Two stages split at `split`: stage 0 runs `[0, split)` and owns the
    /// embedding and the LM head (tied embeddings make stage 0 the natural home
    /// for both); stage 1 runs `[split, n_layers)`.
    pub fn split_two(n_layers: usize, split: usize) -> Result<Self, PlanError> {
        if split == 0 || split >= n_layers {
            return Err(PlanError::SplitOutOfRange { split, n_layers });
        }
        Ok(Self {
            stages: vec![
                StageAssignment {
                    span: LayerSpan {
                        start: 0,
                        end: split,
                    },
                    owns_embedding: true,
                    owns_head: true,
                },
                StageAssignment {
                    span: LayerSpan {
                        start: split,
                        end: n_layers,
                    },
                    owns_embedding: false,
                    owns_head: false,
                },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_two_covers_all_layers() {
        let plan = PipelinePlan::split_two(24, 12).unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].span, LayerSpan { start: 0, end: 12 });
        assert_eq!(plan.stages[1].span, LayerSpan { start: 12, end: 24 });
        assert!(plan.stages[0].owns_embedding && plan.stages[0].owns_head);
        assert!(!plan.stages[1].owns_embedding && !plan.stages[1].owns_head);
    }

    #[test]
    fn split_bounds_rejected() {
        assert!(PipelinePlan::split_two(24, 0).is_err());
        assert!(PipelinePlan::split_two(24, 24).is_err());
    }
}
