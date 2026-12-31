use std::collections::BTreeMap;

use crate::topo::{AllocDomainId, BackingGroupId, ResourceGraph, TopoError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PhysicalAllocId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllocationKind {
    Weight,
    KvActive,
    KvPrefix,
    Scratch,
    Staging,
    RecurrentState,
    NpuArtifact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackpressureAction {
    DelayPrefill,
    EvictUnpinnedPrefix,
    DropRefinementPlane,
    ReduceSpeculativeDepth,
    RecomputePrefixKv,
    RejectRequest,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BudgetRejectReason {
    #[error(
        "backing {backing:?} exhausted: need {needed} B, available {available} B (suggest {suggested:?})"
    )]
    BackingExhausted {
        backing: BackingGroupId,
        needed: u64,
        available: u64,
        suggested: BackpressureAction,
    },
    #[error(
        "domain {domain:?} cap exhausted: need {needed} B, available {available} B (suggest {suggested:?})"
    )]
    DomainCapExhausted {
        domain: AllocDomainId,
        needed: u64,
        available: u64,
        suggested: BackpressureAction,
    },
    #[error("simulated ResourceGraph is forbidden in physical BudgetLedger")]
    SimulatedGraphForbidden,
    #[error("endurance TBW budget exhausted for backing {backing:?}")]
    EnduranceBudgetExhausted { backing: BackingGroupId },
    #[error("invalid or unknown alloc domain {0:?}")]
    InvalidDomain(AllocDomainId),
    #[error("unknown physical allocation {0:?} for alias attachment")]
    UnknownPhysicalAlloc(PhysicalAllocId),
    #[error("alias domain {domain:?} does not share backing with physical alloc {phys_id:?}")]
    MismatchedAliasBacking {
        phys_id: PhysicalAllocId,
        domain: AllocDomainId,
    },
    #[error("arithmetic overflow in memory reservation")]
    ArithmeticOverflow,
    #[error("invalid topology graph: {0}")]
    InvalidTopology(String),
}

impl From<TopoError> for BudgetRejectReason {
    fn from(value: TopoError) -> Self {
        match value {
            TopoError::SimulatedRejected(_) => Self::SimulatedGraphForbidden,
            other => Self::InvalidTopology(other.to_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReservationOp {
    AllocatePhysical {
        phys_id: PhysicalAllocId,
        domain: AllocDomainId,
        bytes: u64,
        kind: AllocationKind,
    },
    AttachAlias {
        phys_id: PhysicalAllocId,
        domain: AllocDomainId,
    },
    ReserveScratch {
        domain: AllocDomainId,
        bytes: u64,
    },
    ReserveStaging {
        domain: AllocDomainId,
        bytes: u64,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservationTxn {
    pub ops: Vec<ReservationOp>,
}

impl ReservationTxn {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(mut self, op: ReservationOp) -> Self {
        self.ops.push(op);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReservationReceipt {
    pub txn_id: u64,
    pub ops: Vec<ReservationOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackingUsageSnapshot {
    pub id: BackingGroupId,
    pub usable_cap_bytes: u64,
    pub physical_bytes_used: u64,
    pub scratch_bytes: u64,
    pub staging_bytes: u64,
    pub total_used_bytes: u64,
    pub endurance_budget_bytes_per_day: Option<u64>,
    pub endurance_written_bytes_today: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainUsageSnapshot {
    pub id: AllocDomainId,
    pub backing: BackingGroupId,
    pub domain_cap_bytes: Option<u64>,
    pub alloc_bytes_used: u64,
    pub scratch_bytes: u64,
    pub staging_bytes: u64,
    pub total_used_bytes: u64,
}

struct BackingState {
    usable_cap_bytes: u64,
    endurance_budget_bytes_per_day: Option<u64>,
    endurance_written_bytes_today: u64,
    /// `phys_id -> (bytes, alias_refcount)`.
    physical_allocs: BTreeMap<PhysicalAllocId, (u64, u32)>,
    scratch_bytes: u64,
    staging_bytes: u64,
}

impl BackingState {
    fn physical_bytes_used(&self) -> u64 {
        self.physical_allocs
            .values()
            .fold(0u64, |acc, &(bytes, _)| acc.saturating_add(bytes))
    }

    fn total_used_bytes(&self) -> u64 {
        self.physical_bytes_used()
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.staging_bytes)
    }

    fn available_bytes(&self) -> u64 {
        self.usable_cap_bytes
            .saturating_sub(self.total_used_bytes())
    }
}

struct DomainState {
    backing: BackingGroupId,
    domain_cap_bytes: Option<u64>,
    /// `phys_id -> (bytes, reservation_refs)` charged against this domain's quota.
    domain_allocs: BTreeMap<PhysicalAllocId, (u64, u32)>,
    scratch_bytes: u64,
    staging_bytes: u64,
}

impl DomainState {
    fn alloc_bytes_used(&self) -> u64 {
        self.domain_allocs
            .values()
            .fold(0u64, |acc, &(bytes, _)| acc.saturating_add(bytes))
    }

    fn total_used_bytes(&self) -> u64 {
        self.alloc_bytes_used()
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.staging_bytes)
    }
}

fn suggest_backpressure(kind: AllocationKind) -> BackpressureAction {
    match kind {
        AllocationKind::Weight => BackpressureAction::DropRefinementPlane,
        AllocationKind::KvPrefix => BackpressureAction::EvictUnpinnedPrefix,
        AllocationKind::KvActive | AllocationKind::RecurrentState => {
            BackpressureAction::ReduceSpeculativeDepth
        }
        AllocationKind::Scratch | AllocationKind::Staging => BackpressureAction::DelayPrefill,
        AllocationKind::NpuArtifact => BackpressureAction::RejectRequest,
    }
}

/// Simultaneous dual-quota ledger charging both [`AllocDomainId`] caps and deduplicated
/// [`BackingGroupId`] physical capacity.
pub struct BudgetLedger {
    backings: BTreeMap<BackingGroupId, BackingState>,
    domains: BTreeMap<AllocDomainId, DomainState>,
    phys_to_backing: BTreeMap<PhysicalAllocId, BackingGroupId>,
    outstanding: BTreeMap<u64, Vec<ReservationOp>>,
    next_txn_id: u64,
}

impl BudgetLedger {
    pub fn new(graph: &ResourceGraph, allow_simulated: bool) -> Result<Self, BudgetRejectReason> {
        graph.validate(allow_simulated)?;
        let mut backings = BTreeMap::new();
        for bg in &graph.backing_groups {
            backings.insert(
                bg.id,
                BackingState {
                    usable_cap_bytes: bg.usable_bytes(),
                    endurance_budget_bytes_per_day: bg.endurance_budget_bytes_per_day,
                    endurance_written_bytes_today: 0,
                    physical_allocs: BTreeMap::new(),
                    scratch_bytes: 0,
                    staging_bytes: 0,
                },
            );
        }
        let mut domains = BTreeMap::new();
        for d in &graph.alloc_domains {
            domains.insert(
                d.id,
                DomainState {
                    backing: d.backing,
                    domain_cap_bytes: d.domain_cap_bytes,
                    domain_allocs: BTreeMap::new(),
                    scratch_bytes: 0,
                    staging_bytes: 0,
                },
            );
        }
        Ok(Self {
            backings,
            domains,
            phys_to_backing: BTreeMap::new(),
            outstanding: BTreeMap::new(),
            next_txn_id: 1,
        })
    }

    /// Atomically validate and commit all operations in `txn`.
    ///
    /// On failure, zero counters are mutated. Attaching an alias to an already-resident
    /// `PhysicalAllocId` on the same `BackingGroup` charges the new `AllocDomain` quota
    /// while adding `0` extra bytes to the physical `BackingGroup`.
    pub fn try_reserve(
        &mut self,
        txn: &ReservationTxn,
    ) -> Result<ReservationReceipt, BudgetRejectReason> {
        let mut pending_backing_delta: BTreeMap<BackingGroupId, u64> = BTreeMap::new();
        let mut pending_domain_delta: BTreeMap<AllocDomainId, u64> = BTreeMap::new();
        let mut pending_phys_bytes: BTreeMap<PhysicalAllocId, (BackingGroupId, u64)> =
            BTreeMap::new();
        let mut pending_domain_aliases: BTreeMap<(AllocDomainId, PhysicalAllocId), u64> =
            BTreeMap::new();

        for op in &txn.ops {
            match *op {
                ReservationOp::AllocatePhysical {
                    phys_id,
                    domain,
                    bytes,
                    kind,
                } => {
                    let dom = self
                        .domains
                        .get(&domain)
                        .ok_or(BudgetRejectReason::InvalidDomain(domain))?;
                    let bg_id = dom.backing;
                    let existing_phys = self
                        .phys_to_backing
                        .get(&phys_id)
                        .and_then(|&existing_bg| {
                            self.backings.get(&existing_bg).and_then(|b| {
                                b.physical_allocs
                                    .get(&phys_id)
                                    .map(|&(bytes, _)| (existing_bg, bytes))
                            })
                        })
                        .or_else(|| pending_phys_bytes.get(&phys_id).copied());
                    let (bg_add, canonical_bytes) = match existing_phys {
                        Some((existing_bg, existing_bytes)) => {
                            if existing_bg != bg_id {
                                return Err(BudgetRejectReason::MismatchedAliasBacking {
                                    phys_id,
                                    domain,
                                });
                            }
                            (0, existing_bytes)
                        }
                        None => (bytes, bytes),
                    };
                    let dom_already = dom.domain_allocs.contains_key(&phys_id)
                        || pending_domain_aliases.contains_key(&(domain, phys_id));
                    let dom_add = if dom_already { 0 } else { canonical_bytes };

                    if bg_add > 0 {
                        let bg = &self.backings[&bg_id];
                        let delta = pending_backing_delta.entry(bg_id).or_default();
                        let next_delta = delta
                            .checked_add(bg_add)
                            .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                        let needed = bg
                            .total_used_bytes()
                            .checked_add(next_delta)
                            .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                        if needed > bg.usable_cap_bytes {
                            return Err(BudgetRejectReason::BackingExhausted {
                                backing: bg_id,
                                needed: bg_add,
                                available: bg.available_bytes().saturating_sub(*delta),
                                suggested: suggest_backpressure(kind),
                            });
                        }
                        *delta = next_delta;
                    }
                    pending_phys_bytes
                        .entry(phys_id)
                        .or_insert((bg_id, canonical_bytes));

                    if dom_add > 0
                        && let Some(cap) = dom.domain_cap_bytes
                    {
                        let delta = pending_domain_delta.entry(domain).or_default();
                        let next_delta = delta
                            .checked_add(dom_add)
                            .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                        let needed = dom
                            .total_used_bytes()
                            .checked_add(next_delta)
                            .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                        if needed > cap {
                            return Err(BudgetRejectReason::DomainCapExhausted {
                                domain,
                                needed: dom_add,
                                available: cap
                                    .saturating_sub(dom.total_used_bytes())
                                    .saturating_sub(*delta),
                                suggested: suggest_backpressure(kind),
                            });
                        }
                        *delta = next_delta;
                    }
                    pending_domain_aliases
                        .entry((domain, phys_id))
                        .or_insert(canonical_bytes);
                }
                ReservationOp::AttachAlias { phys_id, domain } => {
                    let dom = self
                        .domains
                        .get(&domain)
                        .ok_or(BudgetRejectReason::InvalidDomain(domain))?;
                    let (orig_bg, bytes) = self
                        .phys_to_backing
                        .get(&phys_id)
                        .and_then(|&bg_id| {
                            self.backings
                                .get(&bg_id)
                                .and_then(|b| b.physical_allocs.get(&phys_id))
                                .map(|&(bytes, _)| (bg_id, bytes))
                        })
                        .or_else(|| pending_phys_bytes.get(&phys_id).copied())
                        .ok_or(BudgetRejectReason::UnknownPhysicalAlloc(phys_id))?;
                    if orig_bg != dom.backing {
                        return Err(BudgetRejectReason::MismatchedAliasBacking { phys_id, domain });
                    }
                    let already_in_dom = dom.domain_allocs.contains_key(&phys_id)
                        || pending_domain_aliases.contains_key(&(domain, phys_id));
                    if !already_in_dom {
                        if let Some(cap) = dom.domain_cap_bytes {
                            let delta = pending_domain_delta.entry(domain).or_default();
                            let next_delta = delta
                                .checked_add(bytes)
                                .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                            let needed = dom
                                .total_used_bytes()
                                .checked_add(next_delta)
                                .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                            if needed > cap {
                                return Err(BudgetRejectReason::DomainCapExhausted {
                                    domain,
                                    needed: bytes,
                                    available: cap
                                        .saturating_sub(dom.total_used_bytes())
                                        .saturating_sub(*delta),
                                    suggested: BackpressureAction::EvictUnpinnedPrefix,
                                });
                            }
                            *delta = next_delta;
                        }
                        pending_domain_aliases.insert((domain, phys_id), bytes);
                    }
                }
                ReservationOp::ReserveScratch { domain, bytes }
                | ReservationOp::ReserveStaging { domain, bytes } => {
                    let dom = self
                        .domains
                        .get(&domain)
                        .ok_or(BudgetRejectReason::InvalidDomain(domain))?;
                    let bg_id = dom.backing;
                    let bg = &self.backings[&bg_id];
                    let bg_delta = pending_backing_delta.entry(bg_id).or_default();
                    let next_bg = bg_delta
                        .checked_add(bytes)
                        .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                    let projected_bg = bg
                        .total_used_bytes()
                        .checked_add(next_bg)
                        .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                    if projected_bg > bg.usable_cap_bytes {
                        return Err(BudgetRejectReason::BackingExhausted {
                            backing: bg_id,
                            needed: bytes,
                            available: bg.available_bytes().saturating_sub(*bg_delta),
                            suggested: BackpressureAction::DelayPrefill,
                        });
                    }
                    *bg_delta = next_bg;
                    if let Some(cap) = dom.domain_cap_bytes {
                        let d_delta = pending_domain_delta.entry(domain).or_default();
                        let next_d = d_delta
                            .checked_add(bytes)
                            .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                        let projected_dom = dom
                            .total_used_bytes()
                            .checked_add(next_d)
                            .ok_or(BudgetRejectReason::ArithmeticOverflow)?;
                        if projected_dom > cap {
                            return Err(BudgetRejectReason::DomainCapExhausted {
                                domain,
                                needed: bytes,
                                available: cap
                                    .saturating_sub(dom.total_used_bytes())
                                    .saturating_sub(*d_delta),
                                suggested: BackpressureAction::DelayPrefill,
                            });
                        }
                        *d_delta = next_d;
                    }
                }
            }
        }

        // Validation succeeded for the entire transaction: commit mutations atomically.
        for op in &txn.ops {
            match *op {
                ReservationOp::AllocatePhysical {
                    phys_id,
                    domain,
                    bytes,
                    ..
                } => {
                    let bg_id = self.domains[&domain].backing;
                    let canonical_bytes = self.backings[&bg_id]
                        .physical_allocs
                        .get(&phys_id)
                        .map_or(bytes, |&(existing, _)| existing);
                    let dom = self.domains.get_mut(&domain).expect("validated domain");
                    let dom_entry = dom
                        .domain_allocs
                        .entry(phys_id)
                        .or_insert((canonical_bytes, 0));
                    dom_entry.1 = dom_entry.1.saturating_add(1);
                    let bg = self.backings.get_mut(&bg_id).expect("validated backing");
                    let entry = bg
                        .physical_allocs
                        .entry(phys_id)
                        .or_insert((canonical_bytes, 0));
                    entry.1 = entry.1.saturating_add(1);
                    self.phys_to_backing.insert(phys_id, bg_id);
                }
                ReservationOp::AttachAlias { phys_id, domain } => {
                    let bg_id = self.domains[&domain].backing;
                    let bytes = self.backings[&bg_id].physical_allocs[&phys_id].0;
                    let dom = self.domains.get_mut(&domain).expect("validated domain");
                    let dom_entry = dom.domain_allocs.entry(phys_id).or_insert((bytes, 0));
                    dom_entry.1 = dom_entry.1.saturating_add(1);
                    let bg = self.backings.get_mut(&bg_id).expect("validated backing");
                    if let Some(entry) = bg.physical_allocs.get_mut(&phys_id) {
                        entry.1 = entry.1.saturating_add(1);
                    }
                }
                ReservationOp::ReserveScratch { domain, bytes } => {
                    let bg_id = self.domains[&domain].backing;
                    self.domains.get_mut(&domain).unwrap().scratch_bytes =
                        self.domains[&domain].scratch_bytes.saturating_add(bytes);
                    self.backings.get_mut(&bg_id).unwrap().scratch_bytes =
                        self.backings[&bg_id].scratch_bytes.saturating_add(bytes);
                }
                ReservationOp::ReserveStaging { domain, bytes } => {
                    let bg_id = self.domains[&domain].backing;
                    self.domains.get_mut(&domain).unwrap().staging_bytes =
                        self.domains[&domain].staging_bytes.saturating_add(bytes);
                    self.backings.get_mut(&bg_id).unwrap().staging_bytes =
                        self.backings[&bg_id].staging_bytes.saturating_add(bytes);
                }
            }
        }

        let txn_id = self.next_txn_id;
        self.next_txn_id = self.next_txn_id.wrapping_add(1);
        self.outstanding.insert(txn_id, txn.ops.clone());
        Ok(ReservationReceipt {
            txn_id,
            ops: txn.ops.clone(),
        })
    }

    /// Release all operations associated with a previously committed [`ReservationReceipt`].
    /// Replaying a cloned receipt is an idempotent no-op because ownership is tracked by `txn_id`.
    pub fn release(&mut self, receipt: ReservationReceipt) {
        let ReservationReceipt { txn_id, .. } = receipt;
        let Some(ops) = self.outstanding.remove(&txn_id) else {
            return;
        };
        for op in ops.into_iter().rev() {
            match op {
                ReservationOp::AllocatePhysical {
                    phys_id, domain, ..
                }
                | ReservationOp::AttachAlias { phys_id, domain } => {
                    self.release_physical_alias(phys_id, domain);
                }
                ReservationOp::ReserveScratch { domain, bytes } => {
                    if let Some(dom) = self.domains.get_mut(&domain) {
                        let bg_id = dom.backing;
                        if let Some(next_dom) = dom.scratch_bytes.checked_sub(bytes)
                            && let Some(bg) = self.backings.get_mut(&bg_id)
                            && let Some(next_bg) = bg.scratch_bytes.checked_sub(bytes)
                        {
                            dom.scratch_bytes = next_dom;
                            bg.scratch_bytes = next_bg;
                        }
                    }
                }
                ReservationOp::ReserveStaging { domain, bytes } => {
                    if let Some(dom) = self.domains.get_mut(&domain) {
                        let bg_id = dom.backing;
                        if let Some(next_dom) = dom.staging_bytes.checked_sub(bytes)
                            && let Some(bg) = self.backings.get_mut(&bg_id)
                            && let Some(next_bg) = bg.staging_bytes.checked_sub(bytes)
                        {
                            dom.staging_bytes = next_dom;
                            bg.staging_bytes = next_bg;
                        }
                    }
                }
            }
        }
    }

    /// Drop a committed receipt from outstanding release tracking without changing ledgers.
    /// Used when ownership is instead released through [`Self::release_physical_alias`].
    pub(crate) fn forget_receipt(&mut self, receipt: &ReservationReceipt) {
        self.outstanding.remove(&receipt.txn_id);
    }

    /// Detach one reservation/instance alias of `phys_id`; frees backing bytes only when the final
    /// domain reservation alias drops.
    pub fn release_physical_alias(&mut self, phys_id: PhysicalAllocId, domain: AllocDomainId) {
        let Some(dom) = self.domains.get(&domain) else {
            return;
        };
        let bg_id = dom.backing;
        let remove_domain = {
            let Some(dom) = self.domains.get_mut(&domain) else {
                return;
            };
            let Some(entry) = dom.domain_allocs.get_mut(&phys_id) else {
                return;
            };
            if entry.1 == 0 {
                return;
            }
            entry.1 -= 1;
            entry.1 == 0
        };
        if remove_domain && let Some(dom) = self.domains.get_mut(&domain) {
            dom.domain_allocs.remove(&phys_id);
        }
        let drop_backing = {
            let Some(bg) = self.backings.get_mut(&bg_id) else {
                return;
            };
            let Some(entry) = bg.physical_allocs.get_mut(&phys_id) else {
                return;
            };
            if entry.1 == 0 {
                return;
            }
            entry.1 -= 1;
            entry.1 == 0
        };
        if drop_backing {
            if let Some(bg) = self.backings.get_mut(&bg_id) {
                bg.physical_allocs.remove(&phys_id);
            }
            self.phys_to_backing.remove(&phys_id);
        }
    }

    /// Number of live domain reservation aliases holding `phys_id` charged in the backing.
    pub(crate) fn physical_alias_refcount(&self, phys_id: PhysicalAllocId) -> u32 {
        self.phys_to_backing
            .get(&phys_id)
            .and_then(|bg_id| self.backings.get(bg_id))
            .and_then(|bg| bg.physical_allocs.get(&phys_id))
            .map_or(0, |&(_, refs)| refs)
    }

    /// Record bytes written to a non-volatile backing for daily NVMe TBW endurance enforcement.
    pub fn record_storage_write(&mut self, backing: BackingGroupId, bytes: u64) {
        if let Some(bg) = self.backings.get_mut(&backing) {
            bg.endurance_written_bytes_today =
                bg.endurance_written_bytes_today.saturating_add(bytes);
        }
    }

    /// Reset daily write counters (e.g., UTC midnight rollover).
    pub fn reset_daily_endurance(&mut self) {
        for bg in self.backings.values_mut() {
            bg.endurance_written_bytes_today = 0;
        }
    }

    /// Returns `false` once opportunistic KV spill writes would exceed the backing's daily TBW cap.
    pub fn allows_opportunistic_kv_write(&self, backing: BackingGroupId, bytes: u64) -> bool {
        let Some(bg) = self.backings.get(&backing) else {
            return false;
        };
        match bg.endurance_budget_bytes_per_day {
            None => true,
            Some(budget) => bg.endurance_written_bytes_today.saturating_add(bytes) <= budget,
        }
    }

    /// Dynamically adjust an [`AllocDomain`]'s cap (e.g., mid-run cgroup v2 shrink).
    pub fn apply_dynamic_domain_cap(&mut self, domain: AllocDomainId, new_cap: u64) {
        if let Some(dom) = self.domains.get_mut(&domain) {
            dom.domain_cap_bytes = Some(new_cap);
        }
    }

    /// Dynamically adjust a [`BackingGroup`]'s usable capacity.
    pub fn apply_dynamic_backing_cap(&mut self, backing: BackingGroupId, new_usable_cap: u64) {
        if let Some(bg) = self.backings.get_mut(&backing) {
            bg.usable_cap_bytes = new_usable_cap;
        }
    }

    pub fn backing_snapshot(&self, backing: BackingGroupId) -> Option<BackingUsageSnapshot> {
        let bg = self.backings.get(&backing)?;
        Some(BackingUsageSnapshot {
            id: backing,
            usable_cap_bytes: bg.usable_cap_bytes,
            physical_bytes_used: bg.physical_bytes_used(),
            scratch_bytes: bg.scratch_bytes,
            staging_bytes: bg.staging_bytes,
            total_used_bytes: bg.total_used_bytes(),
            endurance_budget_bytes_per_day: bg.endurance_budget_bytes_per_day,
            endurance_written_bytes_today: bg.endurance_written_bytes_today,
        })
    }

    pub fn domain_snapshot(&self, domain: AllocDomainId) -> Option<DomainUsageSnapshot> {
        let dom = self.domains.get(&domain)?;
        Some(DomainUsageSnapshot {
            id: domain,
            backing: dom.backing,
            domain_cap_bytes: dom.domain_cap_bytes,
            alloc_bytes_used: dom.alloc_bytes_used(),
            scratch_bytes: dom.scratch_bytes,
            staging_bytes: dom.staging_bytes,
            total_used_bytes: dom.total_used_bytes(),
        })
    }

    /// Verify conservation invariants across all backings and alias domains.
    pub fn verify_invariants(&self) -> Result<(), String> {
        for (&bg_id, bg) in &self.backings {
            if bg.total_used_bytes() > bg.usable_cap_bytes {
                return Err(format!(
                    "backing {bg_id:?} overcommitted: {} > {}",
                    bg.total_used_bytes(),
                    bg.usable_cap_bytes
                ));
            }
            let sum_dom_scratch = self
                .domains
                .values()
                .filter(|d| d.backing == bg_id)
                .fold(0u64, |acc, d| acc.saturating_add(d.scratch_bytes));
            let sum_dom_staging = self
                .domains
                .values()
                .filter(|d| d.backing == bg_id)
                .fold(0u64, |acc, d| acc.saturating_add(d.staging_bytes));
            if sum_dom_scratch != bg.scratch_bytes {
                return Err(format!(
                    "backing {bg_id:?} scratch mismatch: domains={sum_dom_scratch} != backing={}",
                    bg.scratch_bytes
                ));
            }
            if sum_dom_staging != bg.staging_bytes {
                return Err(format!(
                    "backing {bg_id:?} staging mismatch: domains={sum_dom_staging} != backing={}",
                    bg.staging_bytes
                ));
            }
            for (&phys_id, &(bytes, refcnt)) in &bg.physical_allocs {
                if refcnt == 0 {
                    return Err(format!(
                        "backing {bg_id:?} retains zero-refcount alloc {phys_id:?}"
                    ));
                }
                let mut dom_refs = 0u32;
                for dom in self.domains.values().filter(|d| d.backing == bg_id) {
                    if let Some(&(dom_bytes, domain_refs)) = dom.domain_allocs.get(&phys_id) {
                        if dom_bytes != bytes {
                            return Err(format!(
                                "backing {bg_id:?} alloc {phys_id:?} byte mismatch: domain={} != backing={bytes}",
                                dom_bytes
                            ));
                        }
                        if domain_refs == 0 {
                            return Err(format!(
                                "domain alloc {phys_id:?} retains zero-refcount entry"
                            ));
                        }
                        dom_refs = dom_refs.saturating_add(domain_refs);
                    }
                }
                if dom_refs != refcnt {
                    return Err(format!(
                        "backing {bg_id:?} alloc {phys_id:?} refcount mismatch: counted={dom_refs} != stored={refcnt}"
                    ));
                }
            }
        }
        for (&dom_id, dom) in &self.domains {
            for (&phys_id, &(bytes, refs)) in &dom.domain_allocs {
                if refs == 0 {
                    return Err(format!(
                        "domain {dom_id:?} retains zero-refcount alloc {phys_id:?}"
                    ));
                }
                let Some(&bg_id) = self.phys_to_backing.get(&phys_id) else {
                    return Err(format!(
                        "domain {dom_id:?} alloc {phys_id:?} missing backing mapping"
                    ));
                };
                if bg_id != dom.backing {
                    return Err(format!(
                        "domain {dom_id:?} alloc {phys_id:?} backing mismatch"
                    ));
                }
                if let Some(bg) = self.backings.get(&bg_id) {
                    match bg.physical_allocs.get(&phys_id) {
                        Some(&(backing_bytes, _)) if backing_bytes == bytes => {}
                        _ => {
                            return Err(format!(
                                "domain {dom_id:?} alloc {phys_id:?} not tracked by backing {bg_id:?}"
                            ));
                        }
                    }
                }
            }
            if let Some(cap) = dom.domain_cap_bytes
                && dom.total_used_bytes() > cap
            {
                return Err(format!(
                    "domain {dom_id:?} over cap: {} > {cap}",
                    dom.total_used_bytes()
                ));
            }
        }
        Ok(())
    }
}
