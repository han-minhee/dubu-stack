use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimEvent {
    pub at_ns: u64,
    pub seq: u64,
    pub tag: u32,
}

impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        self.at_ns
            .cmp(&other.at_ns)
            .then_with(|| self.seq.cmp(&other.seq))
            .then_with(|| self.tag.cmp(&other.tag))
    }
}

impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic discrete-event clock and xorshift64 PRNG seeded by `seed`.
pub struct SimClock {
    now_ns: u64,
    rng_state: u64,
    next_seq: u64,
    events: BinaryHeap<Reverse<SimEvent>>,
}

impl SimClock {
    pub fn new(seed: u64) -> Self {
        Self {
            now_ns: 0,
            rng_state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            next_seq: 1,
            events: BinaryHeap::new(),
        }
    }

    pub fn now_ns(&self) -> u64 {
        self.now_ns
    }

    pub fn advance_ns(&mut self, delta_ns: u64) {
        self.now_ns = self.now_ns.saturating_add(delta_ns);
    }

    pub fn schedule_after(&mut self, delay_ns: u64, tag: u32) -> SimEvent {
        let ev = SimEvent {
            at_ns: self.now_ns.saturating_add(delay_ns),
            seq: self.next_seq,
            tag,
        };
        self.next_seq += 1;
        self.events.push(Reverse(ev));
        ev
    }

    pub fn pop_next(&mut self) -> Option<SimEvent> {
        let Reverse(ev) = self.events.pop()?;
        self.now_ns = self.now_ns.max(ev.at_ns);
        Some(ev)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}
