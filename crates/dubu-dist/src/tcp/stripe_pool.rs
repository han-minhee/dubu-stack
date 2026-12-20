use crate::{DistError, Result};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[allow(unused_imports)]
use super::comm::*;
#[allow(unused_imports)]
use super::usb4_upgrade::*;
#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct StripeSliceJob {
    pub(super) ptr: usize,
    pub(super) len: usize,
    pub(super) tag: u64,
    pub(super) peer_rank: usize,
    pub(super) idle_wait: bool,
}

pub(super) struct SidePoolInner {
    pub(super) generation: u64,
    pub(super) pending: usize,
    pub(super) shutdown: bool,
    pub(super) jobs: Vec<StripeSliceJob>,
    pub(super) first_err: Option<DistError>,
}

pub(super) struct SidePoolShared {
    pub(super) inner: Mutex<SidePoolInner>,
    pub(super) work_cvar: Condvar,
    pub(super) done_cvar: Condvar,
}

pub(super) struct StripeSidePool {
    pub(super) shared: Arc<SidePoolShared>,
    pub(super) call_guard: Mutex<()>,
    pub(super) workers: Vec<JoinHandle<()>>,
}

pub(super) struct SideDispatchGuard<'a> {
    pub(super) _call_guard: std::sync::MutexGuard<'a, ()>,
    pub(super) shared: Arc<SidePoolShared>,
    pub(super) finished: bool,
}

impl<'a> SideDispatchGuard<'a> {
    pub(super) fn finish(mut self) -> Result<()> {
        let mut g = self
            .shared
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while g.pending > 0 {
            g = self
                .shared
                .done_cvar
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.finished = true;
        match g.first_err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for SideDispatchGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let mut g = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while g.pending > 0 {
                g = self
                    .shared
                    .done_cvar
                    .wait(g)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            let _ = g.first_err.take();
        }
    }
}

impl StripeSidePool {
    pub(super) fn new(pairs: Vec<Arc<StreamPair>>, is_tx: bool, peer_rank: usize) -> Self {
        let k = pairs.len();
        let shared = Arc::new(SidePoolShared {
            inner: Mutex::new(SidePoolInner {
                generation: 0,
                pending: 0,
                shutdown: false,
                jobs: vec![StripeSliceJob::default(); k],
                first_err: None,
            }),
            work_cvar: Condvar::new(),
            done_cvar: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(k);
        let dir = if is_tx { "tx" } else { "rx" };
        for (idx, pair) in pairs.into_iter().enumerate() {
            let s = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("dubu-{dir}-p{peer_rank}-s{idx}"))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let job = {
                            let mut g = s
                                .inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            while g.generation == seen_gen && !g.shutdown {
                                g = s
                                    .work_cvar
                                    .wait(g)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                            if g.shutdown {
                                break;
                            }
                            seen_gen = g.generation;
                            g.jobs[idx]
                        };

                        let res = if is_tx {
                            // SAFETY: Caller holds `SideDispatchGuard`, whose `finish()` and `Drop`
                            // both block until `pending == 0` before releasing the source slice.
                            let slice = unsafe {
                                if job.len == 0 {
                                    &[]
                                } else {
                                    std::slice::from_raw_parts(job.ptr as *const u8, job.len)
                                }
                            };
                            match pair.tx.lock() {
                                Ok(mut tx) => TcpComm::write_framed(&mut tx, job.tag, slice),
                                Err(_) => {
                                    Err(DistError::Protocol("tcp stripe tx mutex poisoned".into()))
                                }
                            }
                        } else {
                            // SAFETY: Caller holds `SideDispatchGuard`, whose `finish()` and `Drop`
                            // both block until `pending == 0`, and chunks are disjoint.
                            let slice = unsafe {
                                if job.len == 0 {
                                    &mut []
                                } else {
                                    std::slice::from_raw_parts_mut(job.ptr as *mut u8, job.len)
                                }
                            };
                            match pair.rx.lock() {
                                Ok(mut rx) => TcpComm::read_framed(
                                    &mut rx,
                                    job.peer_rank,
                                    job.tag,
                                    slice,
                                    job.idle_wait,
                                ),
                                Err(_) => {
                                    Err(DistError::Protocol("tcp stripe rx mutex poisoned".into()))
                                }
                            }
                        };

                        let mut g = s
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if let Err(e) = res
                            && g.first_err.is_none()
                        {
                            g.first_err = Some(e);
                        }
                        g.pending -= 1;
                        if g.pending == 0 {
                            s.done_cvar.notify_all();
                        }
                    }
                })
                .expect("spawn tcp stripe worker");
            workers.push(h);
        }
        Self {
            shared,
            call_guard: Mutex::new(()),
            workers,
        }
    }

    /// Enqueue `jobs` onto all stripe workers and return a guard whose completion wait
    /// guarantees the backing slice pointers stay valid for the full I/O duration.
    ///
    /// # Safety
    /// All `(ptr, len)` regions in `jobs` must remain valid and (for RX) exclusively writable
    /// until the returned `SideDispatchGuard` completes or drops.
    pub(super) unsafe fn start<'a>(
        &'a self,
        jobs: &[StripeSliceJob],
    ) -> Result<SideDispatchGuard<'a>> {
        let call_guard = self
            .call_guard
            .lock()
            .map_err(|_| DistError::Protocol("tcp stripe pool call mutex poisoned".into()))?;
        {
            let mut g = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            debug_assert_eq!(jobs.len(), g.jobs.len());
            g.jobs.copy_from_slice(jobs);
            g.pending = jobs.len();
            g.first_err = None;
            g.generation = g.generation.wrapping_add(1);
            self.shared.work_cvar.notify_all();
        }
        Ok(SideDispatchGuard {
            _call_guard: call_guard,
            shared: Arc::clone(&self.shared),
            finished: false,
        })
    }
}

impl Drop for StripeSidePool {
    fn drop(&mut self) {
        {
            let mut g = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.shutdown = true;
            self.shared.work_cvar.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

pub(super) struct PeerChannel {
    pub(super) primary: Arc<StreamPair>,
    pub(super) stripes: Vec<Arc<StreamPair>>,
    pub(super) tx_pool: Option<StripeSidePool>,
    pub(super) rx_pool: Option<StripeSidePool>,
}

impl PeerChannel {
    pub(super) fn new(primary: StreamPair, stripes: Vec<StreamPair>, peer_rank: usize) -> Self {
        let primary = Arc::new(primary);
        let stripes: Vec<Arc<StreamPair>> = stripes.into_iter().map(Arc::new).collect();
        let (tx_pool, rx_pool) = if stripes.is_empty() {
            (None, None)
        } else {
            let mut all_pairs = Vec::with_capacity(1 + stripes.len());
            all_pairs.push(Arc::clone(&primary));
            all_pairs.extend(stripes.iter().cloned());
            let tx = StripeSidePool::new(all_pairs.clone(), true, peer_rank);
            let rx = StripeSidePool::new(all_pairs, false, peer_rank);
            (Some(tx), Some(rx))
        };
        Self {
            primary,
            stripes,
            tx_pool,
            rx_pool,
        }
    }

    pub(super) fn stream_count(&self) -> usize {
        1 + self.stripes.len()
    }
}
