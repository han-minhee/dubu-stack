use crate::kernels::{Device, GpuGraph};
use crate::kv::SequenceKv;

use crate::models::Result;
use crate::models::scratch::ExecutionScratch;

/// Execute a deterministic single-token GPU sublayer through the 3-state hardware
/// graph cache (`Cold` -> `Warmed` -> `Captured`), returning `Ok(Some(out))` on
/// direct execution and `Ok(None)` when a cached graph was replayed.
///
/// `meta` encodes any small host-side post-replay state (for example Qwen4's
/// `(xn_ready, xn_fwht_q8_ready)` flags) and is restored via `on_replay_meta`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_or_capture_gpu_graph<T, F, R>(
    dev: &Device,
    seq: &mut SequenceKv,
    scratch: &mut ExecutionScratch,
    label: &str,
    gkey: usize,
    encode_meta: impl FnOnce(&T) -> u8,
    on_replay_meta: R,
    mut body: F,
) -> Result<Option<T>>
where
    F: FnMut(&mut SequenceKv, &mut ExecutionScratch) -> Result<T>,
    R: FnOnce(u8),
{
    seq.sync_gpu_graph_gen(scratch.byte_len());
    let cached: Option<GpuGraph> = seq.gpu_graphs.get(&gkey).cloned();
    if let Some(g) = cached {
        match unsafe { g.replay() } {
            Ok(()) => {
                let meta = seq.gpu_graph_meta.get(&gkey).copied().unwrap_or(0);
                on_replay_meta(meta);
                return Ok(None);
            }
            Err(e) => {
                eprintln!(
                    "dubu: {label} gpu graph replay failed (key=0x{gkey:x}): {e:?}; disabling graphs"
                );
                seq.gpu_graph_disabled = true;
                seq.clear_gpu_graphs();
            }
        }
    }

    if !seq.gpu_graph_disabled && seq.gpu_graph_warmed.contains(&gkey) {
        let _capture_guard = dev.lock_graph_capture();
        let before_gen = scratch.byte_len();
        if let Err(e) = dev.graph_prepare() {
            eprintln!("dubu: {label} graph_prepare failed: {e}; disabling graphs");
            seq.gpu_graph_disabled = true;
            seq.clear_gpu_graphs();
            return body(seq, scratch).map(Some);
        }
        // CubeCL 0.12 planning runs discard GPU launches; loop until kept buffers settle.
        for plan_iter in 0..4 {
            if plan_iter > 0
                && let Err(e) = dev.graph_start_run()
            {
                eprintln!(
                    "dubu: {label} graph_start_run failed (key=0x{gkey:x}): {e}; disabling graphs"
                );
                seq.gpu_graph_disabled = true;
                seq.clear_gpu_graphs();
                return body(seq, scratch).map(Some);
            }
            let plan_out = match body(seq, scratch) {
                Ok(v) => v,
                Err(err) => {
                    let _ = dev.stop_capture();
                    seq.gpu_graph_disabled = true;
                    seq.clear_gpu_graphs();
                    return Err(err);
                }
            };
            if scratch.byte_len() != before_gen {
                let _ = dev.stop_capture();
                seq.sync_gpu_graph_gen(scratch.byte_len());
                return body(seq, scratch).map(Some);
            }
            let settled = dev.graph_end_run();
            drop(plan_out);
            match settled {
                Ok(true) => break,
                Ok(false) => {}
                Err(e) => {
                    eprintln!(
                        "dubu: {label} graph_end_run failed (key=0x{gkey:x}): {e}; disabling graphs"
                    );
                    seq.gpu_graph_disabled = true;
                    seq.clear_gpu_graphs();
                    return body(seq, scratch).map(Some);
                }
            }
        }
        if let Err(e) = dev.start_capture() {
            eprintln!("dubu: {label} start_capture failed (key=0x{gkey:x}): {e}; disabling graphs");
            seq.gpu_graph_disabled = true;
            seq.clear_gpu_graphs();
            return body(seq, scratch).map(Some);
        }
        // Recording discards direct execution; replay the sealed graph once below to run this token.
        let cap_res = body(seq, scratch);
        let captured = if let Some(mut prev) = seq.stale_gpu_graphs.remove(&gkey) {
            dev.stop_capture_into(&mut prev).map(|()| prev)
        } else {
            dev.stop_capture()
        };
        match (cap_res, captured) {
            (Ok(out), Ok(g)) => {
                if scratch.byte_len() == before_gen {
                    match unsafe { g.replay() } {
                        Ok(()) => {
                            let meta = encode_meta(&out);
                            seq.gpu_graphs.insert(gkey, g);
                            seq.gpu_graph_meta.insert(gkey, meta);
                            return Ok(Some(out));
                        }
                        Err(e) => {
                            eprintln!(
                                "dubu: {label} initial gpu graph replay failed (key=0x{gkey:x}): {e:?}; disabling graphs"
                            );
                            seq.gpu_graph_disabled = true;
                            seq.clear_gpu_graphs();
                            return body(seq, scratch).map(Some);
                        }
                    }
                }
                seq.sync_gpu_graph_gen(scratch.byte_len());
                drop(g);
                return body(seq, scratch).map(Some);
            }
            (Err(err), _) => {
                eprintln!(
                    "dubu: {label} capture body failed (key=0x{gkey:x}): {err}; disabling graphs"
                );
                seq.gpu_graph_disabled = true;
                seq.clear_gpu_graphs();
                return Err(err);
            }
            (Ok(_), Err(e)) => {
                eprintln!(
                    "dubu: {label} stop_capture failed (key=0x{gkey:x}): {e}; disabling graphs"
                );
                seq.gpu_graph_disabled = true;
                seq.clear_gpu_graphs();
                return body(seq, scratch).map(Some);
            }
        }
    }

    let out = body(seq, scratch)?;
    if !seq.gpu_graph_disabled {
        let cur_gen = scratch.byte_len();
        seq.sync_gpu_graph_gen(cur_gen);
        seq.gpu_graph_warmed.insert(gkey);
    }
    Ok(Some(out))
}

/// Variant of [`run_or_capture_gpu_graph`] for callers whose body does not borrow `SequenceKv`
/// (e.g., `deepseek41` FFN sublayer).
pub(crate) fn run_or_capture_gpu_graph_no_seq<T, F>(
    dev: &Device,
    seq: &mut SequenceKv,
    scratch: &mut ExecutionScratch,
    label: &str,
    gkey: usize,
    mut body: F,
) -> Result<Option<T>>
where
    F: FnMut(&mut ExecutionScratch) -> Result<T>,
{
    run_or_capture_gpu_graph(
        dev,
        seq,
        scratch,
        label,
        gkey,
        |_| 0,
        |_| {},
        |_seq, scratch| body(scratch),
    )
}
