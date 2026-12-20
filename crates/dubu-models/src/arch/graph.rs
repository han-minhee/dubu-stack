use dubu_kernels::{GpuGraph, UmaDevice};
use dubu_kv::SequenceKv;

use crate::Result;
use crate::scratch::ExecutionScratch;

/// Execute a deterministic single-token GPU sublayer through the 3-state hardware
/// graph cache (`Cold` -> `Warmed` -> `Captured`), returning `Ok(Some(out))` on
/// direct execution and `Ok(None)` when a cached graph was replayed.
///
/// `meta` encodes any small host-side post-replay state (for example Qwen4's
/// `(xn_ready, xn_fwht_q8_ready)` flags) and is restored via `on_replay_meta`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_or_capture_gpu_graph<T, F, R>(
    dev: &UmaDevice,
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
        let before_gen = scratch.byte_len();
        if let Err(e) = dev.graph_prepare() {
            eprintln!("dubu: {label} graph_prepare failed: {e}; disabling graphs");
            seq.gpu_graph_disabled = true;
            seq.clear_gpu_graphs();
            return body(seq, scratch).map(Some);
        }
        // Warmup run executes once on GPU for this token (mutates stateful buffers once).
        let out = body(seq, scratch)?;
        if scratch.byte_len() != before_gen {
            seq.sync_gpu_graph_gen(scratch.byte_len());
            return Ok(Some(out));
        }
        if let Err(e) = dev.start_capture() {
            eprintln!("dubu: {label} start_capture failed (key=0x{gkey:x}): {e}; disabling graphs");
            seq.gpu_graph_disabled = true;
            seq.clear_gpu_graphs();
            return Ok(Some(out));
        }
        // Capture run records into the stream graph without double-mutating state.
        let cap_res = body(seq, scratch);
        match (cap_res, dev.stop_capture()) {
            (Ok(_), Ok(g)) => {
                if scratch.byte_len() == before_gen {
                    let meta = encode_meta(&out);
                    seq.gpu_graphs.insert(gkey, g);
                    seq.gpu_graph_meta.insert(gkey, meta);
                } else {
                    seq.sync_gpu_graph_gen(scratch.byte_len());
                }
            }
            (Err(err), _) => {
                eprintln!(
                    "dubu: {label} capture body failed (key=0x{gkey:x}): {err}; disabling graphs"
                );
                seq.gpu_graph_disabled = true;
                seq.clear_gpu_graphs();
            }
            (Ok(_), Err(e)) => {
                eprintln!(
                    "dubu: {label} stop_capture failed (key=0x{gkey:x}): {e}; disabling graphs"
                );
                seq.gpu_graph_disabled = true;
                seq.clear_gpu_graphs();
            }
        }
        return Ok(Some(out));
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
    dev: &UmaDevice,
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
