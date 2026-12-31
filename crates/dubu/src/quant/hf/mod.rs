mod deepseek41;
mod generic;
mod hy4_flash;
mod ling3;

pub(super) use deepseek41::quantize_hf_deepseek41;
pub(super) use generic::quantize_hf_model;
pub(super) use hy4_flash::quantize_hf_hy4_flash;
pub(super) use ling3::quantize_hf_ling3;

pub(super) fn append_planes_to_rank(
    rank_bufs: &mut [Vec<Vec<u8>>],
    rank: usize,
    planes: Vec<(&'static str, Vec<u8>)>,
) -> Vec<&'static str> {
    let mut names = Vec::with_capacity(planes.len());
    if rank_bufs[rank].len() < planes.len() {
        rank_bufs[rank].resize_with(planes.len(), Vec::new);
    }
    for (pi, (pname, bytes)) in planes.into_iter().enumerate() {
        names.push(pname);
        rank_bufs[rank][pi].extend_from_slice(&bytes);
    }
    names
}
