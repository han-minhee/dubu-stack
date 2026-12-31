use super::*;

pub fn hc_expand_init(
    dev: &Device,
    embd: &GpuBuffer,
    streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        hc_expand_init_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            embd.as_arg(),
            streams.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

pub fn qwen4_hc_collapse(
    dev: &Device,
    streams: &GpuBuffer,
    gate_logits: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        qwen4_hc_collapse_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            gate_logits.as_arg(),
            out.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

pub fn qwen4_hc_inject(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) {
    let total = batch * hc * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        qwen4_hc_inject_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        weight,
        xn_out,
        x_q8_qs,
        x_q8_scales,
        None,
        batch,
        hc,
        h,
        eps,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32,
        "grouped_rms_norm_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        weight,
        xn_out,
        Some(x_q8_qs),
        Some(x_q8_scales),
        Some(x_q8_sums),
        batch,
        hc,
        h,
        eps,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_f32_fwht(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    xn_fwht_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "grouped_rms_norm_f32_fwht requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let xn = xn_out.unwrap_or(xn_fwht_out);
    unsafe {
        grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            true,
            false,
            false,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn grouped_rms_norm_q8_1_impl(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) {
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let write_q8_1 = x_q8_qs.is_some() && x_q8_scales.is_some();
    let xn = xn_out.unwrap_or(streams);
    let qs = x_q8_qs.unwrap_or(streams);
    let sc = x_q8_scales.unwrap_or(streams);
    let sm = x_q8_sums.unwrap_or(streams);
    let cube_dim = if write_q8_1 {
        assert!(
            h.is_multiple_of(32),
            "grouped_rms_norm_q8_1 requires h % 32 == 0"
        );
        256
    } else {
        dev.cube_dim_1d(256)
    };
    unsafe {
        grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            xn.as_arg(),
            xn.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            false,
            write_q8_1,
            apply_fwht,
            false,
        );
    }
    dev.record_launch();
}

/// Slim fast-path grouped RMSNorm: writes only block-32 FWHT output plus per-row
/// `inv_rms` (the normalized f32 `xn` buffer is reconstructed inside the fused
/// up/collapse epilogue from `streams * inv_rms * weight`).
#[allow(clippy::too_many_arguments)]
pub fn grouped_rms_norm_f32_fwht_slim(
    dev: &Device,
    streams: &GpuBuffer,
    weight: &GpuBuffer,
    xn_fwht_out: &GpuBuffer,
    inv_rms_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "grouped_rms_norm_f32_fwht_slim requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    unsafe {
        grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            weight.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            inv_rms_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            false,
            true,
            false,
            false,
            true,
        );
    }
    dev.record_launch();
}

/// Slim fast-path inject + grouped RMSNorm: updates `streams`, writes block-32 FWHT
/// output and per-row `inv_rms`; skips the normalized f32 `xn` write.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_fwht_out: &GpuBuffer,
    inv_rms_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32 && h.is_multiple_of(32),
        "qwen4_hc_inject_and_grouped_rms_norm_f32_fwht_slim requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    unsafe {
        qwen4_hc_inject_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
            weight.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            inv_rms_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            xn_fwht_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
            false,
            true,
            false,
            false,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_ple_gated_norm_conv_in(
    dev: &Device,
    ple_k: &GpuBuffer,
    streams: &GpuBuffer,
    ple_v: &GpuBuffer,
    norm_key: &GpuBuffer,
    norm_query: &GpuBuffer,
    norm_conv: &GpuBuffer,
    hc_gate_out: &GpuBuffer,
    ple_conv_out: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    let rows = (batch * hc) as u32;
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        qwen4_ple_gated_norm_conv_in_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            ple_k.as_arg(),
            streams.as_arg(),
            ple_v.as_arg(),
            norm_key.as_arg(),
            norm_query.as_arg(),
            norm_conv.as_arg(),
            hc_gate_out.as_arg(),
            ple_conv_out.as_arg(),
            hc as u32,
            h as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_add2_and_grouped_rms_norm_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        add_a,
        add_b,
        weight,
        xn_out,
        x_q8_qs,
        x_q8_scales,
        None,
        batch,
        hc,
        h,
        eps,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    assert!(
        dev.plane_size_min >= 32,
        "qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        add_a,
        add_b,
        weight,
        xn_out,
        Some(x_q8_qs),
        Some(x_q8_scales),
        Some(x_q8_sums),
        batch,
        hc,
        h,
        eps,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn qwen4_hc_add2_and_grouped_rms_norm_q8_1_impl(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) {
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let write_q8_1 = x_q8_qs.is_some() && x_q8_scales.is_some();
    let xn = xn_out.unwrap_or(streams);
    let qs = x_q8_qs.unwrap_or(streams);
    let sc = x_q8_scales.unwrap_or(streams);
    let sm = x_q8_sums.unwrap_or(streams);
    let cube_dim = if write_q8_1 {
        assert!(
            h.is_multiple_of(32),
            "qwen4_hc_add2_and_grouped_rms_norm_q8_1 requires h % 32 == 0"
        );
        256
    } else {
        dev.cube_dim_1d(256)
    };
    unsafe {
        qwen4_hc_add2_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            add_a.as_arg(),
            add_b.as_arg(),
            weight.as_arg(),
            xn.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc as u32,
            h as u32,
            eps,
            write_f32,
            write_q8_1,
            apply_fwht,
        );
    }
    dev.record_launch();
}
