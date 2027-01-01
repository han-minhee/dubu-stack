use super::*;

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_inject_and_grouped_rms_norm_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    eps: f32,
) {
    qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        block_out,
        inject_logits,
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
pub fn qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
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
        "qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
        dev,
        streams,
        block_out,
        inject_logits,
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
pub fn qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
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
        "qwen4_hc_inject_and_grouped_rms_norm_f32_fwht requires plane_size_min >= 32 and h % 32 == 0"
    );
    let rows = (batch * hc) as u32;
    let write_f32 = xn_out.is_some();
    let xn = xn_out.unwrap_or(xn_fwht_out);
    unsafe {
        qwen4_hc_inject_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(256),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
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
pub(in super::super) fn qwen4_hc_inject_and_grouped_rms_norm_q8_1_impl(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: &GpuBuffer,
    inject_logits: &GpuBuffer,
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
            "qwen4_hc_inject_and_grouped_rms_norm_q8_1 requires h % 32 == 0"
        );
        256
    } else {
        dev.cube_dim_1d(256)
    };
    unsafe {
        qwen4_hc_inject_and_grouped_rms_norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            block_out.as_arg(),
            inject_logits.as_arg(),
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

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_silu_scale_q8_1(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
) {
    qwen4_hc_silu_scale_q8_1_impl(
        dev,
        lo_inject,
        lo_out,
        inj_out,
        lo_q8_qs,
        lo_q8_scales,
        None,
        batch,
        hc_lr,
        inj_dim,
        hc,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_silu_scale_fwht_q8_1_blocksum(
    dev: &Device,
    lo_inject: &GpuBuffer,
    inj_out: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    lo_q8_sums: &GpuBuffer,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
) {
    assert!(
        dev.plane_size_min >= 32,
        "qwen4_hc_silu_scale_fwht_q8_1_blocksum requires plane_size_min >= 32"
    );
    qwen4_hc_silu_scale_q8_1_impl(
        dev,
        lo_inject,
        None,
        inj_out,
        Some(lo_q8_qs),
        Some(lo_q8_scales),
        Some(lo_q8_sums),
        batch,
        hc_lr,
        inj_dim,
        hc,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_silu_scale_fwht_f32(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_fwht_out: &GpuBuffer,
    inj_out: &GpuBuffer,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
) {
    assert!(
        dev.plane_size_min >= 32 && hc_lr.is_multiple_of(32),
        "qwen4_hc_silu_scale_fwht_f32 requires plane_size_min >= 32 and hc_lr % 32 == 0"
    );
    unsafe {
        qwen4_hc_silu_scale_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            lo_inject.as_arg(),
            lo_fwht_out.as_arg(),
            inj_out.as_arg(),
            inj_out.as_arg(),
            inj_out.as_arg(),
            inj_out.as_arg(),
            hc_lr as u32,
            inj_dim as u32,
            1.0f32 / (hc as f32),
            false,
            true,
            false,
            false,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn qwen4_hc_silu_scale_q8_1_impl(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    lo_q8_sums: Option<&GpuBuffer>,
    batch: usize,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
    apply_fwht: bool,
) {
    let write_f32 = lo_out.is_some();
    let write_q8_1 = lo_q8_qs.is_some() && lo_q8_scales.is_some();
    let lo = lo_out.unwrap_or(inj_out);
    let qs = lo_q8_qs.unwrap_or(inj_out);
    let sc = lo_q8_scales.unwrap_or(inj_out);
    let sm = lo_q8_sums.unwrap_or(inj_out);
    if write_q8_1 {
        assert!(
            hc_lr.is_multiple_of(32),
            "qwen4_hc_silu_scale_q8_1 requires hc_lr % 32 == 0"
        );
    }
    unsafe {
        qwen4_hc_silu_scale_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(256),
            lo_inject.as_arg(),
            lo.as_arg(),
            inj_out.as_arg(),
            qs.as_arg(),
            sc.as_arg(),
            sm.as_arg(),
            hc_lr as u32,
            inj_dim as u32,
            1.0f32 / (hc as f32),
            write_f32,
            false,
            write_q8_1,
            apply_fwht,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_hc_collapse_gated_q8_1(
    dev: &Device,
    xn: &GpuBuffer,
    gate: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    hidden: usize,
    full_channel_gate: bool,
) {
    if let (Some(qs), Some(sc)) = (out_q8_qs, out_q8_scales) {
        assert!(
            hidden.is_multiple_of(32),
            "qwen4_hc_collapse_gated_q8_1 requires hidden % 32 == 0"
        );
        let write_f32 = out_opt.is_some();
        let out = out_opt.unwrap_or(xn);
        unsafe {
            qwen4_hc_collapse_gated_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(256),
                xn.as_arg(),
                gate.as_arg(),
                out.as_arg(),
                qs.as_arg(),
                sc.as_arg(),
                hc as u32,
                hidden as u32,
                full_channel_gate,
                write_f32,
            );
        }
        dev.record_launch();
        return;
    }

    let out = out_opt.expect("qwen4_hc_collapse_gated_q8_1 needs out_opt when Q8_1 is None");
    let total = batch * hidden;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        qwen4_hc_collapse_gated_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            xn.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            batch as u32,
            hc as u32,
            hidden as u32,
            full_channel_gate,
        );
    }
    dev.record_launch();
}
