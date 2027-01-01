use super::*;
use crate::kernels::backend::BackendPreference;

#[test]
fn gpu_uprog24_gate_up_swiglu_cmma8_metal_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.supports_cmma_f16_f32 || !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
        return;
    }
    let rows = 96usize;
    let cols = 128usize;
    let wg: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.019).cos() * 0.3)
        .collect();
    let wu: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.023).sin() * 0.3)
        .collect();
    let pg = dubu_core::core::quantize_uprog24(&wg, rows, cols).unwrap();
    let pu = dubu_core::core::quantize_uprog24(&wu, rows, cols).unwrap();
    let (ghi, glo, gsc) = (
        dev.create_u32(&pg.plane_hi),
        dev.create_u32(&pg.plane_lo),
        dev.create_u32(&pg.scales),
    );
    let (uhi, ulo, usc) = (
        dev.create_u32(&pu.plane_hi),
        dev.create_u32(&pu.plane_lo),
        dev.create_u32(&pu.scales),
    );

    for batch in [16usize, 32, 48] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);

        let og = dev.empty_f32(batch * rows);
        let ou = dev.empty_f32(batch * rows);
        let ref_act = dev.empty_f32(batch * rows);
        let ref_rot = dev.empty_f32(batch * rows);
        super::super::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gx_rot, &og, batch, rows, cols);
        super::super::gemm_uprog24_full(&dev, &uhi, &ulo, &usc, &gx_rot, &ou, batch, rows, cols);
        crate::kernels::activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
        fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
        let r_plain = dev.read_f32(&ref_act).unwrap();
        let r_fwht = dev.read_f32(&ref_rot).unwrap();

        for fuse_fwht in [false, true] {
            let out = dev.empty_f32(batch * rows);
            assert!(
                gemm_uprog24_gate_up_swiglu_wmma(
                    &dev, &ghi, &glo, &gsc, &uhi, &ulo, &usc, &gx_rot, &out, batch, rows, cols,
                    fuse_fwht,
                ),
                "cmma8 fused uprog24 gate_up_swiglu must dispatch on Metal"
            );
            let got = dev.read_f32(&out).unwrap();
            let exp = if fuse_fwht { &r_fwht } else { &r_plain };
            let diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 2e-3,
                "uprog24 cmma8 gate_up_swiglu batch={batch} fuse_fwht={fuse_fwht} diff={diff}"
            );
        }
    }
}
