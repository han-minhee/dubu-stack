// Direct implicit-GEMM FP16 WMMA HIPRTC backend (zero im2col, FP16 activations)

use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::{Arc, OnceLock};

use anyhow::{Result, ensure};
use cubecl::hip::compute::HipServer;
use cubecl::server::ServerError;

use super::cpu::concat_time;
use super::gpu::{
    GpuTurboVaedPrecision, pack_f16_u32, reorder_conv2d_to_okc, reorder_conv3d_to_okc,
};
use super::{Conv2dWeights, Conv3dWeights, Magi2TurboVaed, Magi2TurboVaedConfig, ResNet3dWeights};
use crate::kernels::hiprtc::ffi::{HipApi, HipDevicePtr, HipFunction, HipModule, HipStream};
use crate::kernels::{Device, GpuBuffer};
use crate::models::diffusion::magi2::{encode_fp8_e4m3_rows, encode_w8_int8_rows};

const HIP_SUCCESS: c_int = 0;

const KERNEL_BODY: &str = include_str!("hip_wmma.hip");

struct ConvFnSet {
    c128x128: HipFunction,
    c128x128_skip: HipFunction,
    c128x128_up2x: HipFunction,
    c128x128_tail: HipFunction,
    c128x64: HipFunction,
    c128x64_skip: HipFunction,
    c128x64_up2x: HipFunction,
    c64x64: HipFunction,
    c64x64_skip: HipFunction,
}

impl ConvFnSet {
    fn load(api: &HipApi, module: HipModule, suffix: &str) -> Result<Self, String> {
        Ok(Self {
            c128x128: get_fn(api, module, &format!("turbovae_conv_128x128_k64{suffix}"))?,
            c128x128_skip: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x128_k64_skip{suffix}"),
            )?,
            c128x128_up2x: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x128_k64_up2x{suffix}"),
            )?,
            c128x128_tail: get_fn(api, module, &format!("turbovae_conv_128x128_tail{suffix}"))?,
            c128x64: get_fn(api, module, &format!("turbovae_conv_128x64_k64{suffix}"))?,
            c128x64_skip: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x64_k64_skip{suffix}"),
            )?,
            c128x64_up2x: get_fn(
                api,
                module,
                &format!("turbovae_conv_128x64_k64_up2x{suffix}"),
            )?,
            c64x64: get_fn(api, module, &format!("turbovae_conv_64x64_k64{suffix}"))?,
            c64x64_skip: get_fn(
                api,
                module,
                &format!("turbovae_conv_64x64_k64_skip{suffix}"),
            )?,
        })
    }

    fn select(
        &self,
        rows: usize,
        out_c: usize,
        in_c: usize,
        upsample2x: bool,
        has_skip: bool,
    ) -> (HipFunction, c_uint, c_uint) {
        if !in_c.is_multiple_of(64) {
            let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
            (self.c128x128_tail, 256, g)
        } else if upsample2x {
            if out_c >= 128 {
                let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
                (self.c128x128_up2x, 256, g)
            } else {
                let g = (rows.div_ceil(128) * out_c.div_ceil(64)) as c_uint;
                (self.c128x64_up2x, 256, g)
            }
        } else if rows <= 1024 && out_c >= 64 {
            let g = (rows.div_ceil(64) * out_c.div_ceil(64)) as c_uint;
            if has_skip {
                (self.c64x64_skip, 128, g)
            } else {
                (self.c64x64, 128, g)
            }
        } else if out_c >= 128 {
            let g = (rows.div_ceil(128) * out_c.div_ceil(128)) as c_uint;
            if has_skip {
                (self.c128x128_skip, 256, g)
            } else {
                (self.c128x128, 256, g)
            }
        } else {
            let g = (rows.div_ceil(128) * out_c.div_ceil(64)) as c_uint;
            if has_skip {
                (self.c128x64_skip, 256, g)
            } else {
                (self.c128x64, 256, g)
            }
        }
    }
}

struct TurboVaeHipModule {
    api: &'static HipApi,
    _module: HipModule,
    ncthw_to_cl_f16: HipFunction,
    unpatchify_cl_f16: HipFunction,
    time_upsample_f16: HipFunction,
    rmsnorm_act_f16: HipFunction,
    amax_f16_to_scale: HipFunction,
    quant_f16_to_i8: HipFunction,
    f16_convs: ConvFnSet,
    fp8_convs: ConvFnSet,
    w8_convs: ConvFnSet,
}

// SAFETY: Compiled HIP module and function handles are process-global and immutable.
unsafe impl Send for TurboVaeHipModule {}
unsafe impl Sync for TurboVaeHipModule {}

fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Result<HipFunction, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let mut func: HipFunction = std::ptr::null_mut();
    let rc = unsafe { (api.hip_module_get_function)(&mut func, module, cname.as_ptr()) };
    if rc != HIP_SUCCESS || func.is_null() {
        return Err(format!("hipModuleGetFunction({name}) failed ({rc})"));
    }
    Ok(func)
}

fn get_module() -> Option<&'static TurboVaeHipModule> {
    static MOD: OnceLock<Option<TurboVaeHipModule>> = OnceLock::new();
    MOD.get_or_init(|| {
        let api = crate::kernels::hiprtc::ffi::get_api()?;
        let arch = crate::kernels::hiprtc::ffi::detect_gfx_arch()?;
        if !arch.starts_with("gfx11") && !arch.starts_with("gfx120") {
            return None;
        }
        let prelude = include_str!("../../../kernels/hiprtc/src/01_prelude.hip");
        let full_src = format!("{prelude}\n{KERNEL_BODY}");
        let hsaco = match api.compile_hsaco(&full_src, "magi2_turbovae_wmma.hip", &arch) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("magi2_turbovae hiprtc compile failed: {e}");
                return None;
            }
        };
        let mut module: HipModule = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
        if rc != HIP_SUCCESS || module.is_null() {
            tracing::warn!("magi2_turbovae hipModuleLoadData failed ({rc})");
            return None;
        }
        let loaded = (|| -> Result<TurboVaeHipModule, String> {
            Ok(TurboVaeHipModule {
                api,
                _module: module,
                ncthw_to_cl_f16: get_fn(api, module, "turbovae_ncthw_f32_to_cl_f16")?,
                unpatchify_cl_f16: get_fn(api, module, "turbovae_unpatchify_cl_f16_to_ncthw_f32")?,
                time_upsample_f16: get_fn(api, module, "turbovae_time_upsample_cl_f16")?,
                rmsnorm_act_f16: get_fn(api, module, "turbovae_rmsnorm_act_cl_f16")?,
                amax_f16_to_scale: get_fn(api, module, "turbovae_amax_f16_to_scale")?,
                quant_f16_to_i8: get_fn(api, module, "turbovae_quant_f16_to_i8")?,
                f16_convs: ConvFnSet::load(api, module, "")?,
                fp8_convs: ConvFnSet::load(api, module, "_fp8")?,
                w8_convs: ConvFnSet::load(api, module, "_w8")?,
            })
        })();
        match loaded {
            Ok(m) => Some(m),
            Err(e) => {
                tracing::warn!("magi2_turbovae kernel load failed: {e}");
                None
            }
        }
    })
    .as_ref()
}

fn hip_err(msg: &'static str) -> ServerError {
    ServerError::Generic {
        reason: msg.to_string(),
        backtrace: cubecl::backtrace::BackTrace::capture(),
    }
}

unsafe fn launch_hip<const N: usize>(
    dev: &Device,
    inputs: &[cubecl::server::Handle; N],
    output: &GpuBuffer,
    f: impl FnOnce(HipStream, [HipDevicePtr; N], HipDevicePtr) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let outs = [output.handle.clone()];
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            &outs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hip_err("turbovae hip_wmma unsupported in graph capture"));
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let out = writes[0].ptr.cast::<c_void>();
                if ins.iter().any(|p| p.is_null()) || out.is_null() {
                    return Err(hip_err("turbovae hip_wmma null ptr"));
                }
                f(stream.cast(), ins, out)
            },
        )
    }
    .is_ok()
}

pub fn is_supported(dev: &Device, cpu: &Magi2TurboVaed, precision: GpuTurboVaedPrecision) -> bool {
    if !crate::kernels::hiprtc::can_use_hiprtc(dev) {
        return false;
    }
    let ok_arch = match precision {
        GpuTurboVaedPrecision::F16Packed | GpuTurboVaedPrecision::Fp8E4M3 => {
            dev.supports_cmma_f16_f32
        }
        GpuTurboVaedPrecision::W8A8Int8 => dev.supports_cmma_i8_i32,
        GpuTurboVaedPrecision::F32 => false,
    };
    if !ok_arch {
        return false;
    }
    let align = if precision == GpuTurboVaedPrecision::W8A8Int8 {
        16
    } else {
        8
    };
    if !cpu.weights.conv_in.in_c.is_multiple_of(align) {
        return false;
    }
    for up in &cpu.weights.up_blocks {
        if let Some(us) = &up.upsampler
            && !us.resample_conv.in_c.is_multiple_of(64)
        {
            return false;
        }
        for r in &up.resnets {
            if !r.conv1.in_c.is_multiple_of(64) || !r.conv2.in_c.is_multiple_of(64) {
                return false;
            }
        }
    }
    get_module().is_some()
}

struct HipConv {
    w_q: GpuBuffer,
    w_scale: Option<GpuBuffer>,
    bias: GpuBuffer,
    precision: GpuTurboVaedPrecision,
    out_c: usize,
    in_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
}

impl HipConv {
    fn upload(
        dev: &Device,
        reord: &[f32],
        bias: &[f32],
        precision: GpuTurboVaedPrecision,
        out_c: usize,
        in_c: usize,
        kt: usize,
        kh: usize,
        kw: usize,
    ) -> Option<Self> {
        let k_total = kt * kh * kw * in_c;
        let (w_q, w_scale) = match precision {
            GpuTurboVaedPrecision::Fp8E4M3 => {
                let (p, s) = encode_fp8_e4m3_rows(reord, out_c, k_total).ok()?;
                (dev.create_u32(&p), Some(dev.create_f32(&s)))
            }
            GpuTurboVaedPrecision::W8A8Int8 => {
                let (p, s) = encode_w8_int8_rows(reord, out_c, k_total).ok()?;
                (dev.create_u32(&p), Some(dev.create_f32(&s)))
            }
            _ => (dev.create_u32(&pack_f16_u32(reord)), None),
        };
        Some(Self {
            w_q,
            w_scale,
            bias: dev.create_f32(bias),
            precision,
            out_c,
            in_c,
            kt,
            kh,
            kw,
        })
    }

    fn from_3d(dev: &Device, c: &Conv3dWeights, precision: GpuTurboVaedPrecision) -> Option<Self> {
        let reord = reorder_conv3d_to_okc(c);
        Self::upload(
            dev, &reord, &c.bias, precision, c.out_c, c.in_c, c.kt, c.kh, c.kw,
        )
    }

    fn from_2d(dev: &Device, c: &Conv2dWeights, precision: GpuTurboVaedPrecision) -> Option<Self> {
        let reord = reorder_conv2d_to_okc(c);
        Self::upload(
            dev, &reord, &c.bias, precision, c.out_c, c.in_c, 1, c.kh, c.kw,
        )
    }

    fn weight_bytes(&self) -> usize {
        self.w_q.byte_len()
            + self.w_scale.as_ref().map_or(0, GpuBuffer::byte_len)
            + self.bias.byte_len()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        dev: &Device,
        m: &'static TurboVaeHipModule,
        x_f16: &GpuBuffer,
        b: usize,
        t: usize,
        in_h: usize,
        in_w: usize,
        upsample2x: bool,
        skip_f16: Option<&GpuBuffer>,
    ) -> Result<GpuBuffer> {
        let out_h = if upsample2x { in_h * 2 } else { in_h };
        let out_w = if upsample2x { in_w * 2 } else { in_w };
        let rows = b * t * out_h * out_w;
        let out_elems_f16 = rows * self.out_c;
        let out = dev.empty_u32(out_elems_f16.div_ceil(2));
        let has_skip = skip_f16.is_some();
        let api = m.api;
        let (m_i, n_i, c_i) = (rows as c_int, self.out_c as c_int, self.in_c as c_int);
        let (t_i, h_i, w_i) = (t as c_int, in_h as c_int, in_w as c_int);
        let (kt_i, kh_i, kw_i) = (self.kt as c_int, self.kh as c_int, self.kw as c_int);
        let skip_handle = skip_f16.unwrap_or(x_f16).handle.clone();

        if self.precision == GpuTurboVaedPrecision::W8A8Int8 {
            let x_elems = (b * t * in_h * in_w * self.in_c) as c_uint;
            let x_scale = dev.empty_f32(1);
            let x_i8 = dev.empty_u32((x_elems as usize).div_ceil(4));
            let f_amax = m.amax_f16_to_scale as usize;
            let ok_a = unsafe {
                launch_hip(
                    dev,
                    &[x_f16.handle.clone()],
                    &x_scale,
                    move |stream, [xp], sp| {
                        let mut px = xp;
                        let mut ps = sp;
                        let mut pn = x_elems;
                        let mut params: [*mut c_void; 3] = [
                            (&mut px as *mut HipDevicePtr).cast(),
                            (&mut ps as *mut HipDevicePtr).cast(),
                            (&mut pn as *mut c_uint).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_amax as HipFunction,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_amax_f16_to_scale failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok_a, "turbovae_amax_f16_to_scale enqueue failed");
            dev.record_launch();

            let f_q = m.quant_f16_to_i8 as usize;
            let total_work = (x_elems / 8) + (x_elems & 7);
            let gx_q = total_work.div_ceil(256).max(1);
            let ok_q = unsafe {
                launch_hip(
                    dev,
                    &[x_f16.handle.clone(), x_scale.handle.clone()],
                    &x_i8,
                    move |stream, [xp, sp], qp| {
                        let mut px = xp;
                        let mut ps = sp;
                        let mut pq = qp;
                        let mut pn = x_elems;
                        let mut params: [*mut c_void; 4] = [
                            (&mut px as *mut HipDevicePtr).cast(),
                            (&mut ps as *mut HipDevicePtr).cast(),
                            (&mut pq as *mut HipDevicePtr).cast(),
                            (&mut pn as *mut c_uint).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_q as HipFunction,
                            gx_q,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_quant_f16_to_i8 failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok_q, "turbovae_quant_f16_to_i8 enqueue failed");
            dev.record_launch();

            let (func, bx, gx) = m
                .w8_convs
                .select(rows, self.out_c, self.in_c, upsample2x, has_skip);
            let f_addr = func as usize;
            let ws_handle = self.w_scale.as_ref().unwrap_or(&self.bias).handle.clone();
            let inputs = [
                x_i8.handle.clone(),
                x_scale.handle.clone(),
                self.w_q.handle.clone(),
                ws_handle,
                self.bias.handle.clone(),
                skip_handle,
            ];
            let ok = unsafe {
                launch_hip(
                    dev,
                    &inputs,
                    &out,
                    move |stream, [xp, xsp, wp, wsp, bp, sp], yp| {
                        let mut p_x = xp;
                        let mut p_xs = xsp;
                        let mut p_w = wp;
                        let mut p_ws = wsp;
                        let mut p_b = bp;
                        let mut p_s = sp;
                        let mut p_y = yp;
                        let mut pm = m_i;
                        let mut pn = n_i;
                        let mut pc = c_i;
                        let mut pt = t_i;
                        let mut ph = h_i;
                        let mut pw = w_i;
                        let mut pkt = kt_i;
                        let mut pkh = kh_i;
                        let mut pkw = kw_i;
                        let mut params: [*mut c_void; 16] = [
                            (&mut p_x as *mut HipDevicePtr).cast(),
                            (&mut p_xs as *mut HipDevicePtr).cast(),
                            (&mut p_w as *mut HipDevicePtr).cast(),
                            (&mut p_ws as *mut HipDevicePtr).cast(),
                            (&mut p_b as *mut HipDevicePtr).cast(),
                            (&mut p_s as *mut HipDevicePtr).cast(),
                            (&mut p_y as *mut HipDevicePtr).cast(),
                            (&mut pm as *mut c_int).cast(),
                            (&mut pn as *mut c_int).cast(),
                            (&mut pc as *mut c_int).cast(),
                            (&mut pt as *mut c_int).cast(),
                            (&mut ph as *mut c_int).cast(),
                            (&mut pw as *mut c_int).cast(),
                            (&mut pkt as *mut c_int).cast(),
                            (&mut pkh as *mut c_int).cast(),
                            (&mut pkw as *mut c_int).cast(),
                        ];
                        let rc = (api.hip_module_launch_kernel)(
                            f_addr as HipFunction,
                            gx.max(1),
                            1,
                            1,
                            bx,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        );
                        if rc != HIP_SUCCESS {
                            return Err(hip_err("turbovae_conv_wmma_w8 launch failed"));
                        }
                        Ok(())
                    },
                )
            };
            ensure!(ok, "turbovae_conv_wmma_w8 enqueue failed");
            dev.record_launch();
            return Ok(out);
        }

        let fn_set = if self.precision == GpuTurboVaedPrecision::Fp8E4M3 {
            &m.fp8_convs
        } else {
            &m.f16_convs
        };
        let (func, bx, gx) = fn_set.select(rows, self.out_c, self.in_c, upsample2x, has_skip);
        let f_addr = func as usize;
        let ws_handle = self.w_scale.as_ref().unwrap_or(&self.bias).handle.clone();
        let inputs = [
            x_f16.handle.clone(),
            self.w_q.handle.clone(),
            ws_handle,
            self.bias.handle.clone(),
            skip_handle,
        ];
        let ok = unsafe {
            launch_hip(
                dev,
                &inputs,
                &out,
                move |stream, [xp, wp, wsp, bp, sp], yp| {
                    let mut p_x = xp;
                    let mut p_w = wp;
                    let mut p_ws = wsp;
                    let mut p_b = bp;
                    let mut p_s = sp;
                    let mut p_y = yp;
                    let mut pm = m_i;
                    let mut pn = n_i;
                    let mut pc = c_i;
                    let mut pt = t_i;
                    let mut ph = h_i;
                    let mut pw = w_i;
                    let mut pkt = kt_i;
                    let mut pkh = kh_i;
                    let mut pkw = kw_i;
                    let mut params: [*mut c_void; 15] = [
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut p_w as *mut HipDevicePtr).cast(),
                        (&mut p_ws as *mut HipDevicePtr).cast(),
                        (&mut p_b as *mut HipDevicePtr).cast(),
                        (&mut p_s as *mut HipDevicePtr).cast(),
                        (&mut p_y as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pn as *mut c_int).cast(),
                        (&mut pc as *mut c_int).cast(),
                        (&mut pt as *mut c_int).cast(),
                        (&mut ph as *mut c_int).cast(),
                        (&mut pw as *mut c_int).cast(),
                        (&mut pkt as *mut c_int).cast(),
                        (&mut pkh as *mut c_int).cast(),
                        (&mut pkw as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_addr as HipFunction,
                        gx.max(1),
                        1,
                        1,
                        bx,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("turbovae_conv_wmma launch failed"));
                    }
                    Ok(())
                },
            )
        };
        ensure!(ok, "turbovae_conv_wmma enqueue failed");
        dev.record_launch();
        Ok(out)
    }
}

struct HipResNet {
    conv1: HipConv,
    conv2: HipConv,
    shortcut: Option<HipConv>,
    use_relu: bool,
    norm3_eps: f32,
}

impl HipResNet {
    fn from_host(
        dev: &Device,
        r: &ResNet3dWeights,
        precision: GpuTurboVaedPrecision,
    ) -> Option<Self> {
        let shortcut = match r.conv_shortcut.as_ref() {
            Some(c) => Some(HipConv::from_3d(dev, c, precision)?),
            None => None,
        };
        Some(Self {
            conv1: HipConv::from_3d(dev, &r.conv1, precision)?,
            conv2: HipConv::from_3d(dev, &r.conv2, precision)?,
            shortcut,
            use_relu: r.use_relu_before_conv1,
            norm3_eps: r.norm3_eps,
        })
    }

    fn weight_bytes(&self) -> usize {
        self.conv1.weight_bytes()
            + self.conv2.weight_bytes()
            + self.shortcut.as_ref().map_or(0, HipConv::weight_bytes)
    }
}

struct HipUpBlock {
    conv_in: Option<HipResNet>,
    resample: Option<(HipConv, Option<HipConv>)>,
    resnets: Vec<HipResNet>,
}

impl HipUpBlock {
    fn weight_bytes(&self) -> usize {
        self.conv_in.as_ref().map_or(0, HipResNet::weight_bytes)
            + self.resample.as_ref().map_or(0, |(c2, tc)| {
                c2.weight_bytes() + tc.as_ref().map_or(0, HipConv::weight_bytes)
            })
            + self
                .resnets
                .iter()
                .map(HipResNet::weight_bytes)
                .sum::<usize>()
    }
}

pub struct HipTurboVaedWmma {
    dev: Arc<Device>,
    module: &'static TurboVaeHipModule,
    config: Magi2TurboVaedConfig,
    conv_in: HipConv,
    mid_resnets: Vec<HipResNet>,
    up_blocks: Vec<HipUpBlock>,
    conv_out: HipConv,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl HipTurboVaedWmma {
    pub fn try_new(
        dev: Arc<Device>,
        cpu: &Magi2TurboVaed,
        precision: GpuTurboVaedPrecision,
    ) -> Option<Self> {
        if !is_supported(&dev, cpu, precision) {
            return None;
        }
        let module = get_module()?;
        let conv_in = HipConv::from_3d(&dev, &cpu.weights.conv_in, precision)?;
        let mut mid_resnets = Vec::with_capacity(cpu.weights.mid_resnets.len());
        for r in &cpu.weights.mid_resnets {
            mid_resnets.push(HipResNet::from_host(&dev, r, precision)?);
        }
        let mut up_blocks = Vec::with_capacity(cpu.weights.up_blocks.len());
        for u in &cpu.weights.up_blocks {
            let conv_in_u = match u.conv_in.as_ref() {
                Some(r) => Some(HipResNet::from_host(&dev, r, precision)?),
                None => None,
            };
            let resample = match u.upsampler.as_ref() {
                Some(us) => {
                    let c2 = HipConv::from_2d(&dev, &us.resample_conv, precision)?;
                    let tc = match us.time_conv.as_ref() {
                        Some(c) => Some(HipConv::from_3d(&dev, c, precision)?),
                        None => None,
                    };
                    Some((c2, tc))
                }
                None => None,
            };
            let mut resnets = Vec::with_capacity(u.resnets.len());
            for r in &u.resnets {
                resnets.push(HipResNet::from_host(&dev, r, precision)?);
            }
            up_blocks.push(HipUpBlock {
                conv_in: conv_in_u,
                resample,
                resnets,
            });
        }
        let conv_out = HipConv::from_3d(&dev, &cpu.weights.conv_out, precision)?;
        Some(Self {
            dev,
            module,
            config: cpu.config.clone(),
            conv_in,
            mid_resnets,
            up_blocks,
            conv_out,
            mean: cpu.weights.mean.clone(),
            std: cpu.weights.std.clone(),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.conv_in.weight_bytes()
            + self
                .mid_resnets
                .iter()
                .map(HipResNet::weight_bytes)
                .sum::<usize>()
            + self
                .up_blocks
                .iter()
                .map(HipUpBlock::weight_bytes)
                .sum::<usize>()
            + self.conv_out.weight_bytes()
    }

    fn rmsnorm_act_f16(
        &self,
        x_f16: &GpuBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
        act_mode: u32,
    ) -> Result<GpuBuffer> {
        let out = self.dev.empty_u32((rows * cols).div_ceil(2));
        let api = self.module.api;
        let f_addr = self.module.rmsnorm_act_f16 as usize;
        let gx = rows.div_ceil(8).max(1) as c_uint;
        let (rows_u, cols_u, mode_u) = (rows as c_uint, cols as c_uint, act_mode as c_uint);
        let inputs = [x_f16.handle.clone()];
        let ok = unsafe {
            launch_hip(&self.dev, &inputs, &out, move |stream, [xp], yp| {
                let mut p_x = xp;
                let mut p_y = yp;
                let mut pr = rows_u;
                let mut pc = cols_u;
                let mut pe = eps;
                let mut pm = mode_u;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut pr as *mut c_uint).cast(),
                    (&mut pc as *mut c_uint).cast(),
                    (&mut pe as *mut f32).cast(),
                    (&mut pm as *mut c_uint).cast(),
                ];
                let rc = (api.hip_module_launch_kernel)(
                    f_addr as HipFunction,
                    gx,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if rc != HIP_SUCCESS {
                    return Err(hip_err("turbovae_rmsnorm_act_cl_f16 launch failed"));
                }
                Ok(())
            })
        };
        ensure!(ok, "turbovae_rmsnorm_act_cl_f16 enqueue failed");
        self.dev.record_launch();
        Ok(out)
    }

    fn resnet(
        &self,
        inputs: &GpuBuffer,
        b: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        res: &HipResNet,
    ) -> Result<GpuBuffer> {
        let rows = b * t * h * w;
        let act1 = if res.use_relu { 2u32 } else { 1u32 };
        let n1 = self.rmsnorm_act_f16(inputs, rows, c, 1e-8, act1)?;
        let h1 = res
            .conv1
            .forward(&self.dev, self.module, &n1, b, t, h, w, false, None)?;
        let out_c = res.conv1.out_c;
        let n2 = self.rmsnorm_act_f16(&h1, rows, out_c, 1e-8, 1u32)?;
        let skip_buf = if let Some(sc) = &res.shortcut {
            let ns = self.rmsnorm_act_f16(inputs, rows, c, res.norm3_eps, 0u32)?;
            sc.forward(&self.dev, self.module, &ns, b, t, h, w, false, None)?
        } else {
            inputs.clone()
        };
        res.conv2.forward(
            &self.dev,
            self.module,
            &n2,
            b,
            t,
            h,
            w,
            false,
            Some(&skip_buf),
        )
    }

    fn decode_chunk(
        &self,
        z: &[f32],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        is_first_chunk: bool,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let profile = std::env::var_os("DUBU_MAGI2_PROFILE").is_some();
        let sync_ms = |t0: std::time::Instant, dev: &Device, label: &str| {
            if profile {
                let _ = cubecl::future::block_on(dev.client.sync());
                eprintln!(
                    "  [turbovae-wmma] {label}: {:.2} ms",
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        };

        let api = self.module.api;
        let in_c = self.config.latent_channels;
        let z_ncthw = self.dev.create_f32(z);
        let total_in = b * in_c * t * h * w;
        let x_cl = self.dev.empty_u32(total_in.div_ceil(2));
        let f_in = self.module.ncthw_to_cl_f16 as usize;
        let (tot_u, ch_u, sp_u) = (total_in as c_uint, in_c as c_uint, (t * h * w) as c_uint);
        let ok_in = unsafe {
            launch_hip(
                &self.dev,
                &[z_ncthw.handle.clone()],
                &x_cl,
                move |stream, [zp], xp| {
                    let mut p_z = zp;
                    let mut p_x = xp;
                    let mut pt = tot_u;
                    let mut pc = ch_u;
                    let mut ps = sp_u;
                    let mut params: [*mut c_void; 5] = [
                        (&mut p_z as *mut HipDevicePtr).cast(),
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut pt as *mut c_uint).cast(),
                        (&mut pc as *mut c_uint).cast(),
                        (&mut ps as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_in as HipFunction,
                        tot_u.div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("turbovae_ncthw_f32_to_cl_f16 launch failed"));
                    }
                    Ok(())
                },
            )
        };
        ensure!(ok_in, "turbovae_ncthw_f32_to_cl_f16 enqueue failed");
        self.dev.record_launch();

        let t_stage = std::time::Instant::now();
        let mut x = self
            .conv_in
            .forward(&self.dev, self.module, &x_cl, b, t, h, w, false, None)?;
        let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (self.conv_in.out_c, t, h, w);
        for res in &self.mid_resnets {
            x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res)?;
        }
        sync_ms(t_stage, &self.dev, "conv_in+mid");

        for (bi, up) in self.up_blocks.iter().enumerate() {
            let tb = std::time::Instant::now();
            if let Some(res_in) = &up.conv_in {
                x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res_in)?;
                cur_c = res_in.conv2.out_c;
            }
            if let Some((c2, tc_opt)) = &up.resample {
                if let Some(tc) = tc_opt {
                    let y = tc.forward(
                        &self.dev,
                        self.module,
                        &x,
                        b,
                        cur_t,
                        cur_h,
                        cur_w,
                        false,
                        None,
                    )?;
                    let drop = usize::from(is_first_chunk);
                    let next_t = cur_t * 2 - drop;
                    let total_t = b * cur_c * next_t * cur_h * cur_w;
                    let zt = self.dev.empty_u32(total_t.div_ceil(2));
                    let total_v4 = (total_t / 4) as c_uint;
                    let ch_v4 = (cur_c / 4) as c_uint;
                    let (it_u, ot_u, hw_u, d_u) = (
                        cur_t as c_uint,
                        next_t as c_uint,
                        (cur_h * cur_w) as c_uint,
                        drop as c_uint,
                    );
                    let f_tu = self.module.time_upsample_f16 as usize;
                    let ok_tu = unsafe {
                        launch_hip(
                            &self.dev,
                            &[y.handle.clone()],
                            &zt,
                            move |stream, [yp], op| {
                                let mut p_y = yp;
                                let mut p_o = op;
                                let mut ptv = total_v4;
                                let mut pcv = ch_v4;
                                let mut pit = it_u;
                                let mut pot = ot_u;
                                let mut phw = hw_u;
                                let mut pd = d_u;
                                let mut params: [*mut c_void; 8] = [
                                    (&mut p_y as *mut HipDevicePtr).cast(),
                                    (&mut p_o as *mut HipDevicePtr).cast(),
                                    (&mut ptv as *mut c_uint).cast(),
                                    (&mut pcv as *mut c_uint).cast(),
                                    (&mut pit as *mut c_uint).cast(),
                                    (&mut pot as *mut c_uint).cast(),
                                    (&mut phw as *mut c_uint).cast(),
                                    (&mut pd as *mut c_uint).cast(),
                                ];
                                let rc = (api.hip_module_launch_kernel)(
                                    f_tu as HipFunction,
                                    total_v4.div_ceil(256).max(1),
                                    1,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    params.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                );
                                if rc != HIP_SUCCESS {
                                    return Err(hip_err(
                                        "turbovae_time_upsample_cl_f16 launch failed",
                                    ));
                                }
                                Ok(())
                            },
                        )
                    };
                    ensure!(ok_tu, "turbovae_time_upsample_cl_f16 enqueue failed");
                    self.dev.record_launch();
                    x = zt;
                    cur_t = next_t;
                }
                x = c2.forward(
                    &self.dev,
                    self.module,
                    &x,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    true,
                    None,
                )?;
                cur_c = c2.out_c;
                cur_h *= 2;
                cur_w *= 2;
            }
            for res in &up.resnets {
                x = self.resnet(&x, b, cur_c, cur_t, cur_h, cur_w, res)?;
            }
            sync_ms(
                tb,
                &self.dev,
                &format!("up_block[{bi}] c={cur_c} t={cur_t} {cur_h}x{cur_w}"),
            );
        }

        let t_out = std::time::Instant::now();
        let rows = b * cur_t * cur_h * cur_w;
        x = self.rmsnorm_act_f16(&x, rows, cur_c, 1e-8, 1u32)?;
        x = self.conv_out.forward(
            &self.dev,
            self.module,
            &x,
            b,
            cur_t,
            cur_h,
            cur_w,
            false,
            None,
        )?;

        let p = self.config.patch_size;
        let out_c = self.conv_out.out_c / (p * p);
        let nh = cur_h * p;
        let nw = cur_w * p;
        let total_p = b * out_c * cur_t * nh * nw;
        let out = self.dev.empty_f32(total_p);
        let f_up = self.module.unpatchify_cl_f16 as usize;
        let (tp_u, oc_u, t_u, h_u, w_u, p_u) = (
            total_p as c_uint,
            out_c as c_uint,
            cur_t as c_uint,
            cur_h as c_uint,
            cur_w as c_uint,
            p as c_uint,
        );
        let ok_up = unsafe {
            launch_hip(
                &self.dev,
                &[x.handle.clone()],
                &out,
                move |stream, [xp], op| {
                    let mut p_x = xp;
                    let mut p_o = op;
                    let mut ptp = tp_u;
                    let mut poc = oc_u;
                    let mut pt = t_u;
                    let mut ph = h_u;
                    let mut pw = w_u;
                    let mut pp = p_u;
                    let mut params: [*mut c_void; 8] = [
                        (&mut p_x as *mut HipDevicePtr).cast(),
                        (&mut p_o as *mut HipDevicePtr).cast(),
                        (&mut ptp as *mut c_uint).cast(),
                        (&mut poc as *mut c_uint).cast(),
                        (&mut pt as *mut c_uint).cast(),
                        (&mut ph as *mut c_uint).cast(),
                        (&mut pw as *mut c_uint).cast(),
                        (&mut pp as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_up as HipFunction,
                        tp_u.div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err(
                            "turbovae_unpatchify_cl_f16_to_ncthw_f32 launch failed",
                        ));
                    }
                    Ok(())
                },
            )
        };
        ensure!(
            ok_up,
            "turbovae_unpatchify_cl_f16_to_ncthw_f32 enqueue failed"
        );
        self.dev.record_launch();
        sync_ms(t_out, &self.dev, "conv_out+unpatchify");

        let host = self
            .dev
            .read_f32(&out)
            .map_err(|e| anyhow::anyhow!("read_f32 turbovae hip_wmma: {e}"))?;
        Ok((host, out_c, cur_t, nh, nw))
    }

    pub fn decode(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let mut chunks: Vec<(Vec<f32>, usize)> = Vec::new();
        let (oc, out_t, oh, ow) = self.decode_chunked_with_callback(
            latents,
            b,
            frames,
            h,
            w,
            |_, pixels, _, chunk_t, _, _| {
                chunks.push((pixels, chunk_t));
                Ok(())
            },
        )?;
        let out = concat_time(&chunks, b, oc, oh, ow);
        Ok((out, oc, out_t, oh, ow))
    }

    pub fn decode_chunked_with_callback<F>(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
        mut on_chunk: F,
    ) -> Result<(usize, usize, usize, usize)>
    where
        F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
    {
        super::decode_sliding_chunks(
            &self.config,
            &self.mean,
            &self.std,
            latents,
            b,
            frames,
            h,
            w,
            |sub, b, sub_t, h, w, is_first| self.decode_chunk(sub, b, sub_t, h, w, is_first),
            &mut on_chunk,
        )
    }
}
