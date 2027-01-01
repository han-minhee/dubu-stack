//! Self-contained RDNA 3 / 3.5 / 4 (`gfx11*` and `gfx120*`) HIPRTC kernels for peak-speed
//! diffusion `W8A8` pure-`i32` INT8 WMMA (`118 TOPS` on `gfx1151`, 2 WGs/CU) and native
//! `FP8 E4M3FN -> FP16` WMMA (branchless register decode, zero LDS LUT bank conflicts).

use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::OnceLock;

use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};

use dubu_kernels::kernels::hiprtc::ffi::{
    self, HIP_SUCCESS, HipApi, HipDevicePtr, HipFunction, HipModule, HipStream,
};
use dubu_kernels::kernels::hiprtc::{can_use_hiprtc, hiprtc_gemm_enabled};
use dubu_kernels::kernels::{Device, GpuBuffer};

const DIFFUSION_HIPRTC_SRC: &str = include_str!("hiprtc.hip");

struct DiffusionHiprtc {
    api: &'static HipApi,
    _module: HipModule,
    funcs: HashMap<&'static str, HipFunction>,
}

// SAFETY: `HipApi` and loaded `HipModule`/`HipFunction` handles are immutable and thread-safe.
unsafe impl Send for DiffusionHiprtc {}
unsafe impl Sync for DiffusionHiprtc {}

impl DiffusionHiprtc {
    fn init() -> Result<Self, String> {
        let api = ffi::get_api().ok_or_else(|| "hiprtc unavailable".to_owned())?;
        let arch = ffi::detect_gfx_arch()
            .ok_or_else(|| "could not detect AMD gfx arch for diffusion hiprtc".to_owned())?;
        // Strictly allow RDNA 3 / 3.5 (`gfx11*`) and RDNA 4 (`gfx120*`); exclude
        // forward `gfx1250+` (no WMMA) and CDNA (`gfx94*`/`gfx95*`).
        if !(arch.starts_with("gfx11") || arch.starts_with("gfx120")) {
            return Err(format!(
                "diffusion hiprtc requires gfx11*/gfx120*, got {arch}"
            ));
        }
        let hsaco = api.compile_hsaco(DIFFUSION_HIPRTC_SRC, "dubu_diffusion.hip", &arch)?;
        let mut module: HipModule = std::ptr::null_mut();
        let rc =
            unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
        if rc != HIP_SUCCESS || module.is_null() {
            return Err(format!("hipModuleLoadData failed ({rc})"));
        }
        let names = [
            "cvt_f32_to_f16_vec4_diff",
            "quant_per_row_i8_w32",
            "hadamard_quant_per_row_i8_w32",
            "gemm_w8a8_per_row_128x128_bk64_i8",
            "gemm_w8a8_per_row_64x128_bk64_i8",
            "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
            "gemm_fp8_e4m3_128x128_bk64_f16",
            "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
        ];
        let mut funcs = HashMap::with_capacity(names.len());
        for name in names {
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: HipFunction = std::ptr::null_mut();
            let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
            if frc != HIP_SUCCESS || f.is_null() {
                return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
            }
            funcs.insert(name, f);
        }
        tracing::info!(
            "diffusion hiprtc initialized for {arch} ({} kernels)",
            funcs.len()
        );
        Ok(Self {
            api,
            _module: module,
            funcs,
        })
    }

    unsafe fn launch(
        &self,
        stream: HipStream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), ServerError> {
        let Some(&func) = self.funcs.get(name) else {
            return Err(hiprtc_err("missing diffusion hiprtc kernel"));
        };
        let rc = unsafe {
            (self.api.hip_module_launch_kernel)(
                func,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                smem_bytes as c_uint,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc == HIP_SUCCESS {
            Ok(())
        } else {
            Err(hiprtc_err(
                "hipModuleLaunchKernel failed in diffusion hiprtc",
            ))
        }
    }
}

fn hiprtc_err(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: Default::default(),
    }
}

fn runtime() -> Option<&'static DiffusionHiprtc> {
    static RT: OnceLock<Option<DiffusionHiprtc>> = OnceLock::new();
    RT.get_or_init(|| match DiffusionHiprtc::init() {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("diffusion hiprtc unavailable (using portable fallback): {err}");
            None
        }
    })
    .as_ref()
}

fn ready(dev: &Device) -> Option<&'static DiffusionHiprtc> {
    if !hiprtc_gemm_enabled() || !can_use_hiprtc(dev) {
        return None;
    }
    runtime()
}

fn enqueue_ext<const N: usize, const M: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    outputs: &[Handle; M],
    launch: impl FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let ok = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("diffusion hiprtc disallowed during capture"));
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("diffusion hiprtc received null pointer"));
                }
                launch(stream.cast(), ins, outs)
            },
        )
    }
    .is_ok();
    if ok {
        dev.record_launch();
    }
    ok
}

pub fn try_cvt_f32_to_f16(
    dev: &Device,
    src: &GpuBuffer,
    dst_f16_buf: &GpuBuffer,
    total_elems: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if total_elems == 0 || !total_elems.is_multiple_of(4) {
        return false;
    }
    let Ok(n_vec4) = u32::try_from(total_elems / 4) else {
        return false;
    };
    let grid_x = n_vec4.div_ceil(256).max(1);
    enqueue_ext(
        dev,
        &[src.handle.clone()],
        &[dst_f16_buf.handle.clone()],
        move |stream, [p_src], [p_dst]| {
            let mut s = p_src;
            let mut d = p_dst;
            let mut n = n_vec4;
            let mut params: [*mut c_void; 3] = [
                (&mut s as *mut HipDevicePtr).cast(),
                (&mut d as *mut HipDevicePtr).cast(),
                (&mut n as *mut u32).cast(),
            ];
            unsafe {
                rt.launch(
                    stream,
                    "cvt_f32_to_f16_vec4_diff",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }
        },
    )
}

pub fn try_quant_per_row_i8(
    dev: &Device,
    x: &GpuBuffer,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if rows == 0 || cols == 0 || !cols.is_multiple_of(4) || rows > u32::MAX as usize {
        return false;
    }
    let k_i32 = cols as c_int;
    let grid_x = rows as u32;
    enqueue_ext(
        dev,
        &[x.handle.clone()],
        &[x_i8.handle.clone(), x_scales.handle.clone()],
        move |stream, [p_x], [p_xi8, p_xsc]| {
            let mut px = p_x;
            let mut pq = p_xi8;
            let mut ps = p_xsc;
            let mut pk = k_i32;
            let mut params: [*mut c_void; 4] = [
                (&mut px as *mut HipDevicePtr).cast(),
                (&mut pq as *mut HipDevicePtr).cast(),
                (&mut ps as *mut HipDevicePtr).cast(),
                (&mut pk as *mut c_int).cast(),
            ];
            unsafe {
                rt.launch(
                    stream,
                    "quant_per_row_i8_w32",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }
        },
    )
}

pub fn try_hadamard_quant_per_row_i8(
    dev: &Device,
    x: &GpuBuffer,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if rows == 0
        || cols == 0
        || cols > 16384
        || !matches!(group_size, 16 | 64 | 256)
        || !cols.is_multiple_of(256)
    {
        return false;
    }
    let use_bf16 = cols > 4096;
    let row_smem = if use_bf16 { cols * 2 } else { cols * 4 };
    let smem_bytes = (32 + row_smem) as u32;
    if (smem_bytes as usize) > dev.profile.max_shared_mem_bytes {
        return false;
    }
    let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
    let k_i32 = cols as c_int;
    let g_i32 = group_size as c_int;
    let bf16_i32 = i32::from(use_bf16) as c_int;
    let grid_x = rows as u32;
    enqueue_ext(
        dev,
        &[x.handle.clone()],
        &[x_i8.handle.clone(), x_scales.handle.clone()],
        move |stream, [p_x], [p_xi8, p_xsc]| {
            let mut px = p_x;
            let mut pq = p_xi8;
            let mut ps = p_xsc;
            let mut pk = k_i32;
            let mut pg = g_i32;
            let mut pinv = inv_sqrt_g;
            let mut pbf = bf16_i32;
            let mut params: [*mut c_void; 7] = [
                (&mut px as *mut HipDevicePtr).cast(),
                (&mut pq as *mut HipDevicePtr).cast(),
                (&mut ps as *mut HipDevicePtr).cast(),
                (&mut pk as *mut c_int).cast(),
                (&mut pg as *mut c_int).cast(),
                (&mut pinv as *mut f32).cast(),
                (&mut pbf as *mut c_int).cast(),
            ];
            unsafe {
                rt.launch(
                    stream,
                    "hadamard_quant_per_row_i8_w32",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    smem_bytes,
                    &mut params,
                )
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w8a8_per_row_i8(
    dev: &Device,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    w_i8: &GpuBuffer,
    w_scales: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 16 || !cols.is_multiple_of(64) || cols > 131_072 {
        return false;
    }
    let (kname, grid_x) = if batch <= 64 {
        (
            "gemm_w8a8_per_row_64x128_bk64_i8",
            (batch.div_ceil(64) * rows.div_ceil(128)) as u32,
        )
    } else {
        (
            "gemm_w8a8_per_row_128x128_bk64_i8",
            (batch.div_ceil(128) * rows.div_ceil(128)) as u32,
        )
    };
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    if let Some(b_buf) = bias {
        enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                w_i8.handle.clone(),
                w_scales.handle.clone(),
                b_buf.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pw, pws, pb], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab = pb;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe { rt.launch(stream, kname, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
            },
        )
    } else {
        enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                w_i8.handle.clone(),
                w_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pw, pws], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe { rt.launch(stream, kname, (grid_x, 1, 1), (256, 1, 1), 0, &mut params) }
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w8a8_per_row_gate_up_swiglu_i8(
    dev: &Device,
    x_i8: &GpuBuffer,
    x_scales: &GpuBuffer,
    g_i8: &GpuBuffer,
    g_scales: &GpuBuffer,
    g_bias: Option<&GpuBuffer>,
    u_i8: &GpuBuffer,
    u_scales: &GpuBuffer,
    u_bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 32 || !cols.is_multiple_of(64) || cols > 131_072 {
        return false;
    }
    let grid_x = (batch.div_ceil(128) * rows.div_ceil(64)) as u32;
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    match (g_bias, u_bias) {
        (None, None) => enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                g_i8.handle.clone(),
                g_scales.handle.clone(),
                u_i8.handle.clone(),
                u_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pg, pgs, pu, pus], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb: HipDevicePtr = std::ptr::null_mut();
                let mut au = pu;
                let mut aus = pus;
                let mut aub: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        (Some(gb), Some(ub)) => enqueue_ext(
            dev,
            &[
                x_i8.handle.clone(),
                x_scales.handle.clone(),
                g_i8.handle.clone(),
                g_scales.handle.clone(),
                gb.handle.clone(),
                u_i8.handle.clone(),
                u_scales.handle.clone(),
                ub.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pxs, pg, pgs, pgb, pu, pus, pub_], [py]| {
                let mut ax = px;
                let mut axs = pxs;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb = pgb;
                let mut au = pu;
                let mut aus = pus;
                let mut aub = pub_;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut axs as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_w8a8_per_row_gate_up_swiglu_128x64_bk64_i8",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_fp8_e4m3_f16(
    dev: &Device,
    x_f16: &GpuBuffer,
    w_fp8: &GpuBuffer,
    w_scales: &GpuBuffer,
    bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 16 || !cols.is_multiple_of(64) {
        return false;
    }
    let grid_x = (batch.div_ceil(128) * rows.div_ceil(128)) as u32;
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    let pr_i = i32::from(per_row_scale) as c_int;
    if let Some(b_buf) = bias {
        enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                w_fp8.handle.clone(),
                w_scales.handle.clone(),
                b_buf.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pw, pws, pb], [py]| {
                let mut ax = px;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab = pb;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_128x128_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        )
    } else {
        enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                w_fp8.handle.clone(),
                w_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pw, pws], [py]| {
                let mut ax = px;
                let mut aw = pw;
                let mut aws = pws;
                let mut ab: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 9] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut aw as *mut HipDevicePtr).cast(),
                    (&mut aws as *mut HipDevicePtr).cast(),
                    (&mut ab as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_128x128_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_fp8_e4m3_gate_up_swiglu_f16(
    dev: &Device,
    x_f16: &GpuBuffer,
    g_fp8: &GpuBuffer,
    g_scales: &GpuBuffer,
    g_bias: Option<&GpuBuffer>,
    u_fp8: &GpuBuffer,
    u_scales: &GpuBuffer,
    u_bias: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    per_row_scale: bool,
) -> bool {
    let Some(rt) = ready(dev) else {
        return false;
    };
    if batch < 16 || rows < 32 || !cols.is_multiple_of(64) {
        return false;
    }
    let grid_x = (batch.div_ceil(128) * rows.div_ceil(64)) as u32;
    let m_i = batch as c_int;
    let n_i = rows as c_int;
    let k_i = cols as c_int;
    let pr_i = i32::from(per_row_scale) as c_int;
    match (g_bias, u_bias) {
        (None, None) => enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                g_fp8.handle.clone(),
                g_scales.handle.clone(),
                u_fp8.handle.clone(),
                u_scales.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pg, pgs, pu, pus], [py]| {
                let mut ax = px;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb: HipDevicePtr = std::ptr::null_mut();
                let mut au = pu;
                let mut aus = pus;
                let mut aub: HipDevicePtr = std::ptr::null_mut();
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        (Some(gb), Some(ub)) => enqueue_ext(
            dev,
            &[
                x_f16.handle.clone(),
                g_fp8.handle.clone(),
                g_scales.handle.clone(),
                gb.handle.clone(),
                u_fp8.handle.clone(),
                u_scales.handle.clone(),
                ub.handle.clone(),
            ],
            &[out.handle.clone()],
            move |stream, [px, pg, pgs, pgb, pu, pus, pub_], [py]| {
                let mut ax = px;
                let mut ag = pg;
                let mut ags = pgs;
                let mut agb = pgb;
                let mut au = pu;
                let mut aus = pus;
                let mut aub = pub_;
                let mut ay = py;
                let mut am = m_i;
                let mut an = n_i;
                let mut ak = k_i;
                let mut apr = pr_i;
                let mut params: [*mut c_void; 12] = [
                    (&mut ax as *mut HipDevicePtr).cast(),
                    (&mut ag as *mut HipDevicePtr).cast(),
                    (&mut ags as *mut HipDevicePtr).cast(),
                    (&mut agb as *mut HipDevicePtr).cast(),
                    (&mut au as *mut HipDevicePtr).cast(),
                    (&mut aus as *mut HipDevicePtr).cast(),
                    (&mut aub as *mut HipDevicePtr).cast(),
                    (&mut ay as *mut HipDevicePtr).cast(),
                    (&mut am as *mut c_int).cast(),
                    (&mut an as *mut c_int).cast(),
                    (&mut ak as *mut c_int).cast(),
                    (&mut apr as *mut c_int).cast(),
                ];
                unsafe {
                    rt.launch(
                        stream,
                        "gemm_fp8_e4m3_gate_up_swiglu_128x64_bk64_f16",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }
            },
        ),
        _ => false,
    }
}
