//! Command-line interface and interactive TUI for the DUBU inference stack.

mod args;
mod cmd;
mod fit;
mod onboarding;
mod output;
mod server_client;
#[cfg(feature = "tui")]
mod tui;

#[cfg(all(feature = "bench", feature = "diffusion"))]
use crate::cmd::bench_media;
#[cfg(feature = "bench")]
use crate::cmd::eval;
#[cfg(feature = "serve")]
use crate::cmd::serve;
use crate::cmd::{admin, info, run, setup};

use std::io::IsTerminal;
use std::path::PathBuf;

#[cfg(target_os = "macos")]
mod macos_alloc {
    use core::ffi::{c_int, c_long, c_void};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const LARGE_THRESHOLD: usize = 256 * 1024;
    const FALLBACK_SLOTS: usize = 256;
    const PROT_READ: c_int = 0x01;
    const PROT_WRITE: c_int = 0x02;
    const MAP_PRIVATE: c_int = 0x0002;
    const MAP_ANON: c_int = 0x1000;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const SC_PAGESIZE: c_int = 29;

    static FALLBACK_LOCK: AtomicBool = AtomicBool::new(false);
    static FALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);
    static FALLBACK_PTRS: [AtomicUsize; FALLBACK_SLOTS] =
        [const { AtomicUsize::new(0) }; FALLBACK_SLOTS];

    struct FallbackGuard;

    impl FallbackGuard {
        fn lock() -> Self {
            while FALLBACK_LOCK
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                core::hint::spin_loop();
            }
            Self
        }
    }

    impl Drop for FallbackGuard {
        fn drop(&mut self) {
            FALLBACK_LOCK.store(false, Ordering::Release);
        }
    }

    fn record_fallback(ptr: *mut u8) -> bool {
        let addr = ptr as usize;
        if addr == 0 {
            return false;
        }
        let _g = FallbackGuard::lock();
        for slot in &FALLBACK_PTRS {
            if slot.load(Ordering::Relaxed) == 0 {
                slot.store(addr, Ordering::Relaxed);
                FALLBACK_COUNT.fetch_add(1, Ordering::Release);
                return true;
            }
        }
        false
    }

    fn take_fallback(ptr: *mut u8) -> bool {
        if FALLBACK_COUNT.load(Ordering::Acquire) == 0 {
            return false;
        }
        let addr = ptr as usize;
        let _g = FallbackGuard::lock();
        for slot in &FALLBACK_PTRS {
            if slot.load(Ordering::Relaxed) == addr {
                slot.store(0, Ordering::Relaxed);
                FALLBACK_COUNT.fetch_sub(1, Ordering::Release);
                return true;
            }
        }
        false
    }

    fn has_fallback(ptr: *mut u8) -> bool {
        if FALLBACK_COUNT.load(Ordering::Acquire) == 0 {
            return false;
        }
        let addr = ptr as usize;
        let _g = FallbackGuard::lock();
        FALLBACK_PTRS
            .iter()
            .any(|slot| slot.load(Ordering::Relaxed) == addr)
    }

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn sysconf(name: c_int) -> c_long;
    }

    fn page_size() -> usize {
        static PAGE: OnceLock<usize> = OnceLock::new();
        *PAGE.get_or_init(|| {
            let n = unsafe { sysconf(SC_PAGESIZE) };
            if n > 0 { n as usize } else { 16384 }
        })
    }

    fn use_mmap(layout: Layout) -> bool {
        layout.size() >= LARGE_THRESHOLD && layout.align() <= page_size()
    }

    fn mmap_len(size: usize) -> Option<usize> {
        let p = page_size();
        size.checked_add(p - 1).map(|n| n & !(p - 1))
    }

    /// Bypasses macOS libmalloc's dirty `Malloc Large (empty)` retention cache by mapping
    /// allocations >= 256 KiB directly with anonymous `mmap` and returning them immediately
    /// via `munmap` on drop. Any `mmap` failure that falls back to `System` is recorded in a
    /// lock-free fixed table so `dealloc`/`realloc` never pass a `System` pointer to `munmap`.
    pub struct MmapLargeAlloc;

    unsafe impl GlobalAlloc for MmapLargeAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if use_mmap(layout)
                && let Some(len) = mmap_len(layout.size())
            {
                let ptr = unsafe {
                    mmap(
                        core::ptr::null_mut(),
                        len,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON,
                        -1,
                        0,
                    )
                };
                if ptr != MAP_FAILED {
                    return ptr.cast::<u8>();
                }
                let fb = unsafe { System.alloc(layout) };
                if fb.is_null() {
                    return fb;
                }
                if record_fallback(fb) {
                    return fb;
                }
                unsafe { System.dealloc(fb, layout) };
                return core::ptr::null_mut();
            }
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if use_mmap(layout) {
                // Anonymous mmap pages are guaranteed zero-filled by the kernel; on fallback we
                // must explicitly zero because `alloc` uses `System::alloc`.
                if let Some(len) = mmap_len(layout.size()) {
                    let ptr = unsafe {
                        mmap(
                            core::ptr::null_mut(),
                            len,
                            PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON,
                            -1,
                            0,
                        )
                    };
                    if ptr != MAP_FAILED {
                        return ptr.cast::<u8>();
                    }
                    let fb = unsafe { System.alloc_zeroed(layout) };
                    if fb.is_null() {
                        return fb;
                    }
                    if record_fallback(fb) {
                        return fb;
                    }
                    unsafe { System.dealloc(fb, layout) };
                    return core::ptr::null_mut();
                }
            }
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            if use_mmap(layout)
                && !take_fallback(ptr)
                && let Some(len) = mmap_len(layout.size())
            {
                unsafe {
                    munmap(ptr.cast(), len);
                }
                return;
            }
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let was_mmap_layout = use_mmap(layout);
            let old_fallback = was_mmap_layout && has_fallback(ptr);
            let old_mmap = was_mmap_layout && !old_fallback;
            let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
                return core::ptr::null_mut();
            };
            let new_mmap = use_mmap(new_layout);
            if !was_mmap_layout && !new_mmap {
                return unsafe { System.realloc(ptr, layout, new_size) };
            }
            if old_mmap
                && new_mmap
                && let (Some(ol), Some(nl)) = (mmap_len(layout.size()), mmap_len(new_size))
                && ol == nl
            {
                return ptr;
            }
            let new_ptr = unsafe { self.alloc(new_layout) };
            if new_ptr.is_null() {
                return core::ptr::null_mut();
            }
            unsafe {
                core::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
                if old_mmap && let Some(len) = mmap_len(layout.size()) {
                    munmap(ptr.cast(), len);
                } else {
                    let _ = take_fallback(ptr);
                    System.dealloc(ptr, layout);
                }
            }
            new_ptr
        }
    }
}

#[cfg(target_os = "macos")]
#[global_allocator]
static ALLOC: macos_alloc::MmapLargeAlloc = macos_alloc::MmapLargeAlloc;

#[cfg(feature = "bench")]
use anyhow::bail;
use anyhow::{Context, Result};
use clap::{CommandFactory, Parser};
use dubu_kernels::kernels::{BackendPreference, Device};
#[cfg(feature = "serve")]
use dubu_server::ServerDefaults;

#[cfg(feature = "cluster")]
use args::ClusterAction;
#[cfg(feature = "bench")]
use args::{BenchAction, HardwareSuiteArg, SnapshotKindArg};
use args::{Cli, Commands, ConfigAction};
pub(crate) use cmd::info::resolve_stack_config;
#[cfg(any(feature = "serve", feature = "cluster"))]
pub(crate) use cmd::run::run_if_worker_rank;

#[cfg(feature = "quantize")]
pub(crate) fn resolve_quantize_tp(
    tp: Option<usize>,
    parsed_size: Option<(f64, Option<usize>)>,
) -> usize {
    if let Some(t) = tp {
        return t;
    }
    match parsed_size {
        Some((_, Some(nodes))) => nodes,
        Some((_, None)) | None => 1,
    }
}

#[cfg(feature = "quantize")]
pub(crate) fn default_quantize_output(input: &std::path::Path, size: Option<&str>) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model");
    match size {
        Some(s) if !s.trim().is_empty() => PathBuf::from(format!("{stem}-{}", s.trim())),
        _ => PathBuf::from(format!("{stem}-dubu")),
    }
}

fn init_device(backend: &str) -> Result<Device> {
    let pref = BackendPreference::parse(backend)?;
    Device::init(pref).context("failed to initialize CubeCL UMA device")
}

fn apply_serve_ttl_env_before_threads() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if !args.iter().any(|a| a == "serve") {
        return;
    }
    let mut raw_ttl: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        let s = args[i].to_string_lossy();
        if (s == "--keep-alive" || s == "--ttl") && i + 1 < args.len() {
            raw_ttl = Some(args[i + 1].to_string_lossy().into_owned());
            i += 2;
            continue;
        }
        if let Some(val) = s
            .strip_prefix("--keep-alive=")
            .or_else(|| s.strip_prefix("--ttl="))
        {
            raw_ttl = Some(val.to_owned());
        }
        i += 1;
    }
    if let Some(raw) = raw_ttl
        && let Ok(secs) = server_client::parse_keep_alive_secs(&raw)
    {
        // SAFETY: Called at the very beginning of `main()` before any threads are spawned.
        unsafe {
            std::env::set_var("DUBU_SLEEP_IDLE_SECONDS", secs.max(0).to_string());
        }
    }
}

fn main() {
    apply_serve_ttl_env_before_threads();
    dubu_npu::npu::activate_managed_runtime_env();
    // Windows defaults the main thread to a 1 MiB stack, which clap's unoptimized
    // debug Command builder can overflow; run on an 8 MiB stack matching Linux.
    let handle = std::thread::Builder::new()
        .name("dubu-main".to_owned())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(8 * 1024 * 1024)
                .build()
                .map_err(|e| (e.into(), false))?;
            rt.block_on(async_main())
        });
    let outcome = match handle {
        Ok(h) => h
            .join()
            .unwrap_or_else(|_| Err((anyhow::anyhow!("dubu main thread panicked"), false))),
        Err(err) => Err((err.into(), false)),
    };
    if let Err((err, wants_json)) = outcome {
        if wants_json {
            eprintln!("{}", output::render_json_error(&err, "command_failed"));
        } else {
            eprintln!("Error: {err:#}");
            if let Some(hint) = output::actionable_error_hint(&err) {
                eprintln!("Hint: {hint}");
            }
        }
        std::process::exit(1);
    }
}

async fn async_main() -> std::result::Result<(), (anyhow::Error, bool)> {
    let cli = Cli::parse();
    let _ = dubu_npu::npu::ensure_memlock_limit();
    dubu_npu::npu::register_topo_probe();
    let is_tui =
        cli.command.is_none() && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if !is_tui {
        let default_filter = if cli.verbose {
            "debug"
        } else if cli.quiet {
            "error"
        } else {
            "warn"
        };
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_filter));
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_env_filter(env_filter)
            .init();
    }

    let wants_json = cli.json;
    dispatch(cli).await.map_err(|err| (err, wants_json))
}

async fn dispatch(cli: Cli) -> Result<()> {
    let backend_pref =
        info::peek_backend_preference(cli.config.as_deref(), &cli.sets, cli.backend.as_deref());
    let Some(command) = cli.command else {
        #[cfg(feature = "tui")]
        if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
            let cfg_path = cli
                .config
                .clone()
                .unwrap_or_else(|| dubu_catalog::catalog::Paths::resolve().config_path);
            let first = onboarding::first_run_tui(&cfg_path).await?;
            let eff_backend = info::peek_backend_preference(
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            );
            return tui::run_tui(
                cli.url,
                cli.catalog_dir,
                None,
                &eff_backend,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
                first,
            )
            .await;
        }
        // Non-TTY zero-config summary: detect hardware and best fitting models.
        let hw = fit::probe_hardware_snapshot(&backend_pref);
        let entries = fit::discover_entries(cli.config.as_deref(), cli.catalog_dir.as_deref())
            .await
            .unwrap_or_default();
        let top_fit: Vec<_> = fit::assess_catalog_entries(&hw, &entries, &[], true)
            .into_iter()
            .filter(|m| !matches!(m.verdict, fit::FitVerdict::DoesNotFit { .. }))
            .take(5)
            .collect();
        if cli.json {
            let doc = serde_json::json!({
                "hardware": hw,
                "best_fit_models": top_fit,
            });
            println!("{}", serde_json::to_string_pretty(&doc)?);
            return Ok(());
        }
        let ratio = if hw.total_ram_gib > 0.0 {
            hw.allocatable_gib / hw.total_ram_gib
        } else {
            0.0
        };
        print!(
            "{}",
            output::render_section(
                "DUBU (auto-detected)",
                &[
                    ("Device", format!("{} ({})", hw.adapter, hw.backend)),
                    (
                        "Memory",
                        output::render_progress_bar(
                            ratio,
                            18,
                            &format!(
                                "{:.1}/{:.1} GiB usable ({})",
                                hw.allocatable_gib, hw.total_ram_gib, hw.size_tier
                            ),
                        ),
                    ),
                    (
                        "NPU",
                        if hw.npu_ready {
                            format!("{} ({:.0} TOPS)", hw.npu_device, hw.npu_tops)
                        } else {
                            "none (GPU fallback)".to_owned()
                        },
                    ),
                ],
            )
        );
        if !top_fit.is_empty() {
            println!("\nBest fitting models:");
            for m in &top_fit {
                let speed = output::format_speed(m.est_decode_tok_s);
                println!("  {:<32} {:<10} {}", m.id, m.placement_label, speed);
            }
        }
        println!(
            "\nRun `dubu --help` for commands, `dubu chat` for REPL, or open in a TTY for the Ops TUI."
        );
        return Ok(());
    };

    match command {
        Commands::Chat {
            model,
            max_tokens,
            temperature,
            prompt,
            power,
        } => {
            let positional = model.into_iter().collect::<Vec<_>>();
            let mut power = power;
            if let Some(p) = prompt {
                // Single-turn shorthand when -p is passed to `dubu chat`.
                let (m, text) = setup::resolve_run_target(
                    positional.first().map(PathBuf::from),
                    Some(p),
                    Vec::new(),
                )?;
                let dev = init_device(&backend_pref)?;
                let (stack, _, _) = resolve_stack_config(
                    &dev,
                    cli.config.as_deref(),
                    &cli.sets,
                    cli.backend.as_deref(),
                )?;
                let kv_dt =
                    info::resolve_kv_dtype(None, &stack.engine.kv_dtype, dev.profile.prefer_q8_kv)?;
                let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
                let repack_soa = stack.engine.repack_soa;
                return run::cmd_run(
                    dev,
                    m,
                    &text,
                    max_tokens,
                    temperature,
                    &stack,
                    kv_dt,
                    repack_soa,
                    stack.engine.speculative.clone(),
                    dist_cfg,
                    Vec::new(),
                    &power,
                    cli.json,
                    cli.quiet,
                );
            }
            power.keep_alive = power.keep_alive.or(None);
            run::cmd_run_interactive(
                cli.url.as_deref(),
                cli.config.as_deref(),
                &cli.sets,
                None,
                positional,
                max_tokens,
                temperature,
                &power,
            )
            .await
        }
        Commands::Init(args) => {
            let json = cli.json;
            let quiet = cli.quiet;
            let backend = backend_pref.clone();
            let sets = cli.sets.clone();
            tokio::task::spawn_blocking(move || {
                setup::run_init(args, &backend, json, quiet, cli.config, &sets)
            })
            .await?
        }
        Commands::Pull(args) => {
            let json = cli.json;
            let quiet = cli.quiet;
            let catalog_dir = cli.catalog_dir;
            let sets = cli.sets.clone();
            tokio::task::spawn_blocking(move || {
                setup::run_pull(args, cli.config, &sets, catalog_dir, json, quiet)
            })
            .await?
        }
        Commands::Run {
            args,
            model,
            prompt,
            interactive,
            max_tokens,
            temperature,
            ctx,
            kv_dtype,
            recipe,
            power,
            lora,
        } => {
            if interactive {
                return run::cmd_run_interactive(
                    cli.url.as_deref(),
                    cli.config.as_deref(),
                    &cli.sets,
                    model,
                    args,
                    max_tokens,
                    temperature,
                    &power,
                )
                .await;
            }
            let (model, prompt) = setup::resolve_run_target(model, prompt, args)?;
            let dev = init_device(&backend_pref)?;
            let (mut stack, _, _) = resolve_stack_config(
                &dev,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            )?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            if let Some(r) = recipe {
                stack.engine.recipe = r;
            }
            stack.validate()?;
            let kv_dt = info::resolve_kv_dtype(
                kv_dtype.as_deref(),
                &stack.engine.kv_dtype,
                dev.profile.prefer_q8_kv,
            )?;
            let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
            let repack_soa = stack.engine.repack_soa;
            run::cmd_run(
                dev,
                model,
                &prompt,
                max_tokens,
                temperature,
                &stack,
                kv_dt,
                repack_soa,
                stack.engine.speculative.clone(),
                dist_cfg,
                lora.parse_specs()?,
                &power,
                cli.json,
                cli.quiet,
            )
        }
        #[cfg(feature = "serve")]
        Commands::Serve {
            model,
            catalog,
            model_id,
            host,
            port,
            ctx,
            kv_dtype,
            recipe,
            lazy,
            media,
            reasoning,
            keep_alive,
            lora,
        } => {
            if let Some(ref ka) = keep_alive {
                let _ = server_client::parse_keep_alive_secs(ka)?;
            }
            let dev = init_device(&backend_pref)?;
            let (mut stack, _, npu_probe) = resolve_stack_config(
                &dev,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            )?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            if let Some(r) = recipe {
                stack.engine.recipe = r;
            }
            if let Some(ref h) = host {
                stack.server.host = h.clone();
            }
            if let Some(p) = port {
                stack.server.port = p;
            }
            stack.validate()?;
            let kv_dt = info::resolve_kv_dtype(
                kv_dtype.as_deref(),
                &stack.engine.kv_dtype,
                dev.profile.prefer_q8_kv,
            )?;
            let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
            let reasoning = reasoning
                || stack.server.reasoning
                || std::env::var("DUBU_REASONING")
                    .ok()
                    .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "yes"));
            let server_defaults = ServerDefaults {
                speculative: stack.engine.speculative.clone(),
                live_model: stack.runtime.live_model.clone(),
                tts_url: stack.media.tts_url.clone(),
                stt_url: stack.media.stt_url.clone(),
                reasoning,
                ..ServerDefaults::default()
            };
            let bind_host = stack.server.host.clone();
            let bind_port = stack.server.port;
            let repack_soa = stack.engine.repack_soa;
            serve::cmd_serve(
                dev,
                stack,
                npu_probe,
                model,
                catalog,
                model_id,
                bind_host,
                bind_port,
                kv_dt,
                repack_soa,
                lazy,
                media,
                lora.parse_specs()?,
                server_defaults,
                dist_cfg,
            )
            .await
        }
        #[cfg(feature = "quantize")]
        Commands::Quantize {
            input,
            size,
            output,
            imatrix,
            tp,
            recipe,
            threads,
            analyze,
            workload,
            ctx,
            batch,
            d_over_n,
            block_ldlq,
            e2e_qp,
            gsq,
            empirical,
            hessians,
            sensitivity,
            auto_calibrate,
            calibrate_out,
            calibrate_chunks,
            calibration_corpus,
            lora,
        } => {
            let parsed_size = size
                .as_deref()
                .map(dubu_core::core::parse_size_spec_gib)
                .transpose()?;
            let eff_tp = resolve_quantize_tp(tp, parsed_size);
            let eff_budget_gb = parsed_size.map(|(gib, _)| gib);
            let eff_recipe = recipe.unwrap_or_else(|| "budget".to_owned());
            let output_dir =
                output.unwrap_or_else(|| default_quantize_output(&input, size.as_deref()));
            let auto_cal =
                if auto_calibrate || calibrate_out.is_some() || !calibration_corpus.is_empty() {
                    Some(dubu_quant::quant::AutoCalibrateConfig {
                        enabled: auto_calibrate,
                        out_dir: calibrate_out,
                        chunks: calibrate_chunks,
                        corpora: calibration_corpus,
                    })
                } else {
                    None
                };
            dubu_quant::quant::run_quantize_with_calibration(
                dubu_quant::quant::QuantizeOptions {
                    input,
                    imatrix,
                    tp: eff_tp,
                    recipe: eff_recipe,
                    output_dir,
                    threads,
                    analyze,
                    budget_gb: eff_budget_gb,
                    workload,
                    ctx,
                    batch,
                    d_over_n,
                    block_ldlq,
                    e2e_qp,
                    gsq,
                    empirical,
                    hessians,
                    sensitivity,
                    lora,
                },
                auto_cal,
            )
        }
        Commands::Models { filters, action } => {
            setup::run_models(
                filters,
                action,
                &backend_pref,
                cli.url.as_deref(),
                cli.catalog_dir.as_deref(),
                cli.config.as_deref(),
                &cli.sets,
                cli.json,
                cli.quiet,
            )
            .await
        }
        #[cfg(feature = "bench")]
        Commands::Bench { action } => {
            dispatch_bench(
                *action,
                &backend_pref,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
                cli.json,
            )
            .await
        }
        Commands::Config { action } => match action.unwrap_or(ConfigAction::Show { all: false }) {
            ConfigAction::Show { all } => {
                let dev = BackendPreference::parse(&backend_pref)
                    .and_then(Device::init)
                    .ok();
                let (stack, prov) = if let Some(ref d) = dev {
                    let (s, p, _) = resolve_stack_config(
                        d,
                        cli.config.as_deref(),
                        &cli.sets,
                        cli.backend.as_deref(),
                    )?;
                    (s, p)
                } else {
                    let mut cfg = dubu_core::core::DubuConfig::default();
                    let mut prov = dubu_core::core::ConfigProvenance::default();
                    let default_cfg = dubu_catalog::catalog::Paths::resolve().config_path;
                    let cfg_file = cli
                        .config
                        .as_deref()
                        .or_else(|| default_cfg.is_file().then_some(default_cfg.as_path()));
                    if let Some(path) = cfg_file {
                        cfg.merge_partial(
                            dubu_core::core::DubuConfig::load_toml_patch(path)?,
                            Some(&mut prov),
                        );
                    }
                    cfg.apply_env_with_provenance(&mut prov)?;
                    for expr in &cli.sets {
                        cfg.apply_set(expr, Some(&mut prov))?;
                    }
                    if let Some(b) = cli.backend.as_deref() {
                        cfg.runtime.backend = b.to_owned();
                        prov.record("runtime.backend", dubu_core::core::ConfigSource::Cli);
                    }
                    cfg.validate()?;
                    (cfg, prov)
                };
                info::cmd_config_show(dev.as_ref(), &stack, &prov, all, cli.json)
            }
            ConfigAction::Keys { filter } => info::cmd_config_keys(filter.as_deref(), cli.json),
            ConfigAction::Recipes => {
                let dev = BackendPreference::parse(&backend_pref)
                    .and_then(Device::init)
                    .ok();
                let stack = info::profile_config(cli.config.as_deref(), &cli.sets)?;
                info::cmd_config_recipes(dev.as_ref(), &stack, cli.json)
            }
            ConfigAction::Formats => info::cmd_config_formats(cli.json),
            ConfigAction::Set { pairs } => {
                info::cmd_config_set(cli.config.as_deref(), &pairs, cli.json)
            }
            ConfigAction::Unset { keys } => {
                info::cmd_config_unset(cli.config.as_deref(), &keys, cli.json)
            }
            ConfigAction::Validate { path } => {
                info::cmd_config_validate(path.as_deref().or(cli.config.as_deref()), cli.json)
            }
            ConfigAction::Completions { shell } => {
                let mut cmd = Cli::command();
                clap_complete::generate(shell, &mut cmd, "dubu", &mut std::io::stdout());
                Ok(())
            }
        },
        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            clap_complete::generate(shell, &mut cmd, "dubu", &mut std::io::stdout());
            Ok(())
        }
        Commands::Doctor {
            fix,
            percent,
            reset,
            render_device,
            usb4_addr,
            topology,
        } => {
            let dev = BackendPreference::parse(&backend_pref)
                .and_then(Device::init)
                .ok();
            let npu = dubu_npu::npu::probe_npu();
            info::cmd_doctor(
                dev.as_ref(),
                Some(&npu),
                cli.url.as_deref(),
                cli.config.as_deref(),
                &cli.sets,
                fix,
                percent,
                reset,
                &render_device,
                usb4_addr.as_deref(),
                topology.as_deref(),
                cli.json,
                cli.verbose,
            )
            .await
        }
        Commands::Deps { action } => {
            cmd::deps::cmd_deps(action, cli.config.as_deref(), &cli.sets, cli.json)
        }
        Commands::Server { action } => {
            admin::run_admin(
                action,
                cli.url.as_deref(),
                cli.config.as_deref(),
                &cli.sets,
                cli.json,
            )
            .await
        }
        #[cfg(feature = "cluster")]
        Commands::Cluster { action } => match action {
            ClusterAction::Status { usb4_addr } => {
                cmd::cluster::cmd_cluster_status(
                    cli.url.as_deref(),
                    cli.config.as_deref(),
                    &cli.sets,
                    usb4_addr.as_deref(),
                    cli.json,
                )
                .await
            }
            ClusterAction::Gateway { nodes } => {
                serve::gateway(&nodes, cli.config.as_deref(), &cli.sets).await
            }
            ClusterAction::Init(args) => {
                let json = cli.json;
                let config = cli.config;
                let sets = cli.sets.clone();
                tokio::task::spawn_blocking(move || {
                    setup::run_appliance_init(args, config.as_deref(), &sets, json)
                })
                .await?
            }
            ClusterAction::Worker {
                model,
                ctx,
                kv_dtype,
            } => {
                let dev = init_device(&backend_pref)?;
                let (mut stack, _, _) = resolve_stack_config(
                    &dev,
                    cli.config.as_deref(),
                    &cli.sets,
                    cli.backend.as_deref(),
                )?;
                if let Some(c) = ctx {
                    stack.engine.ctx = c;
                }
                stack.validate()?;
                let kv_dt = info::resolve_kv_dtype(
                    kv_dtype.as_deref(),
                    &stack.engine.kv_dtype,
                    dev.profile.prefer_q8_kv,
                )?;
                let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
                let repack_soa = stack.engine.repack_soa;
                serve::cmd_worker(dev, model, &stack, kv_dt, repack_soa, dist_cfg)
            }
            ClusterAction::Appliance {
                dubu_bin,
                pingap_bin,
            } => {
                let dev = BackendPreference::parse(&backend_pref)
                    .and_then(Device::init)
                    .ok();
                let stack = if let Some(ref d) = dev {
                    resolve_stack_config(
                        d,
                        cli.config.as_deref(),
                        &cli.sets,
                        cli.backend.as_deref(),
                    )?
                    .0
                } else {
                    let mut cfg = dubu_core::core::DubuConfig::default();
                    let default_cfg = dubu_catalog::catalog::Paths::resolve().config_path;
                    let cfg_file = cli
                        .config
                        .as_deref()
                        .or_else(|| default_cfg.is_file().then_some(default_cfg.as_path()));
                    if let Some(p) = cfg_file {
                        cfg.merge_partial(dubu_core::core::DubuConfig::load_toml_patch(p)?, None);
                    }
                    cfg.apply_env()?;
                    for expr in &cli.sets {
                        cfg.apply_set(expr, None)?;
                    }
                    cfg.validate()?;
                    cfg
                };
                let self_bin = dubu_bin
                    .or_else(|| std::env::current_exe().ok())
                    .context("resolve dubu binary path")?;
                dubu_server::run_appliance(&stack, &self_bin, &pingap_bin).await
            }
            ClusterAction::Compose { dir, args } => dubu_server::run_compose(&dir, &args),
        },
    }
}

#[cfg(feature = "bench")]
async fn dispatch_bench(
    action: BenchAction,
    backend_pref: &str,
    config_path: Option<&std::path::Path>,
    sets: &[String],
    backend_override: Option<&str>,
    json: bool,
) -> Result<()> {
    match action {
        BenchAction::Run(args) => {
            eval::cmd_run_eval(*args, backend_pref, config_path, sets, backend_override)
        }
        BenchAction::Layers(args) => {
            eval::cmd_layers(*args, backend_pref, config_path, sets, backend_override)
        }
        #[cfg(feature = "diffusion")]
        BenchAction::Media(args) => bench_media::cmd_bench_media(args, backend_pref, json),
        BenchAction::Cluster { iters, sim, seed } => {
            if json {
                if sim {
                    return dubu_bench::bench::micro::run_sim_ablations(seed, true).map(|_| ());
                }
                bail!(
                    "--json is only supported with `dubu bench cluster --sim` (RDMA microbenchmark prints human text)"
                );
            }
            if sim {
                dubu_bench::bench::micro::run_sim_ablations(seed, false)?;
            }
            let dev = init_device(backend_pref)?;
            let (stack, _, _) = resolve_stack_config(&dev, config_path, sets, backend_override)?;
            let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
            dubu_bench::bench::micro::run_rdma_bench(iters, dist_cfg)
        }
        BenchAction::Matrix {
            suites,
            models,
            iters,
            output,
        } => {
            let mut results = Vec::new();
            let suite_list: Vec<&str> = suites
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            anyhow::ensure!(!suite_list.is_empty(), "pass at least one matrix suite");
            let total = suite_list.len();
            for (idx, suite) in suite_list.iter().enumerate() {
                if !json {
                    eprintln!(
                        "{}",
                        output::render_progress_bar(
                            idx as f64 / total as f64,
                            18,
                            &format!("[{}/{}] suite={suite}", idx + 1, total),
                        )
                    );
                }
                let outcome: Result<Option<serde_json::Value>> = match suite
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "hardware" | "hw" => {
                        let dev = init_device(backend_pref)?;
                        let (stack, _, npu_probe) =
                            resolve_stack_config(&dev, config_path, sets, backend_override)?;
                        dubu_bench::bench::micro::run_hardware_bench_report(
                            &dev,
                            &stack,
                            &npu_probe,
                            &dubu_bench::bench::micro::HardwareBenchRequest {
                                synthetic: true,
                                run_npu: true,
                                quant_lab: false,
                                save_calibration: false,
                                iters,
                                json,
                            },
                        )
                        .map(Some)
                    }
                    "cluster" | "rdma" => {
                        if json {
                            Err(anyhow::anyhow!(
                                "--json is not yet supported for matrix suite '{suite}'; run without --json"
                            ))
                        } else {
                            let dev = init_device(backend_pref)?;
                            let (stack, _, _) =
                                resolve_stack_config(&dev, config_path, sets, backend_override)?;
                            let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
                            dubu_bench::bench::micro::run_rdma_bench(iters, dist_cfg).map(|_| None)
                        }
                    }
                    #[cfg(feature = "diffusion")]
                    "media" | "diffusion" => {
                        let media_args = bench_media::BenchMediaArgs {
                            models: "flux3-klein,krea2-turbo".to_owned(),
                            formats: "bf16,int8".to_owned(),
                            resolution: 512,
                            txt_len: 256,
                            steps: 2,
                            warmup: 1,
                            teacache: false,
                            max_weight_gib: None,
                            output: None,
                        };
                        if json {
                            bench_media::run_bench_media_json(media_args, backend_pref).map(Some)
                        } else {
                            bench_media::cmd_bench_media(media_args, backend_pref, false)
                                .map(|_| None)
                        }
                    }
                    "llm" => {
                        if json {
                            Err(anyhow::anyhow!(
                                "--json is not yet supported for matrix suite 'llm'; run without --json"
                            ))
                        } else {
                            let list: Vec<String> = models
                                .as_deref()
                                .unwrap_or("")
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned)
                                .collect();
                            if list.is_empty() {
                                Err(anyhow::anyhow!("llm suite requires --models <path1,path2>"))
                            } else {
                                let mut ok = Ok(None);
                                for m in list {
                                    let args = eval::EvalRunArgs::quick_for_model(PathBuf::from(m));
                                    if let Err(err) = eval::cmd_run_eval(
                                        args,
                                        backend_pref,
                                        config_path,
                                        sets,
                                        backend_override,
                                    ) {
                                        ok = Err(err);
                                        break;
                                    }
                                }
                                ok
                            }
                        }
                    }
                    other => Err(anyhow::anyhow!(
                        "unknown matrix suite '{other}' (use hardware, media, cluster, llm)"
                    )),
                };
                match outcome {
                    Ok(data) => {
                        let mut entry = serde_json::json!({
                            "suite": suite,
                            "status": "ok",
                            "error": null,
                        });
                        if let Some(d) = data {
                            entry["data"] = d;
                        }
                        results.push(entry);
                    }
                    Err(err) => {
                        results.push(serde_json::json!({
                            "suite": suite,
                            "status": "error",
                            "error": format!("{err:#}"),
                        }));
                    }
                }
            }
            let report = serde_json::json!({ "suites": results });
            let text = serde_json::to_string_pretty(&report)?;
            if let Some(ref path) = output {
                std::fs::write(path, &text)?;
            }
            if json {
                println!("{text}");
            } else {
                eprintln!(
                    "{}",
                    output::render_progress_bar(1.0, 18, "matrix complete")
                );
                for r in &results {
                    let s = r["suite"].as_str().unwrap_or("?");
                    let st = r["status"].as_str().unwrap_or("?");
                    if st == "ok" {
                        println!("  [ok] {s}");
                    } else {
                        println!("  [err] {s}: {}", r["error"].as_str().unwrap_or("failed"));
                    }
                }
            }
            ensure_matrix_success(&results)
        }
        BenchAction::Hardware {
            suite,
            iters,
            seed,
            save_calibration,
        } => {
            if matches!(suite, HardwareSuiteArg::Sim) {
                return dubu_bench::bench::micro::run_sim_ablations(seed, json).map(|_| ());
            }
            if json
                && matches!(
                    suite,
                    HardwareSuiteArg::Rdma
                        | HardwareSuiteArg::QuantLab
                        | HardwareSuiteArg::All
                        | HardwareSuiteArg::Autotune
                )
            {
                bail!(
                    "--json is currently supported for `synthetic`, `npu`, and `sim` hardware suites only"
                );
            }
            let dev = init_device(backend_pref)?;
            let (stack, _, npu_probe) =
                resolve_stack_config(&dev, config_path, sets, backend_override)?;
            let dist_cfg = info::dist_config_from_cluster(&stack.cluster)?;
            if matches!(suite, HardwareSuiteArg::Rdma) {
                return dubu_bench::bench::micro::run_rdma_bench(iters, dist_cfg);
            }
            if matches!(suite, HardwareSuiteArg::Autotune) {
                return dubu_bench::bench::micro::run_hardware_autotune(
                    &dev,
                    save_calibration,
                    &stack.npu,
                )
                .map(|_| ());
            }
            let all = matches!(suite, HardwareSuiteArg::All);
            dubu_bench::bench::micro::run_hardware_bench(
                &dev,
                &stack,
                &npu_probe,
                &dubu_bench::bench::micro::HardwareBenchRequest {
                    synthetic: all || matches!(suite, HardwareSuiteArg::Synthetic),
                    run_npu: all || matches!(suite, HardwareSuiteArg::Npu),
                    quant_lab: all || matches!(suite, HardwareSuiteArg::QuantLab),
                    save_calibration,
                    iters,
                    json,
                },
            )?;
            if all {
                dubu_bench::bench::micro::run_rdma_bench(iters, dist_cfg)?;
            }
            Ok(())
        }
        BenchAction::Lora {
            model,
            lora,
            synth,
            modes,
            ctx,
            kv_dtype,
            lora_dtype,
            scale,
            check_drift,
            rank,
            alpha,
            preset,
            dtype,
            seed,
            format,
        } => {
            let model = setup::resolve_model_input(&model);
            match (lora, synth) {
                (None, Some(output)) => dubu_bench::bench::micro::generate_synthetic_lora(
                    &dubu_bench::bench::micro::SynthLoraRequest {
                        model,
                        output,
                        rank,
                        alpha,
                        preset,
                        dtype,
                        scale,
                        seed,
                        format,
                    },
                ),
                (Some(lora_path), None) => {
                    let dev = init_device(backend_pref)?;
                    let (mut stack, _, _) =
                        resolve_stack_config(&dev, config_path, sets, backend_override)?;
                    if let Some(c) = ctx {
                        stack.engine.ctx = c;
                    }
                    stack.validate()?;
                    let kv_dt = info::resolve_kv_dtype(
                        kv_dtype.as_deref(),
                        &stack.engine.kv_dtype,
                        dev.profile.prefer_q8_kv,
                    )?;
                    let ssd_offload = stack.ssd.mode.as_str().to_owned();
                    dubu_bench::bench::micro::run_lora_bench(
                        dev,
                        &dubu_bench::bench::micro::LoraBenchRequest {
                            model,
                            lora: lora_path,
                            modes,
                            ctx: stack.engine.ctx,
                            kv_dtype: kv_dt,
                            lora_dtype,
                            scale,
                            check_drift,
                            ssd_offload,
                        },
                    )
                }
                _ => bail!("pass either --lora <PATH> (sweep) or --synth <OUTPUT> (generate)"),
            }
        }
        BenchAction::Snapshot {
            model,
            kind,
            label,
            layers,
            load_layers,
            prompt,
            ctx,
            kv_dtype,
            corpora,
            chunks,
            chunk_size,
            stride,
            mode,
            topk,
            skip_model_hash,
            output,
        } => {
            let dev = init_device(backend_pref)?;
            let snap_args = eval::SnapshotCmdArgs {
                model,
                label,
                layers,
                load_layers,
                prompt,
                ctx,
                kv_dtype,
                corpora,
                chunks,
                chunk_size,
                stride,
                mode,
                topk,
                skip_model_hash,
                output,
            };
            match kind {
                SnapshotKindArg::Logits => {
                    eval::cmd_snapshot_logits(dev, snap_args, config_path, sets, backend_override)
                }
                SnapshotKindArg::Acts => {
                    eval::cmd_snapshot_acts(dev, snap_args, config_path, sets, backend_override)
                }
            }
        }
        BenchAction::Compare(args) => eval::cmd_compare(args),
        BenchAction::Frontier(args) => eval::cmd_frontier(args),
    }
}

#[cfg(feature = "bench")]
pub(crate) fn ensure_matrix_success(results: &[serde_json::Value]) -> Result<()> {
    let any_ok = results.iter().any(|r| r["status"].as_str() == Some("ok"));
    if !any_ok {
        bail!(
            "all {} requested benchmark matrix suite(s) failed",
            results.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod launch_tests;
