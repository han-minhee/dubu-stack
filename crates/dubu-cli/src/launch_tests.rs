use std::path::PathBuf;

use dubu_core::{NpuOffloadConfig, NpuVendor, SsdOffloadMode};
use dubu_dist::{HeteroPolicy, ParallelMode, TransportKind};

use super::*;

#[test]
fn accepts_appliance_commands_and_existing_serve_form() -> Result<()> {
    let common = [
        "--dist-mode",
        "pp",
        "--world-size",
        "2",
        "--transport",
        "usb4",
        "--bootstrap",
        "10.1.0.1:42100",
        "--layer-split",
        "14,14",
    ];
    let direct = Cli::try_parse_from(["dubu", "serve", "--model", "fixture.gguf", "--lazy"])?;
    assert!(matches!(
        direct.command,
        Some(Commands::Serve {
            model: Some(_),
            lazy: true,
            ..
        })
    ));
    let head = Cli::try_parse_from(
        [
            "dubu",
            "--backend",
            "hip",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "13305",
            "--catalog",
            "native-models.json",
            "--rank",
            "0",
        ]
        .into_iter()
        .chain(common),
    )?;
    let Some(Commands::Serve {
        dist,
        catalog: Some(_),
        model: None,
        ..
    }) = head.command
    else {
        anyhow::bail!("head did not select the native catalog");
    };
    assert_eq!(dist.to_config()?.layer_split, Some(vec![14, 14]));
    let worker = Cli::try_parse_from(
        [
            "dubu",
            "--backend",
            "hip",
            "worker",
            "--model",
            "fixture.gguf",
            "--ctx",
            "2048",
            "--kv-dtype",
            "q8",
            "--rank",
            "1",
        ]
        .into_iter()
        .chain(common),
    )?;
    assert!(matches!(
        worker.command,
        Some(Commands::Worker {
            dist: DistArgs { rank: 1, .. },
            ..
        })
    ));
    assert!(Cli::try_parse_from(["dubu", "serve"]).is_err());
    assert!(
        Cli::try_parse_from(["dubu", "serve", "--catalog", "a.json", "--model", "a.gguf"]).is_err()
    );
    let ssd_cli = Cli::try_parse_from([
        "dubu",
        "run",
        "--model",
        "fixture.gguf",
        "--prompt",
        "hi",
        "--ssd-offload",
        "ssd",
        "--ssd-cache-mb",
        "512",
        "--ssd-io-threads",
        "8",
        "--no-direct-io",
        "--kv-spill-dir",
        "/tmp/kv",
        "--kv-spill-max-mb",
        "2048",
    ])?;
    let Some(Commands::Run { ssd, .. }) = ssd_cli.command else {
        anyhow::bail!("expected Run command");
    };
    let cfg = ssd.to_config()?;
    assert_eq!(cfg.mode, SsdOffloadMode::ForceSsd);
    assert_eq!(cfg.dram_cache_bytes, 512 * 1024 * 1024);
    assert_eq!(cfg.io_threads, 8);
    assert!(!cfg.use_direct_io);
    assert_eq!(cfg.kv_spill_dir, Some(PathBuf::from("/tmp/kv")));
    assert_eq!(cfg.kv_spill_max_bytes, 2048 * 1024 * 1024);

    let stack_cli = Cli::try_parse_from([
        "dubu",
        "--config",
        "stack.json",
        "serve",
        "--model",
        "fixture.gguf",
        "--max-concurrent",
        "12",
        "--max-loaded-models",
        "3",
        "--request-timeout",
        "600",
        "--max-batch",
        "256",
        "--npu-vendor",
        "qualcomm",
        "--npu-min-speedup",
        "1.25",
        "--npu-max-fallbacks",
        "5",
        "--npu-max-cache-mb",
        "1024",
        "--npu-max-jobs",
        "4",
    ])?;
    assert_eq!(stack_cli.config, Some(PathBuf::from("stack.json")));
    let Some(Commands::Serve {
        max_concurrent,
        max_loaded_models,
        request_timeout,
        max_batch,
        npu,
        ..
    }) = stack_cli.command
    else {
        anyhow::bail!("expected Serve command");
    };
    assert_eq!(max_concurrent, Some(12));
    assert_eq!(max_loaded_models, Some(3));
    assert_eq!(request_timeout, Some(600));
    assert_eq!(max_batch, Some(256));
    let mut npu_cfg = NpuOffloadConfig {
        draft_tokens: 6,
        prefill_min_batch: 32,
        ..NpuOffloadConfig::default()
    };
    npu.apply_to(&mut npu_cfg)?;
    assert_eq!(npu_cfg.preferred_vendor, Some(NpuVendor::QualcommHexagon));
    assert_eq!(npu_cfg.draft_tokens, 6);
    assert_eq!(npu_cfg.prefill_min_batch, 32);
    assert_eq!(npu_cfg.min_speedup_ratio, 1.25);
    assert_eq!(npu_cfg.max_consecutive_fallbacks, 5);
    assert_eq!(npu_cfg.max_cache_bytes, 1024 * 1024 * 1024);
    assert_eq!(npu_cfg.max_concurrent_jobs, 4);

    let cfg_cmd = Cli::try_parse_from(["dubu", "config", "--json"])?;
    assert!(matches!(
        cfg_cmd.command,
        Some(Commands::Config { json: true })
    ));

    let info_cmd = Cli::try_parse_from(["dubu", "info", "--json"])?;
    assert!(matches!(
        info_cmd.command,
        Some(Commands::Info { json: true })
    ));

    let run_short = Cli::try_parse_from(["dubu", "run", "Hello world"])?;
    assert!(matches!(
        run_short.command,
        Some(Commands::Run { ref args, model: None, prompt: None, .. }) if args == &["Hello world"]
    ));

    let chat_cmd = Cli::try_parse_from(["dubu", "chat", "qwen3-0.6b"])?;
    assert!(matches!(chat_cmd.command, Some(Commands::Chat(_))));

    let hetero_cli = Cli::try_parse_from([
        "dubu",
        "--backend",
        "auto",
        "serve",
        "--model",
        "fixture.gguf",
        "--dist-mode",
        "auto",
        "--transport",
        "auto",
        "--layer-split",
        "auto",
        "--hetero-policy",
        "memory",
        "--world-size",
        "3",
        "--rank",
        "0",
    ])?;
    let Some(Commands::Serve { dist, .. }) = hetero_cli.command else {
        anyhow::bail!("expected Serve command");
    };
    let hetero_cfg = dist.to_config()?;
    assert_eq!(hetero_cfg.mode, ParallelMode::Auto);
    assert_eq!(hetero_cfg.transport, TransportKind::Auto);
    assert_eq!(hetero_cfg.layer_split, None);
    assert_eq!(hetero_cfg.hetero_policy, HeteroPolicy::Memory);
    assert_eq!(hetero_cfg.world_size, 3);

    let usb4_ip_cli = Cli::try_parse_from([
        "dubu",
        "bench",
        "rdma",
        "--world-size",
        "2",
        "--rank",
        "0",
        "--transport",
        "usb4-ip",
        "--usb4-addr",
        "169.254.85.128",
        "--bootstrap",
        "192.0.2.42:42100",
    ])?;
    let Some(Commands::Bench { action }) = usb4_ip_cli.command else {
        anyhow::bail!("expected Bench command");
    };
    let BenchAction::Rdma { dist, .. } = *action else {
        anyhow::bail!("expected BenchAction::Rdma command");
    };
    let usb4_cfg = dist.to_config()?;
    assert_eq!(usb4_cfg.transport, TransportKind::Usb4Ip);
    assert_eq!(usb4_cfg.usb4_addr.as_deref(), Some("169.254.85.128"));
    Ok(())
}

#[test]
fn quantize_size_resolves_single_and_multi_node_tp() -> Result<()> {
    let single = dubu_core::parse_size_spec_gib("28gb")?;
    let two_node = dubu_core::parse_size_spec_gib("200gb-2node")?;
    let four_node = dubu_core::parse_size_spec_gib("400gb-4node")?;
    assert_eq!(resolve_quantize_tp(None, Some(single)), 1);
    assert_eq!(resolve_quantize_tp(None, Some(two_node)), 2);
    assert_eq!(resolve_quantize_tp(None, Some(four_node)), 4);
    assert_eq!(resolve_quantize_tp(Some(3), Some(single)), 3);
    assert_eq!(resolve_quantize_tp(None, None), 2);
    Ok(())
}

#[test]
fn serve_and_init_use_expected_bind_defaults() -> Result<()> {
    let serve = Cli::try_parse_from(["dubu", "serve", "--model", "fixture.gguf"])?;
    let Some(Commands::Serve { host, port, .. }) = serve.command else {
        anyhow::bail!("expected Serve command");
    };
    assert_eq!(host, "0.0.0.0");
    assert_eq!(port, 13828);

    let init = Cli::try_parse_from(["dubu", "init"])?;
    let Some(Commands::Init(args)) = init.command else {
        anyhow::bail!("expected Init command");
    };
    assert_eq!(args.host, None);
    assert_eq!(args.port, None);
    Ok(())
}

#[test]
fn tui_accepts_catalog_dir_and_hf_repo_flags() -> Result<()> {
    let tui = Cli::try_parse_from([
        "dubu",
        "tui",
        "--catalog-dir",
        "./catalog",
        "--hf-repo",
        "dubu-stack/catalog",
    ])?;
    let Some(Commands::Tui {
        catalog_dir,
        hf_repo,
        ..
    }) = tui.command
    else {
        anyhow::bail!("expected Tui command");
    };
    assert_eq!(catalog_dir, Some(PathBuf::from("./catalog")));
    assert_eq!(hf_repo.as_deref(), Some("dubu-stack/catalog"));
    Ok(())
}
