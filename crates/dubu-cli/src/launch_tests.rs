use std::path::PathBuf;

use dubu_core::core::{DubuConfig, NpuVendor};
use dubu_dist::dist::TransportKind;

use super::*;

#[test]
fn parses_all_11_commands_and_rejects_retired_top_level_commands() -> Result<()> {
    // Bare `dubu` launches TUI (or help when non-TTY).
    let bare = Cli::try_parse_from(["dubu"])?;
    assert!(bare.command.is_none());

    // Global flags: -c, repeatable -s, --backend, --url, --catalog-dir, --json, -q, -v.
    let global = Cli::try_parse_from([
        "dubu",
        "-c",
        "dubu.toml",
        "-s",
        "engine.ctx=16384",
        "-s",
        "ssd.offload=always",
        "--backend",
        "hip",
        "--url",
        "http://127.0.0.1:13828",
        "--catalog-dir",
        "./catalog",
        "--json",
        "-v",
        "config",
        "show",
    ])?;
    assert_eq!(global.config, Some(PathBuf::from("dubu.toml")));
    assert_eq!(global.sets, vec!["engine.ctx=16384", "ssd.offload=always"]);
    assert_eq!(global.backend.as_deref(), Some("hip"));
    assert_eq!(global.url.as_deref(), Some("http://127.0.0.1:13828"));
    assert_eq!(global.catalog_dir, Some(PathBuf::from("./catalog")));
    assert!(global.json && global.verbose);
    assert!(matches!(
        global.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Show { all: false })
        })
    ));

    // Zero-arg `dubu serve` runs Router Mode; positional model & --catalog/--media work.
    #[cfg(feature = "serve")]
    {
        let router = Cli::try_parse_from(["dubu", "serve"])?;
        assert!(matches!(
            router.command,
            Some(Commands::Serve {
                model: None,
                catalog: None,
                media: false,
                ..
            })
        ));
        let single = Cli::try_parse_from([
            "dubu",
            "serve",
            "qwen3-0.6b",
            "--lazy",
            "--media",
            "--host",
            "127.0.0.1",
            "--port",
            "13828",
        ])?;
        assert!(matches!(
            single.command,
            Some(Commands::Serve {
                model: Some(ref m),
                lazy: true,
                media: true,
                port: Some(13828),
                ..
            }) if m == "qwen3-0.6b"
        ));
        let cat_srv = Cli::try_parse_from(["dubu", "serve", "--catalog", "models.json"])?;
        assert!(matches!(
            cat_srv.command,
            Some(Commands::Serve {
                catalog: Some(_),
                model: None,
                ..
            })
        ));
        assert!(Cli::try_parse_from(["dubu", "serve", "--catalog", "a.json", "m.gguf"]).is_err());
    }

    // All remaining canonical commands parse cleanly.
    assert!(matches!(
        Cli::try_parse_from(["dubu", "init", "--pull"])?.command,
        Some(Commands::Init(_))
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "pull", "qwen3-0.6b"])?.command,
        Some(Commands::Pull(_))
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "run", "Hello world"])?.command,
        Some(Commands::Run { ref args, .. }) if args == &["Hello world"]
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "run", "-i", "qwen3-0.6b"])?.command,
        Some(Commands::Run {
            interactive: true,
            ref args,
            ..
        }) if args == &["qwen3-0.6b"]
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "models", "pull", "qwen3-0.6b"])?.command,
        Some(Commands::Models {
            action: Some(setup::ModelsAction::Pull(_)),
            ..
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "chat", "qwen3-0.6b"])?.command,
        Some(Commands::Chat {
            model: Some(ref m),
            ..
        }) if m == "qwen3-0.6b"
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "completions", "bash"])?.command,
        Some(Commands::Completions { .. })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "models", "--uncensored", "--fit"])?.command,
        Some(Commands::Models {
            ref filters,
            action: None,
        }) if filters.uncensored && filters.fit
    ));
    #[cfg(feature = "cluster")]
    assert!(matches!(
        Cli::try_parse_from(["dubu", "cluster", "gateway", "nodes.json"])?.command,
        Some(Commands::Cluster {
            action: ClusterAction::Gateway { .. }
        })
    ));
    assert!(Cli::try_parse_from(["dubu", "gateway", "nodes.json"]).is_err());
    #[cfg(feature = "quantize")]
    assert!(matches!(
        Cli::try_parse_from(["dubu", "quantize", "in.gguf", "--size", "28gb"])?.command,
        Some(Commands::Quantize { .. })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "models", "verify", "--media-root", "./media"])?.command,
        Some(Commands::Models {
            action: Some(setup::ModelsAction::Verify { .. }),
            ..
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "models", "list", "--media"])?.command,
        Some(Commands::Models {
            action: Some(setup::ModelsAction::List { ref filters }),
            ..
        }) if filters.media
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "models", "verify"])?.command,
        Some(Commands::Models {
            action: Some(setup::ModelsAction::Verify { .. }),
            ..
        })
    ));
    #[cfg(feature = "bench")]
    {
        assert!(matches!(
            Cli::try_parse_from(["dubu", "bench", "run", "m.gguf", "--preset", "quick"])?.command,
            Some(Commands::Bench { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "bench", "hardware", "sim", "--seed", "7"])?.command,
            Some(Commands::Bench { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from([
                "dubu",
                "bench",
                "snapshot",
                "m.gguf",
                "--kind",
                "acts",
                "-o",
                "a.dubu-act"
            ])?
            .command,
            Some(Commands::Bench { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "bench", "lora", "m.gguf", "--synth", "l.gguf"])?.command,
            Some(Commands::Bench { .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "bench", "compare", "a.json", "b.json"])?.command,
            Some(Commands::Bench { .. })
        ));
    }
    assert!(matches!(
        Cli::try_parse_from(["dubu", "config", "keys"])?.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Keys { filter: None })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "config", "keys", "ssd"])?.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Keys {
                filter: Some(ref f)
            })
        }) if f == "ssd"
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "config", "set", "engine.ctx=8192"])?.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Set { .. })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "config", "unset", "engine.ctx"])?.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Unset { .. })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "config", "validate"])?.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Validate { .. })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "config", "completions", "powershell"])?.command,
        Some(Commands::Config {
            action: Some(ConfigAction::Completions { .. })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "doctor", "--fix"])?.command,
        Some(Commands::Doctor {
            fix: Some(args::DoctorFixArg::Auto),
            ..
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "doctor", "--fix", "wddm", "--percent", "85"])?.command,
        Some(Commands::Doctor {
            fix: Some(args::DoctorFixArg::Wddm),
            percent: Some(85),
            ..
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "doctor", "--fix", "dxc"])?.command,
        Some(Commands::Doctor {
            fix: Some(args::DoctorFixArg::Dxc),
            ..
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "doctor", "--fix", "rdma"])?.command,
        Some(Commands::Doctor {
            fix: Some(args::DoctorFixArg::Rdma),
            ..
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "deps"])?.command,
        Some(Commands::Deps { action: None })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "deps", "status"])?.command,
        Some(Commands::Deps {
            action: Some(args::DepsAction::Status { manifest: None })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "deps", "list", "--all"])?.command,
        Some(Commands::Deps {
            action: Some(args::DepsAction::List { all: true, .. })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from([
            "dubu",
            "deps",
            "install",
            "dxc",
            "--dry-run",
            "--force",
            "--mirror",
            "https://mirror.example",
            "--manifest",
            "m.json"
        ])?
        .command,
        Some(Commands::Deps {
            action: Some(args::DepsAction::Install {
                ref target,
                dry_run: true,
                force: true,
                mirror: Some(ref mirror),
                manifest: Some(ref manifest),
            })
        }) if target == "dxc" && mirror == "https://mirror.example" && manifest == &PathBuf::from("m.json")
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "deps", "verify"])?.command,
        Some(Commands::Deps {
            action: Some(args::DepsAction::Verify { manifest: None })
        })
    ));
    assert!(matches!(
        Cli::try_parse_from(["dubu", "deps", "clean", "--dry-run"])?.command,
        Some(Commands::Deps {
            action: Some(args::DepsAction::Clean { dry_run: true })
        })
    ));
    #[cfg(feature = "cluster")]
    {
        assert!(matches!(
            Cli::try_parse_from(["dubu", "cluster", "status"])?.command,
            Some(Commands::Cluster {
                action: ClusterAction::Status { .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "cluster", "init", "--no-tls"])?.command,
            Some(Commands::Cluster {
                action: ClusterAction::Init(_)
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "cluster", "worker", "m.gguf"])?.command,
            Some(Commands::Cluster {
                action: ClusterAction::Worker { .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "cluster", "appliance"])?.command,
            Some(Commands::Cluster {
                action: ClusterAction::Appliance { .. }
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["dubu", "cluster", "compose", "config", "--quiet"])?.command,
            Some(Commands::Cluster {
                action: ClusterAction::Compose { .. }
            })
        ));
    }

    // Retired top-level commands must be rejected.
    for retired in [
        "tui",
        "status",
        "catalog",
        "up",
        "info",
        "ops",
        "eval",
        "media",
        "lora",
        "repack",
        "worker",
        "completion",
        "profile",
        "admin",
    ] {
        assert!(
            Cli::try_parse_from(["dubu", retired]).is_err(),
            "retired top-level command '{retired}' should not parse"
        );
    }
    #[cfg(feature = "bench")]
    {
        assert!(Cli::try_parse_from(["dubu", "bench", "ingest", "run.json"]).is_err());

        // Flattened bench flags moved to config/-s must be rejected.
        assert!(
            Cli::try_parse_from(["dubu", "bench", "run", "m.gguf", "--ssd-offload", "on"]).is_err()
        );
        assert!(
            Cli::try_parse_from(["dubu", "bench", "run", "m.gguf", "--transport", "usb4-ip"])
                .is_err()
        );
    }
    #[cfg(feature = "quantize")]
    {
        assert!(Cli::try_parse_from(["dubu", "quantize", "-i", "in.gguf"]).is_err());

        let quant_adv = Cli::try_parse_from([
            "dubu",
            "quantize",
            "model.gguf",
            "--size",
            "28gb",
            "--gsq",
            "--empirical",
            "--hessians",
            "h.dubu-hes",
            "--sensitivity",
            "s.json",
        ])?;
        assert!(matches!(
            quant_adv.command,
            Some(Commands::Quantize {
                gsq: true,
                empirical: true,
                hessians: Some(ref h),
                sensitivity: Some(ref s),
                ..
            }) if h == &PathBuf::from("h.dubu-hes") && s == &PathBuf::from("s.json")
        ));

        let quant_dynamic_hq = Cli::try_parse_from([
            "dubu",
            "quantize",
            "model.gguf",
            "--size",
            "20gb",
            "--recipe",
            "dynamic-hq",
            "--auto-calibrate",
            "--calibrate-out",
            "cal_out",
            "--calibrate-chunks",
            "8",
            "--calibration-corpus",
            "code=code.txt",
            "--calibration-corpus",
            "reasoning=math.txt",
        ])?;
        assert!(matches!(
            quant_dynamic_hq.command,
            Some(Commands::Quantize {
                recipe: Some(ref r),
                auto_calibrate: true,
                calibrate_out: Some(ref co),
                calibrate_chunks: 8,
                ref calibration_corpus,
                ..
            }) if r == "dynamic-hq"
                && co == &PathBuf::from("cal_out")
                && calibration_corpus == &vec!["code=code.txt".to_owned(), "reasoning=math.txt".to_owned()]
        ));
    }

    Ok(())
}

#[test]
fn set_overrides_and_cluster_conversion_work() -> Result<()> {
    let mut cfg = DubuConfig::default();
    assert_eq!(cfg.ssd.mode.as_str(), "auto");
    cfg.apply_set("ssd.offload=always", None)?;
    assert_eq!(cfg.ssd.mode.as_str(), "always");
    cfg.apply_set("ssd.offload=off", None)?;
    assert_eq!(cfg.ssd.mode.as_str(), "off");
    assert!(cfg.apply_set("ssd.offload=on", None).is_err());
    assert!(cfg.apply_set("ssd.offload=mmap", None).is_err());
    assert!(cfg.apply_set("ssd.offload=resident", None).is_err());
    assert!(cfg.apply_set("ssd.mode=ssd", None).is_err());
    cfg.apply_set("npu.preferred_vendor=qualcomm", None)?;
    cfg.apply_set("cluster.transport=usb4-ip", None)?;
    cfg.apply_set("cluster.profile=200gb-2node", None)?;
    cfg.validate()?;
    assert_eq!(cfg.npu.preferred_vendor, Some(NpuVendor::QualcommHexagon));
    assert_eq!(cfg.cluster.profile.as_deref(), Some("200gb-2node"));
    let dist = info::dist_config_from_cluster(&cfg.cluster)?;
    assert_eq!(dist.transport, TransportKind::Usb4Ip);
    Ok(())
}

#[cfg(feature = "quantize")]
#[test]
fn quantize_size_and_output_defaults_work() -> Result<()> {
    let single = dubu_core::core::parse_size_spec_gib("28gb")?;
    let two_node = dubu_core::core::parse_size_spec_gib("200gb-2node")?;
    let four_node = dubu_core::core::parse_size_spec_gib("400gb-4node")?;
    assert_eq!(resolve_quantize_tp(None, Some(single)), 1);
    assert_eq!(resolve_quantize_tp(None, Some(two_node)), 2);
    assert_eq!(resolve_quantize_tp(None, Some(four_node)), 4);
    assert_eq!(resolve_quantize_tp(Some(3), Some(single)), 3);
    assert_eq!(resolve_quantize_tp(None, None), 1);
    assert_eq!(
        default_quantize_output(std::path::Path::new("model.gguf"), Some("28gb")),
        PathBuf::from("model-28gb")
    );
    assert_eq!(
        default_quantize_output(std::path::Path::new("model.gguf"), None),
        PathBuf::from("model-dubu")
    );
    Ok(())
}

#[test]
fn cli_has_exact_command_count_and_no_legacy_flags() {
    let cmd = Cli::command();
    let names: Vec<&str> = cmd.get_subcommands().map(clap::Command::get_name).collect();
    let expected = 10
        + usize::from(cfg!(feature = "serve"))
        + usize::from(cfg!(feature = "quantize"))
        + usize::from(cfg!(feature = "bench"))
        + usize::from(cfg!(feature = "cluster"));
    assert_eq!(
        names.len(),
        expected,
        "expected exactly {expected} top-level commands, got {names:?}"
    );
    assert!(names.contains(&"server"));
    assert!(names.contains(&"models"));
    assert!(names.contains(&"chat"));
    assert!(names.contains(&"deps"));
    assert!(names.contains(&"completions"));
    assert!(!names.contains(&"admin"));
    assert!(!names.contains(&"profile"));
}

#[test]
fn parses_server_and_power_user_flags() {
    assert!(Cli::try_parse_from(["dubu", "server", "status"]).is_ok());
    assert!(Cli::try_parse_from(["dubu", "server", "load", "qwen3-0.6b"]).is_ok());
    assert!(Cli::try_parse_from(["dubu", "server", "unload", "qwen3-0.6b"]).is_ok());
    assert!(
        Cli::try_parse_from([
            "dubu",
            "server",
            "sleep",
            "qwen3-0.6b",
            "--level",
            "1",
            "--admin-key",
            "tok"
        ])
        .is_ok()
    );
    assert!(Cli::try_parse_from(["dubu", "server", "wake", "qwen3-0.6b"]).is_ok());
    assert!(Cli::try_parse_from(["dubu", "server", "loras", "list", "qwen3-0.6b"]).is_ok());
    assert!(Cli::try_parse_from(["dubu", "server", "kv", "save", "0", "--path", "s0.kv"]).is_ok());
    assert!(
        Cli::try_parse_from([
            "dubu",
            "run",
            "-i",
            "--schema",
            "{}",
            "--grammar",
            "g.gbnf",
            "--min-p",
            "0.05",
            "--dry-multiplier",
            "0.8",
            "--rep-penalty",
            "1.1",
            "--freq-penalty",
            "0.1",
            "--pres-penalty",
            "0.2",
            "--typical-p",
            "0.95",
            "--top-n-sigma",
            "1.5",
            "--mirostat",
            "2",
            "--keep-alive",
            "5m"
        ])
        .is_ok()
    );
    #[cfg(feature = "serve")]
    assert!(Cli::try_parse_from(["dubu", "serve", "--ttl", "10m"]).is_ok());
}

#[cfg(feature = "bench")]
#[test]
fn ensure_matrix_success_errors_when_all_suites_fail() {
    let all_err = vec![
        serde_json::json!({"suite": "hardware", "status": "error", "error": "boom"}),
        serde_json::json!({"suite": "media", "status": "error", "error": "oom"}),
    ];
    assert!(ensure_matrix_success(&all_err).is_err());

    let mixed = vec![
        serde_json::json!({"suite": "hardware", "status": "ok", "error": null}),
        serde_json::json!({"suite": "media", "status": "error", "error": "oom"}),
    ];
    assert!(ensure_matrix_success(&mixed).is_ok());
}
