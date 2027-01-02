use std::process::Command;

#[test]
fn cli_commands_work_without_prior_setup() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selected.toml");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_dubu"))
            .env("DUBU_HOME", dir.path())
            .arg("--config")
            .arg(&path)
            .args(args)
            .output()
            .unwrap()
    };
    let commands: Vec<&[&str]> = [
        &["--help"][..],
        &["--version"][..],
        &["config", "keys"][..],
        &["config", "keys", "ssd"][..],
        &["deps", "--json", "status"][..],
        &["deps", "--json", "list"][..],
        &["doctor", "--json"][..],
    ]
    .into_iter()
    .chain(cfg!(feature = "cluster").then_some(&["cluster", "--help"][..]))
    .collect();
    for args in commands {
        let output = run(args);
        assert!(
            output.status.success(),
            "dubu {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !path.exists(),
            "dubu {args:?} should not create dubu.toml implicitly"
        );
    }
    let doctor: serde_json::Value =
        serde_json::from_slice(&run(&["doctor", "--json"]).stdout).unwrap();
    assert!(doctor.is_object());
    let deps: serde_json::Value =
        serde_json::from_slice(&run(&["--json", "deps", "status"]).stdout).unwrap();
    assert!(deps["report"].is_object());
    assert!(deps["managed_artifacts"]["entries"].is_array());
}

#[test]
fn unattended_init_writes_one_json_document_and_minimal_config() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_dubu"))
        .env("DUBU_HOME", dir.path())
        .env_remove("DUBU_CONFIG_PATH")
        .env("RUST_LOG", "warn")
        .args(["--json", "init"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(report.is_object());
    let saved = std::fs::read_to_string(dir.path().join("dubu.toml")).unwrap();
    let table = saved.parse::<toml::Table>().unwrap();
    assert_eq!(table["setup_version"].as_integer(), Some(1));
    assert!(table.contains_key("runtime"));
    assert!(table.contains_key("server"));
    // Unchanged advanced sections stay omitted so hardware defaults apply cleanly.
    assert!(!table.contains_key("admission"));
    assert!(!table.contains_key("media"));
    assert!(!table.contains_key("cluster"));
}
