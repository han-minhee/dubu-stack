use std::process::Command;

#[test]
fn headless_invocations_require_an_initialized_profile() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selected.toml");
    let run = |arg| {
        Command::new(env!("CARGO_BIN_EXE_dubu"))
            .env("DUBU_HOME", dir.path())
            .arg("--config")
            .arg(&path)
            .arg(arg)
            .output()
            .unwrap()
    };
    for arg in ["--help", "--version", "hello", "serve"] {
        let output = run(arg);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("setup required"));
        assert!(!path.exists());
    }
    std::fs::write(&path, "[server]\nport = 21234\n").unwrap();
    assert!(!run("--help").status.success());
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "[server]\nport = 21234\n"
    );
    std::fs::write(&path, "setup_version = 1\n").unwrap();
    assert!(run("--help").status.success());
}

#[test]
fn unattended_init_writes_one_json_document() {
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
    assert_eq!(
        saved.parse::<toml::Table>().unwrap()["setup_version"].as_integer(),
        Some(1)
    );
}
