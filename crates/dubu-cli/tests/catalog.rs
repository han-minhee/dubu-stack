use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
};

#[test]
fn catalog_fetch_rejects_mismatched_registry() {
    for file in [true, false] {
        check_registry(file);
    }
}

fn check_registry(file: bool) {
    const REV: &str = "0123456789abcdef0123456789abcdef01234567";
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", server.local_addr().unwrap());
    std::thread::spawn(move || {
        for body in [r#"{"registry":{"schema":2,"sha256":"wrong"}}"#, "{}"] {
            let (mut stream, _) = server.accept().unwrap();
            let mut request = [0; 4096];
            let len = stream.read(&mut request).unwrap();
            let headers = String::from_utf8_lossy(&request[..len]).to_lowercase();
            assert!(headers.contains(&format!("example/catalog/resolve/{REV}/")));
            assert!(headers.contains("authorization: bearer fixture-only"));
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    let profile = tempfile::tempdir().unwrap();
    std::fs::write(profile.path().join("dubu.toml"), "setup_version = 1\n").unwrap();
    let path = profile.path().join("token");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dubu"));
    if file {
        std::fs::write(&path, "fixture-only\n").unwrap();
        let mut perms = path.metadata().unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&path, perms).unwrap();
        cmd.env_remove("HF_TOKEN");
    } else {
        cmd.env("HF_TOKEN", "fixture-only");
    }
    let output = cmd
        .env("DUBU_HOME", profile.path())
        .env_remove("DUBU_CONFIG_PATH")
        .args(["models", "resolve", "demo/starter"])
        .env("DUBU_HUB__ENDPOINT", endpoint)
        .env("DUBU_HUB__REPO", "example/catalog")
        .env("DUBU_HUB__REVISION", REV)
        .env("NO_PROXY", "127.0.0.1")
        .env("HF_TOKEN_FILE", path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("fixture-only"));
    assert!(
        !output.status.success() && stderr.contains("registry checksum mismatch"),
        "{stderr}"
    );
}
