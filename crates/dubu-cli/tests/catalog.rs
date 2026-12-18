use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
};

#[test]
fn catalog_fetch_rejects_mismatched_registry() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", server.local_addr().unwrap());
    std::thread::spawn(move || {
        for body in [r#"{"registry":{"schema":2,"sha256":"wrong"}}"#, "{}"] {
            let (mut stream, _) = server.accept().unwrap();
            let mut request = [0; 4096];
            assert!(stream.read(&mut request).unwrap() > 0);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    let output = Command::new(env!("CARGO_BIN_EXE_dubu"))
        .args(["ops", "catalog-resolve", "demo/starter"])
        .env("DUBU_HF_ENDPOINT", endpoint)
        .env("DUBU_HF_REPO", "example/catalog")
        .env("DUBU_HF_REVISION", "main")
        .env("NO_PROXY", "127.0.0.1")
        .env_remove("HF_TOKEN")
        .env_remove("HF_TOKEN_FILE")
        .env_remove("DUBU_HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && stderr.contains("registry checksum mismatch"),
        "{stderr}"
    );
}
