"""Compile standalone consumers without workspace feature unification or inference."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("CARGO_TARGET_DIR", str(root / "target"))


def check(features="", forbidden=None, source=None):
    (project / "src/lib.rs").write_text(
        forbidden
        or source
        or "pub use dubu::{Model, ModelBuilder, GenerateParams, TokenEvent, GenerationStats};",
        encoding="utf-8",
    )
    cmd = ["cargo", "check", "--offline", "--manifest-path", str(project / "Cargo.toml"),
           "--message-format=short"]
    if features:
        cmd += ["--features", features]
    result = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
    if forbidden:
        if result.returncode and any(code in result.stderr for code in ("E0603", "E0432", "E0599")):
            return
    elif not result.returncode:
        return
    raise SystemExit(result.stderr + f"unexpected API result for {features} {forbidden}")


with tempfile.TemporaryDirectory() as tmp:
    project = Path(tmp)
    (project / "src").mkdir()
    shutil.copyfile(root / "Cargo.lock", project / "Cargo.lock")
    (project / "Cargo.toml").write_text(f"""[package]
name = "api-consumer"
version = "0.0.0"
edition = "2024"
[dependencies]
dubu = {{ path = {json.dumps((root / 'crates/dubu').as_posix())} }}
dubu-server = {{ path = {json.dumps((root / 'crates/dubu-server').as_posix())}, optional = true }}
""", encoding="utf-8")
    check()
    for item in ("engine", "tooling", "research", "serving"):
        check(forbidden=f"pub use dubu::{item};")
    check(forbidden="pub fn probe(m: &dubu::Model) { let _ = m.server_parts(); }")
    check("dubu/research", source="pub use dubu::research::engine::Engine;")
    check("dubu-server", source="pub use dubu_server::router;")
    check("dubu-server", forbidden="pub use dubu::engine;")
print("Standalone inference, research and server API checks passed")
