use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn collect_json_dir(dir: &Path, rerun_prefix: &str) -> Vec<(String, String)> {
    let mut items = Vec::new();
    println!("cargo:rerun-if-changed={rerun_prefix}");
    if let Ok(entries) = fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries
            .map(|e| e.expect("read catalog directory entry").path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        paths.sort();
        for path in paths {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                println!("cargo:rerun-if-changed={rerun_prefix}/{name}");
                let raw = fs::read_to_string(&path).expect("read packaged catalog entry");
                items.push((name.to_owned(), raw));
            }
        }
    }
    items
}

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let catalog_dir = manifest_dir.join("catalog");
    let models = collect_json_dir(&catalog_dir.join("models"), "catalog/models");
    let profiles = collect_json_dir(&catalog_dir.join("profiles"), "catalog/profiles");

    assert!(
        !models.is_empty() && !profiles.is_empty(),
        "missing packaged catalog"
    );
    let mut out = String::new();
    out.push_str("pub(crate) const EMBEDDED_MODELS: &[(&str, &str)] = &[\n");
    for (name, raw) in &models {
        out.push_str(&format!("    ({name:?}, {raw:?}),\n"));
    }
    out.push_str("];\n");
    out.push_str("pub(crate) const EMBEDDED_PROFILE_MANIFESTS: &[(&str, &str)] = &[\n");
    for (name, raw) in &profiles {
        out.push_str(&format!("    ({name:?}, {raw:?}),\n"));
    }
    out.push_str("];\n");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    fs::write(out_dir.join("embedded_catalog.rs"), out).expect("write embedded_catalog.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let bridge_src = manifest_dir.join("src/npu/backend/apple_ane_bridge.m");
        println!("cargo:rerun-if-changed=src/npu/backend/apple_ane_bridge.m");
        let obj = out_dir.join("apple_ane_bridge.o");
        let lib = out_dir.join("libdubu_apple_ane_bridge.a");

        let cc_status = std::process::Command::new("clang")
            .args(["-O3", "-fobjc-arc", "-fPIC", "-Wall", "-Wextra", "-c"])
            .arg(&bridge_src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("invoke clang to compile apple_ane_bridge.m");
        assert!(
            cc_status.success(),
            "clang failed to compile apple_ane_bridge.m ({cc_status})"
        );

        let ar_status = std::process::Command::new("ar")
            .args(["rcs"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("invoke ar to archive libdubu_apple_ane_bridge.a");
        assert!(
            ar_status.success(),
            "ar failed to archive libdubu_apple_ane_bridge.a ({ar_status})"
        );

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=dubu_apple_ane_bridge");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=IOSurface");
    }
}
