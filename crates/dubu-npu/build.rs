use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let bridge_src = manifest_dir.join("src/npu/backend/apple_ane_bridge.m");
    println!("cargo:rerun-if-changed=src/npu/backend/apple_ane_bridge.m");

    let obj = out_dir.join("apple_ane_bridge.o");
    let lib = out_dir.join("libdubu_apple_ane_bridge.a");

    let cc_status = Command::new("clang")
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

    let ar_status = Command::new("ar")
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
