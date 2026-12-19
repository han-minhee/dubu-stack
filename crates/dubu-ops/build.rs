use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let catalog_dir = manifest_dir.join("../../catalog");
    let generation_path = catalog_dir.join("generation.json");
    let profiles_dir = catalog_dir.join("profiles");

    println!("cargo:rerun-if-changed=../../catalog/generation.json");
    println!("cargo:rerun-if-changed=../../catalog/profiles");

    let generation_json = fs::read_to_string(&generation_path).ok();
    let mut profiles: Vec<(String, String)> = Vec::new();
    if let Ok(entries) = fs::read_dir(&profiles_dir) {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|item| item.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        paths.sort();
        for path in paths {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                println!("cargo:rerun-if-changed=../../catalog/profiles/{name}");
                if let Ok(raw) = fs::read_to_string(&path) {
                    profiles.push((name.to_owned(), raw));
                }
            }
        }
    }

    let mut out = String::new();
    match generation_json {
        Some(raw) => {
            out.push_str(&format!(
                "pub(crate) const EMBEDDED_GENERATION_JSON: Option<&str> = Some({raw:?});\n"
            ));
        }
        None => {
            out.push_str("pub(crate) const EMBEDDED_GENERATION_JSON: Option<&str> = None;\n");
        }
    }
    out.push_str("pub(crate) const EMBEDDED_PROFILE_MANIFESTS: &[(&str, &str)] = &[\n");
    for (name, raw) in &profiles {
        out.push_str(&format!("    ({name:?}, {raw:?}),\n"));
    }
    out.push_str("];\n");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    fs::write(out_dir.join("embedded_catalog.rs"), out).expect("write embedded_catalog.rs");
}
