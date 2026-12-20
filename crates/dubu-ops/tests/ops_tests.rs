use std::path::PathBuf;

use dubu_ops::verify_catalog;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn checked_in_catalog_verifies_cleanly() {
    let report = verify_catalog(&workspace_root()).unwrap();
    assert!(report.ok, "catalog errors: {:?}", report.errors);
    assert!(report.recipes_checked > 0);
    assert!(report.profiles_checked > 0);
    assert!(report.media_lock_models > 0);
}

#[test]
fn bundled_assets_match_workspace_sources() {
    let root = workspace_root();
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let norm = |p: PathBuf| std::fs::read_to_string(p).unwrap().replace("\r\n", "\n");
    assert_eq!(
        norm(crate_root.join("assets/qwen3-1-node.json")),
        norm(root.join("deploy/examples/qwen3-1-node.json")),
        "bundled qwen3-1-node.json drifted from deploy/examples/qwen3-1-node.json"
    );
}
