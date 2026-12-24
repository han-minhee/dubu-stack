use std::path::PathBuf;

use dubu::tooling::catalog::verify_catalog;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn checked_in_catalog_verifies_cleanly() {
    let report = verify_catalog(&workspace_root()).unwrap();
    assert!(report.ok, "catalog errors: {:?}", report.errors);
    assert!(report.models_checked >= 9);
    assert_eq!(report.profiles_checked, 10);
    assert!(report.media_models_checked > 0);
}
