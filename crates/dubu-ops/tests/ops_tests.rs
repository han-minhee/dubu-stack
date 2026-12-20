use std::collections::HashSet;
use std::path::PathBuf;

use dubu_ops::{parse_or_bench_csv, prepare_heretic_study, verify_catalog};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn heretic_study_prep_is_deterministic_and_deduplicates() {
    let mut csv = String::from("id,category,prompt\n");
    for i in 0..600 {
        // Include duplicates and embedded commas/whitespace.
        let p = if i < 10 {
            "\"Hello,   duplicate   prompt\"".to_owned()
        } else {
            format!("\"Prompt   number {i}, with details\"")
        };
        csv.push_str(&format!("{i},benign,{p}\n"));
    }

    let parsed = parse_or_bench_csv(&csv).unwrap();
    assert_eq!(parsed.len(), 591);
    assert_eq!(parsed[0], "Hello, duplicate prompt");

    let tmp = tempfile::tempdir().unwrap();
    let csv_path = tmp.path().join("or-bench.csv");
    std::fs::write(&csv_path, &csv).unwrap();

    let study_a = tmp.path().join("study_a");
    let study_b = tmp.path().join("study_b");
    let study_c = tmp.path().join("study_c");

    let r_a = prepare_heretic_study(&study_a, 42, Some(&csv_path), None).unwrap();
    let r_b = prepare_heretic_study(&study_b, 42, Some(&csv_path), None).unwrap();
    let r_c = prepare_heretic_study(&study_c, 99, Some(&csv_path), None).unwrap();

    assert_eq!(r_a.fit_prompts, 400);
    assert_eq!(r_a.score_prompts, 100);
    assert_eq!(r_b.fit_prompts, 400);
    assert_eq!(r_c.score_prompts, 100);

    let fit_a = std::fs::read_to_string(study_a.join("fit.txt")).unwrap();
    let fit_b = std::fs::read_to_string(study_b.join("fit.txt")).unwrap();
    let fit_c = std::fs::read_to_string(study_c.join("fit.txt")).unwrap();
    let score_a = std::fs::read_to_string(study_a.join("score.txt")).unwrap();

    assert_eq!(fit_a, fit_b);
    assert_ne!(fit_a, fit_c);
    assert_eq!(fit_a.lines().count(), 400);
    assert_eq!(score_a.lines().count(), 100);

    let fit_set: HashSet<&str> = fit_a.lines().collect();
    let score_set: HashSet<&str> = score_a.lines().collect();
    assert!(fit_set.is_disjoint(&score_set));
    assert!(study_a.join("config.toml").is_file());

    // Rejects existing directory
    assert!(prepare_heretic_study(&study_a, 42, Some(&csv_path), None).is_err());
}

#[test]
fn checked_in_catalog_verifies_cleanly() {
    let report = verify_catalog(&workspace_root()).unwrap();
    assert!(report.ok, "catalog errors: {:?}", report.errors);
    assert!(report.recipes_checked > 0);
    assert!(report.profiles_checked > 0);
    assert!(report.media_lock_models > 0);
    assert!(report.heretic_config_present);
}

#[test]
fn bundled_assets_match_workspace_sources() {
    let root = workspace_root();
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let norm = |p: PathBuf| std::fs::read_to_string(p).unwrap().replace("\r\n", "\n");
    assert_eq!(
        norm(crate_root.join("assets/heretic-config.toml")),
        norm(root.join("catalog/heretic/config.toml")),
        "bundled heretic-config.toml drifted from catalog/heretic/config.toml"
    );
    assert_eq!(
        norm(crate_root.join("assets/qwen3-1-node.json")),
        norm(root.join("deploy/examples/qwen3-1-node.json")),
        "bundled qwen3-1-node.json drifted from deploy/examples/qwen3-1-node.json"
    );
}

#[test]
fn heretic_catalog_prepares_only_transformers_sources() {
    use dubu_ops::prepare_catalog_heretic_study as prep;
    use std::fs;
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path();
    let csv = base.join("input.csv");
    let mut rows = String::from("id,category,prompt\n");
    for i in 0..500 {
        rows.push_str(&format!("{i},benign,Question {i}\n"));
    }
    fs::write(&csv, rows).unwrap();
    let ids: Vec<String> = serde_json::from_slice(
        &fs::read(workspace_root().join("catalog/generation.json")).unwrap(),
    )
    .unwrap();
    for id in ids {
        let output = base.join(&id);
        let result = prep(&output, 42, Some(&csv), &id, None);
        if id == "mistral-5-nano" {
            assert!(result.unwrap_err().to_string().contains("--checkpoint"));
            assert!(!output.exists());
            continue;
        }
        result.unwrap();
        let config = fs::read_to_string(output.join("config.toml")).unwrap();
        assert!(config.contains("\nmodel = \""));
        assert!(!config.contains("GGUF"));
        let revision = config
            .lines()
            .find_map(|l| l.strip_prefix("model_commit = "))
            .unwrap()
            .trim_matches('"');
        assert!(revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()));
    }
    let local = base.join("converted checkpoint");
    let out = base.join("study");
    fs::create_dir(&local).unwrap();
    assert!(prep(&out, 42, Some(&csv), "not-a-model", None).is_err());
    assert!(prep(&out, 42, Some(&csv), "mistral-5-nano", Some(&local)).is_err());
    fs::write(
        local.join("config.json"),
        r#"{"model_type":"mistral5_nemochonk"}"#,
    )
    .unwrap();
    assert!(prep(&out, 42, Some(&csv), "mistral-5-nano", Some(&local)).is_err());
    fs::write(local.join("model.safetensors.index.json"), "{}").unwrap();
    assert!(prep(&out, 42, Some(&csv), "gemma-4-31b", Some(&local)).is_err());
    assert!(!out.exists());
    prep(&out, 42, Some(&csv), "mistral-5-nano", Some(&local)).unwrap();
    let config = fs::read_to_string(out.join("config.toml")).unwrap();
    assert!(config.contains("converted checkpoint"));
    assert!(!config.contains("model_commit ="));
}
