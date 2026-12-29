use super::*;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

#[test]
fn reproducible_schema2_registry() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let first = temp.path().join("a");
    let second = temp.path().join("b");
    publish_files(root(), &first)?;
    publish_files(root(), &second)?;
    for file in fs::read_dir(&first)? {
        let file = file?;
        assert_eq!(
            fs::read(file.path())?,
            fs::read(second.join(file.file_name()))?
        );
    }
    assert!(!first.join("catalog.json").exists());
    assert!(first.join("registry.json.sha256").is_file());
    let path = first.join("registry.json");
    let reg = Registry::open(&path)?;
    let expected: BTreeSet<_> = [
        "deepseek-4-1-flash",
        "deepseek-4-1-flash-uncensored",
        "gemma-4-31b",
        "gemma-4-31b-uncensored",
        "hy4-1-flash",
        "hy4-1-flash-uncensored",
        "ling-3-3-flash",
        "muse-glimmer-1-5",
        "muse-glimmer-1-5-uncensored",
        "nemochonk-flash-422b-a24b-preview",
        "nemochonk-flash-422b-a24b-preview-uncensored",
        "nemochonk-nano-95b-a7b-preview",
        "nemochonk-nano-95b-a7b-uncensored",
        "qwen4-35b-a3b",
        "qwen4-35b-a3b-uncensored",
    ]
    .into_iter()
    .collect();
    let actual: BTreeSet<_> = reg
        .models
        .iter()
        .filter(|(_, m)| m.tasks.contains("text-generation"))
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(actual, expected);
    let projected: BTreeSet<_> = reg
        .catalog_entries("test")
        .into_iter()
        .filter(|m| m.kind == "generation")
        .map(|m| m.id)
        .collect();
    assert_eq!(
        projected,
        expected.iter().map(|s| (*s).to_owned()).collect()
    );
    assert_eq!(reg.profiles["20gb"]["default_generation"], "gemma-4-31b");
    assert!(reg.resolve("qwen3-embedding-0.6b/20gb", &[]).is_ok());
    for (pipeline, expected_repo, expected_source) in [
        (
            "gemma-4-31b/20gb",
            "dubu-stack/gemma-4-31b-it-DUBU",
            "weights/20gb/model.dubu",
        ),
        (
            "gemma-4-31b/28gb",
            "dubu-stack/gemma-4-31b-it-DUBU",
            "weights/28gb/model.dubu",
        ),
        (
            "qwen4-35b-a3b/20gb",
            "dubu-stack/Qwen4-35B-A3B-DUBU",
            "weights/20gb/model.dubu",
        ),
        (
            "qwen4-35b-a3b/28gb",
            "dubu-stack/Qwen4-35B-A3B-DUBU",
            "weights/20gb/model.dubu",
        ),
        (
            "qwen4-35b-a3b/42gb",
            "dubu-stack/Qwen4-35B-A3B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "qwen4-35b-a3b/56gb",
            "dubu-stack/Qwen4-35B-A3B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/20gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/20gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/28gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/28gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/42gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/56gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/84gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/100gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/180gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/200gb-2node",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/400gb-4node",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5/480gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "nemochonk-nano-95b-a7b-preview/42gb",
            "dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "nemochonk-nano-95b-a7b-preview/56gb",
            "dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU",
            "weights/56gb/model.dubu",
        ),
    ] {
        let resolved = reg.resolve(pipeline, &[])?;
        assert_eq!(resolved.pipeline.slots.len(), 1, "{pipeline}");
        let slot = resolved.pipeline.slots.values().next().unwrap();
        assert_eq!(slot.repo, expected_repo, "{pipeline}");
        assert_eq!(slot.path, expected_source, "{pipeline}");
    }
    let tp2 = reg.resolve("deepseek-4-1-flash/200gb-2node", &[])?;
    assert_eq!(tp2.pipeline.slots.len(), 3);
    assert!(
        tp2.pipeline
            .slots
            .values()
            .all(|slot| slot.repo == "dubu-stack/DeepSeek-V4.1-Flash-1214-DUBU")
    );
    assert!(
        tp2.pipeline
            .slots
            .values()
            .any(|slot| slot.path == "tables/engram/fp8/engram.dubu")
    );
    let hy4_84 = reg.resolve("hy4-1-flash/84gb", &[])?;
    assert_eq!(hy4_84.pipeline.slots.len(), 2);
    assert!(
        hy4_84
            .pipeline
            .slots
            .values()
            .all(|slot| slot.repo == "dubu-stack/Hy4.1-flash-DUBU")
    );
    assert!(
        hy4_84
            .pipeline
            .slots
            .values()
            .any(|slot| slot.path == "weights/84gb/model.dubu")
    );
    assert!(
        hy4_84
            .pipeline
            .slots
            .values()
            .any(|slot| slot.path == "tables/engram/q8_0/engram.dubu")
    );
    let flash_180 = reg.resolve("nemochonk-flash-422b-a24b-preview/180gb", &[])?;
    assert_eq!(flash_180.pipeline.slots.len(), 1);
    let flash_180_slot = flash_180.pipeline.slots.values().next().unwrap();
    assert_eq!(
        flash_180_slot.repo,
        "dubu-stack/NemoChonk-Flash-422B-A24B-Preview-DUBU"
    );
    assert_eq!(flash_180_slot.path, "weights/180gb/model.dubu");
    let flash_tp2 = reg.resolve("nemochonk-flash-422b-a24b-preview/200gb-2node", &[])?;
    assert_eq!(flash_tp2.pipeline.slots.len(), 2);
    assert!(
        flash_tp2
            .pipeline
            .slots
            .values()
            .all(|slot| slot.repo == "dubu-stack/NemoChonk-Flash-422B-A24B-Preview-DUBU")
    );
    let ling_tp2 = reg.resolve("ling-3-3-flash/200gb-2node", &[])?;
    assert_eq!(ling_tp2.pipeline.slots.len(), 2);
    assert!(
        ling_tp2
            .pipeline
            .slots
            .values()
            .all(|slot| slot.repo == "dubu-stack/Ling-3.3-flash-DUBU")
    );
    for (pipeline, expected_repo, expected_source) in [
        (
            "qwen4-35b-a3b-uncensored/20gb",
            "dubu-stack/Qwen4-35B-A3B-Uncensored-DUBU",
            "weights/20gb/model.dubu",
        ),
        (
            "qwen4-35b-a3b-uncensored/42gb",
            "dubu-stack/Qwen4-35B-A3B-Uncensored-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5-uncensored/20gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-Uncensored-DUBU",
            "weights/20gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5-uncensored/28gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-Uncensored-DUBU",
            "weights/28gb/model.dubu",
        ),
        (
            "muse-glimmer-1-5-uncensored/42gb",
            "dubu-stack/Muse-Glimmer-1.5-30B-Uncensored-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "nemochonk-nano-95b-a7b-uncensored/42gb",
            "dubu-stack/NemoChonk-Nano-95B-A7B-Uncensored-DUBU",
            "weights/42gb/model.dubu",
        ),
        (
            "nemochonk-nano-95b-a7b-uncensored/56gb",
            "dubu-stack/NemoChonk-Nano-95B-A7B-Uncensored-DUBU",
            "weights/56gb/model.dubu",
        ),
    ] {
        let resolved = reg.resolve(pipeline, &[])?;
        assert_eq!(resolved.pipeline.slots.len(), 1, "{pipeline}");
        let slot = resolved.pipeline.slots.values().next().unwrap();
        assert_eq!(slot.repo, expected_repo, "{pipeline}");
        assert_eq!(slot.path, expected_source, "{pipeline}");
    }
    let ds_unc_tp2 = reg.resolve("deepseek-4-1-flash-uncensored/200gb-2node", &[])?;
    assert_eq!(ds_unc_tp2.pipeline.slots.len(), 3);
    assert!(
        ds_unc_tp2
            .pipeline
            .slots
            .values()
            .all(|slot| slot.repo == "dubu-stack/DeepSeek-V4.1-Flash-1214-Uncensored-DUBU")
    );
    assert!(
        ds_unc_tp2
            .pipeline
            .slots
            .values()
            .any(|slot| slot.path == "tables/engram/fp8/engram.dubu")
    );
    assert_eq!(
        reg.workflows.len(),
        documents(&root().join("catalog/media/workflows"))?.len()
    );
    for profile in ["400gb-4node", "480gb"] {
        let gguf = reg.resolve(&format!("deepseek-4-1-flash/{profile}"), &[])?;
        assert_eq!(gguf.pipeline.slots.len(), 9);
        assert!(
            gguf.pipeline
                .slots
                .values()
                .all(|c| c.repo == "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
                    && c.path.contains("Flash-1214-UD-Q8_K_XL")
                    && c.revision == "d84dcdef7b153330554f89c54070152486b12b8f")
        );
    }
    assert!(field(&reg.recipes["deepseek-4-1-flash"], "source_repo")?.contains("1214"));
    for profile in ["400gb-4node", "480gb"] {
        let gguf = reg.resolve(&format!("nemochonk-flash-422b-a24b-preview/{profile}"), &[])?;
        assert_eq!(gguf.pipeline.slots.len(), 3);
        assert!(gguf.pipeline.slots.values().all(|c| {
            c.repo == "ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF"
                && c.revision == "0ae3ff0111b4c61970dbc979d863cb626a465179"
        }));
    }
    fs::write(&path, b"{}")?;
    assert!(Registry::open(&path).is_err());
    Ok(())
}

#[test]
fn scoped_adapters_and_shared_encoders() -> Result<()> {
    let mut reg = Registry::compile(root())?;
    let magi = reg.resolve("magi-2/magi2", &[])?;
    for i in 1..=41 {
        let shard = &magi.pipeline.slots[&format!("diffusion.{i:05}")];
        let file = format!("model-{i:05}-of-00041.safetensors");
        assert_eq!(shard.role, "diffusion");
        assert_eq!(shard.path, file);
        assert_eq!(shard.target, format!("diffusion_models/magi2/{file}"));
        assert!(magi.artifacts.contains_key(&shard.sha256));
    }
    let krea = "krea-2-turbo-bf16/krea2";
    let flux = "flux-3-image-klein/flux3_klein";
    let style = ["retro-anime".to_owned()];
    let a = reg.resolve(krea, &style)?;
    let b = reg.resolve(flux, &[])?;
    assert_eq!(
        a.pipeline.slots["clip"].sha256,
        b.pipeline.slots["clip"].sha256
    );
    assert_eq!(a.artifacts.len(), 4);
    assert!(reg.resolve(flux, &style).is_err());
    assert!(reg.resolve(krea, &["unknown".into()]).is_err());
    let clip = reg
        .pipelines
        .get_mut(krea)
        .unwrap()
        .slots
        .get_mut("clip")
        .unwrap();
    clip.target = "../escape".into();
    assert!(reg.resolve(krea, &[]).is_err());
    Ok(())
}

#[test]
fn alternative_tables_share_the_same_weight_blob() -> Result<()> {
    let home = tempfile::tempdir()?;
    let cache = home.path().join("blobs/sha256");
    fs::create_dir_all(&cache)?;
    let mut reg = Registry {
        schema: 2,
        ..Default::default()
    };
    for table in ["fp8", "q4"] {
        let mut files = Vec::new();
        for (role, data) in [("weights", "base"), ("engram", table)] {
            let sha = digest(data.as_bytes());
            fs::write(cache.join(&sha), data)?;
            files.push(json!({"role":role,"slot":role,"repo":"test/test","revision":"a".repeat(40),"path":format!("{role}.dubu"),"bytes":data.len(),"sha256":sha}));
        }
        reg.native(
            table,
            json!({"kind":"generation","id":"demo","files":files}),
        )?;
        let lock = reg.resolve(&format!("demo/{table}"), &[])?;
        let path = lock.install(home.path())?;
        assert_eq!(fs::read_to_string(path.join("models/engram.dubu"))?, table);
        assert_eq!(lock.install(home.path())?, path);
    }
    assert_eq!(fs::read_dir(cache)?.count(), 3);
    assert!(reg.resolve("demo/q6", &[]).is_err());
    Ok(())
}
