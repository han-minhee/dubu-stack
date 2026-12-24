use anyhow::Result;
use dubu::tooling::catalog::profile::{Model, inspect_model};
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Deserialize)]
struct Geometry {
    model: Value,
    fields: Map<String, Value>,
    bytes: u64,
}

fn string(output: &mut Vec<u8>, value: &str) {
    output.extend((value.len() as u64).to_le_bytes());
    output.extend(value.as_bytes());
}

fn scalar(output: &mut Vec<u8>, value: &Value) -> u32 {
    match value {
        Value::Bool(value) => {
            output.push(u8::from(*value));
            7
        }
        Value::String(value) => {
            string(output, value);
            8
        }
        value => {
            output.extend(
                value
                    .as_u64()
                    .expect("unsigned fixture field")
                    .to_le_bytes(),
            );
            10
        }
    }
}

fn field(output: &mut Vec<u8>, value: &Value) -> u32 {
    if let Some(items) = value.as_array() {
        let mut data = Vec::new();
        let kind = scalar(&mut data, &items[0]);
        output.extend(kind.to_le_bytes());
        output.extend((items.len() as u64).to_le_bytes());
        output.extend(data);
        for item in &items[1..] {
            assert_eq!(scalar(output, item), kind);
        }
        9
    } else {
        scalar(output, value)
    }
}

fn gguf(fields: &Map<String, Value>, columns: u64, kind: u32, payload_bytes: usize) -> Vec<u8> {
    let mut output = Vec::from(*b"GGUF");
    output.extend(3u32.to_le_bytes());
    output.extend(1u64.to_le_bytes());
    output.extend((fields.len() as u64).to_le_bytes());
    for (name, value) in fields {
        string(&mut output, name);
        let mut payload = Vec::new();
        let kind = field(&mut payload, value);
        output.extend(kind.to_le_bytes());
        output.extend(payload);
    }
    string(&mut output, "test.weight");
    output.extend(1u32.to_le_bytes());
    output.extend(columns.to_le_bytes());
    output.extend(kind.to_le_bytes());
    output.extend(0u64.to_le_bytes());
    output.resize(output.len().next_multiple_of(32) + payload_bytes, 0);
    output
}

#[test]
fn shared_python_gguf_geometry() -> Result<()> {
    let cases: Vec<Geometry> = serde_json::from_str(include_str!("fixtures/gguf-geometry.json"))?;
    let scratch = tempfile::tempdir()?;
    let name = "fixture.gguf";
    for mut case in cases {
        if case.model["id"] == "hy4-flash" {
            case.fields.insert(
                "hy_v4_flash.engram.token_map".into(),
                json!(vec![0; 33_000]),
            );
        }
        let bytes = gguf(&case.fields, 32, 8, 34);
        case.model["files"] = json!([{"path":name,"bytes":bytes.len(),"sha256":"unused"}]);
        let model: Model = serde_json::from_value(case.model)?;
        std::fs::write(scratch.path().join(name), bytes)?;
        assert_eq!(
            inspect_model(&model, scratch.path())?,
            case.bytes,
            "{}",
            model.id
        );
    }
    Ok(())
}

#[test]
fn minimax_rejects_iq1_in_a_later_shard() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let first_name = "test-00001-of-00002.gguf";
    let second_name = "test-00002-of-00002.gguf";
    let first = gguf(
        json!({"general.architecture":"minimax-m3","split.no":0,"split.count":2})
            .as_object()
            .unwrap(),
        256,
        18,
        98,
    );
    let second = gguf(
        json!({"split.no":1,"split.count":2}).as_object().unwrap(),
        256,
        19,
        50,
    );
    std::fs::write(scratch.path().join(first_name), &first)?;
    std::fs::write(scratch.path().join(second_name), &second)?;
    let model: Model = serde_json::from_value(json!({
        "id":"minimax-m3-1-flash","kind":"generation","context":32768,"slots":1,"cache":"q4",
        "files":[
            {"path":first_name,"bytes":first.len(),"sha256":"unused"},
            {"path":second_name,"bytes":second.len(),"sha256":"unused"}
        ]
    }))?;
    let error = inspect_model(&model, scratch.path()).unwrap_err();
    assert!(
        error
            .root_cause()
            .to_string()
            .contains("MiniMax weights must use Q3 or higher")
    );
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn offline_staging_resumes_and_reuses_sha_keyed_blobs() -> Result<()> {
    use std::collections::BTreeMap;

    use dubu::tooling::catalog::profile::{Manifest, ModelDoc};
    use dubu::tooling::catalog::stage::{Hub, VerifyMode, stage};
    use sha2::{Digest, Sha256};

    let cases: Vec<Geometry> = serde_json::from_str(include_str!("fixtures/gguf-geometry.json"))?;
    let fixture = cases
        .into_iter()
        .find(|case| case.model["id"] == "test-llama")
        .expect("test-llama fixture");
    let bytes = gguf(&fixture.fields, 32, 8, 34);
    let sha = hex::encode(Sha256::digest(&bytes));
    let model_doc: ModelDoc = serde_json::from_value(json!({
        "schema": 1,
        "id": fixture.model["id"],
        "kind": fixture.model["kind"],
        "context": fixture.model["context"],
        "slots": fixture.model["slots"],
        "cache": fixture.model["cache"],
        "default_variant": "default",
        "variants": {
            "default": {
                "files": [{"path":"weights/test.gguf","bytes":bytes.len(),"sha256":sha}],
                "kv_bytes_by_context": {
                    fixture.model["context"].to_string(): fixture.bytes
                }
            }
        }
    }))?;
    let models = BTreeMap::from([(model_doc.id.clone(), model_doc)]);
    let manifest = Manifest::parse_with_models(
        &serde_json::to_vec(&json!({
            "schema": 2,
            "nodes": 1,
            "status": "qualified",
            "limit_gib": [12],
            "models": [{"id": "test-llama", "variant": "default"}]
        }))?,
        &models,
        1,
        false,
    )?;
    let dir = tempfile::tempdir()?;
    let blob = dir.path().join(&sha);
    let partial = blob.with_extension("part");
    let hub = Hub {
        repo: "",
        revision: "",
        token: "",
    };

    std::fs::write(&partial, &bytes[..10])?;
    assert!(stage(&manifest, dir.path(), &hub, true, VerifyMode::Buffered).is_err());
    assert_eq!(std::fs::read(&partial)?, &bytes[..10]);
    std::fs::write(&partial, &bytes)?;
    let staged = stage(&manifest, dir.path(), &hub, true, VerifyMode::Buffered)?;
    assert!(!partial.exists());
    assert_eq!(staged[0].kv_bytes, fixture.bytes);
    let runtime = dir.path().join("run");
    let alias = staged[0].runtime_model(&runtime, &manifest.models[0])?;
    assert_eq!(alias, runtime.join("models/chat/test-llama/test.gguf"));
    assert_eq!(alias.canonicalize()?, staged[0].first);
    assert_eq!(
        staged[0].runtime_model(&runtime, &manifest.models[0])?,
        alias
    );

    assert_eq!(std::fs::read(&staged[0].first)?, bytes);
    assert_eq!(
        stage(&manifest, dir.path(), &hub, true, VerifyMode::Buffered)?[0].first,
        staged[0].first
    );
    std::fs::write(blob, vec![0; bytes.len()])?;
    assert!(stage(&manifest, dir.path(), &hub, true, VerifyMode::Buffered).is_err());
    Ok(())
}
