use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

pub const DEFAULT_WORKFLOWS_DIR: &str = "catalog/media/workflows";

pub fn allowed_krea_size(size: &str) -> Option<(u32, u32)> {
    match size {
        "1536x1024" => Some((1536, 1024)),
        "1472x1104" => Some((1472, 1104)),
        "1024x1024" => Some((1024, 1024)),
        "768x512" => Some((768, 512)),
        "736x552" => Some((736, 552)),
        _ => None,
    }
}

pub fn allowed_h3_size(kind: &str, size: &str) -> Option<(u32, u32)> {
    match (kind, size) {
        ("cover", "1536x1152") => Some((1536, 1152)),
        ("cover", "768x576") => Some((768, 576)),
        ("portrait", "1152x1536") => Some((1152, 1536)),
        ("portrait", "576x768") => Some((576, 768)),
        _ => None,
    }
}

pub fn allowed_wan22_size(size: &str) -> Option<(u32, u32)> {
    match size {
        "1280x704" => Some((1280, 704)),
        "832x480" => Some((832, 480)),
        _ => None,
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

/// Deterministic canonical JSON SHA-256 digest matching `json.dumps(..., sort_keys=True, separators=(",", ":"))`.
pub fn canonical_digest(value: &Value) -> String {
    fn write_canonical(val: &Value, out: &mut String) {
        match val {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => {
                out.push_str(&serde_json::to_string(s).expect("string JSON serialization"));
            }
            Value::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_canonical(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                let sorted: BTreeMap<&str, &Value> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                out.push('{');
                for (i, (k, v)) in sorted.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).expect("key JSON serialization"));
                    out.push(':');
                    write_canonical(v, out);
                }
                out.push('}');
            }
        }
    }
    let mut encoded = String::new();
    write_canonical(value, &mut encoded);
    sha256_bytes(encoded.as_bytes())
}

pub fn load_workflow_spec(workflows_dir: &Path, name: &str) -> Result<Value> {
    let path = workflows_dir.join(name);
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("failed to read workflow {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse workflow {}", path.display()))
}

pub fn krea2_workflow_sha256(workflows_dir: &Path) -> Result<String> {
    let path = workflows_dir.join("krea2.json");
    let raw = std::fs::read(&path)
        .with_context(|| format!("failed to read workflow {}", path.display()))?;
    Ok(sha256_bytes(&raw))
}

fn set_input(graph: &mut Map<String, Value>, node: &str, key: &str, value: Value) -> Result<()> {
    let node_obj = graph
        .get_mut(node)
        .and_then(Value::as_object_mut)
        .with_context(|| format!("missing workflow node '{node}'"))?;
    let inputs = node_obj
        .get_mut("inputs")
        .and_then(Value::as_object_mut)
        .with_context(|| format!("missing inputs on workflow node '{node}'"))?;
    inputs.insert(key.to_owned(), value);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn build_krea2_workflow(
    workflows_dir: &Path,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    lora_file: Option<&str>,
    lora_strength: f64,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "Krea 2 prompt must be a non-empty string"
    );
    ensure!(width > 0 && height > 0, "Width and height must be positive");
    let spec = load_workflow_spec(workflows_dir, "krea2.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("krea2.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "text", json!(prompt))?;
    set_input(&mut graph, "latent", "width", json!(width))?;
    set_input(&mut graph, "latent", "height", json!(height))?;
    set_input(&mut graph, "sampler", "seed", json!(seed))?;
    set_input(&mut graph, "sampler", "steps", json!(steps))?;
    set_input(&mut graph, "sampler", "cfg", json!(cfg))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;

    if let Some(lora) = lora_file {
        graph.insert(
            "lora".to_owned(),
            json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["unet", 0],
                    "lora_name": lora,
                    "strength_model": lora_strength,
                }
            }),
        );
        set_input(&mut graph, "sampler", "model", json!(["lora", 0]))?;
    }
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_minimax_h3_workflow(
    workflows_dir: &Path,
    prompt: &str,
    kind: &str,
    seed: u64,
    width: Option<u32>,
    height: Option<u32>,
    reference_image: Option<&str>,
    filename_prefix: Option<&str>,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "MiniMax H3 prompt must be a non-empty string"
    );
    let (template, default_w, default_h) = match kind {
        "cover" => {
            ensure!(
                reference_image.is_none(),
                "MiniMax H3 cover workflow does not accept a reference image"
            );
            ("minimax_h3_cover.json", 1536u32, 1152u32)
        }
        "portrait" => {
            ensure!(
                reference_image.is_some_and(|s| !s.is_empty()) && prompt.contains("<Picture 1>"),
                "MiniMax H3 portrait workflow requires a reference image and '<Picture 1>' in prompt"
            );
            ("minimax_h3_portrait.json", 1152u32, 1536u32)
        }
        other => bail!("Unsupported MiniMax H3 kind: {other:?}"),
    };

    let mut graph = load_workflow_spec(workflows_dir, template)?
        .as_object()
        .cloned()
        .with_context(|| format!("{template} must be a JSON object"))?;

    if let Some(ref_img) = reference_image.filter(|_| kind == "portrait") {
        set_input(&mut graph, "9", "image", json!(ref_img))?;
    }

    let w = width.unwrap_or(default_w);
    let h = height.unwrap_or(default_h);
    ensure!(w > 0 && h > 0, "Width and height must be positive");

    set_input(&mut graph, "4", "prompt", json!(prompt))?;
    set_input(&mut graph, "4", "width", json!(w))?;
    set_input(&mut graph, "4", "height", json!(h))?;
    set_input(&mut graph, "6", "seed", json!(seed))?;
    let prefix = filename_prefix
        .map(str::to_owned)
        .unwrap_or_else(|| format!("flowy/{kind}"));
    set_input(&mut graph, "8", "filename_prefix", json!(prefix))?;
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_wan22_ti2v_workflow(
    workflows_dir: &Path,
    prompt: &str,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
    steps: u32,
    cfg: f64,
    seed: u64,
    reference_image: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "Wan 2.2 prompt must be a non-empty string"
    );
    ensure!(
        matches!((width, height), (1280, 704) | (832, 480)),
        "Unsupported Wan 2.2 resolution: {width}x{height}"
    );
    ensure!(
        (1..=121).contains(&frames) && (frames - 1).is_multiple_of(4),
        "Wan 2.2 frames must be in 1..121 and satisfy (frames - 1) % 4 == 0"
    );
    ensure!(
        (1..=50).contains(&steps),
        "Wan 2.2 steps must be between 1 and 50"
    );
    ensure!(
        (1..=60).contains(&fps),
        "Wan 2.2 fps must be between 1 and 60"
    );

    let spec = load_workflow_spec(workflows_dir, "wan22_ti2v_5b.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("wan22_ti2v_5b.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "text", json!(prompt))?;
    set_input(&mut graph, "sampler", "seed", json!(seed))?;
    set_input(&mut graph, "sampler", "steps", json!(steps))?;
    set_input(&mut graph, "sampler", "cfg", json!(cfg))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;
    set_input(&mut graph, "save", "fps", json!(f64::from(fps)))?;

    if let Some(ref_img) = reference_image.filter(|s| !s.is_empty()) {
        graph.insert(
            "reference".to_owned(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": ref_img }
            }),
        );
        graph.insert(
            "latent".to_owned(),
            json!({
                "class_type": "Wan22ImageToVideoLatent",
                "inputs": {
                    "vae": ["vae", 0],
                    "start_image": ["reference", 0],
                    "width": width,
                    "height": height,
                    "length": frames,
                    "batch_size": 1,
                }
            }),
        );
    } else {
        set_input(&mut graph, "latent", "width", json!(width))?;
        set_input(&mut graph, "latent", "height", json!(height))?;
        set_input(&mut graph, "latent", "length", json!(frames))?;
    }

    Ok(Value::Object(graph))
}
