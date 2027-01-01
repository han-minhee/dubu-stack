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
        ("edit" | "reference" | "multiview", s) => {
            let (w, h) = parse_wx_h(s)?;
            ((512..=2048).contains(&w)
                && (512..=2048).contains(&h)
                && w.is_multiple_of(32)
                && h.is_multiple_of(32))
            .then_some((w, h))
        }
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

fn parse_wx_h(size: &str) -> Option<(u32, u32)> {
    let (w, h) = size.split_once('x')?;
    let w = w.parse::<u32>().ok()?;
    let h = h.parse::<u32>().ok()?;
    Some((w, h))
}

/// Resolution validator for DiT image models (`flux-3-image-klein`, `qwen-image-2.1-turbo`, `moss-image-sft`).
pub fn allowed_dit_image_size(size: &str) -> Option<(u32, u32)> {
    let (w, h) = parse_wx_h(size)?;
    ((512..=2048).contains(&w)
        && (512..=2048).contains(&h)
        && w.is_multiple_of(64)
        && h.is_multiple_of(64))
    .then_some((w, h))
}

/// Resolution validator for `ltx-2.5-distilled` (multiples of 32 up to 1920).
pub fn allowed_ltx25_size(size: &str) -> Option<(u32, u32)> {
    let (w, h) = parse_wx_h(size)?;
    ((320..=1920).contains(&w)
        && (320..=1920).contains(&h)
        && w.is_multiple_of(32)
        && h.is_multiple_of(32))
    .then_some((w, h))
}

/// Resolution validator for `minimax-h3-video` FL2VA.
pub fn allowed_minimax_h3_video_size(size: &str) -> Option<(u32, u32)> {
    match size {
        "1280x720" => Some((1280, 720)),
        "720x1280" => Some((720, 1280)),
        "960x544" => Some((960, 544)),
        "544x960" => Some((544, 960)),
        "1024x576" => Some((1024, 576)),
        "768x768" => Some((768, 768)),
        "1024x1024" => Some((1024, 1024)),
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
    use std::collections::HashMap;
    use std::sync::{OnceLock, RwLock};
    static CACHE: OnceLock<RwLock<HashMap<std::path::PathBuf, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let path = workflows_dir.join(name);
    if let Ok(guard) = cache.read()
        && let Some(cached) = guard.get(&path)
    {
        return Ok(cached.clone());
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("failed to read workflow {}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse workflow {}", path.display()))?;
    if let Ok(mut guard) = cache.write() {
        guard.insert(path, val.clone());
    }
    Ok(val)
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

/// Build a multi-reference MiniMax H3 Image workflow (`edit` / `reference` / `multiview`).
/// Supports 0..=16 reference images wired to `images.image_1`..`images.image_16`.
#[allow(clippy::too_many_arguments)]
pub fn build_minimax_h3_multi_ref_workflow(
    workflows_dir: &Path,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    reference_images: &[String],
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "MiniMax H3 multi-ref prompt must be a non-empty string"
    );
    ensure!(
        allowed_h3_size("edit", &format!("{width}x{height}")).is_some(),
        "Unsupported MiniMax H3 multi-ref resolution: {width}x{height}"
    );
    ensure!(
        (1..=30).contains(&steps),
        "MiniMax H3 multi-ref steps must be between 1 and 30"
    );
    ensure!(
        reference_images.len() <= 16,
        "MiniMax H3 multi-ref supports at most 16 reference images"
    );

    let spec = load_workflow_spec(workflows_dir, "minimax_h3_edit.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("minimax_h3_edit.json missing 'prompt' object")?;

    set_input(&mut graph, "conditioning", "prompt", json!(prompt))?;
    set_input(&mut graph, "conditioning", "width", json!(width))?;
    set_input(&mut graph, "conditioning", "height", json!(height))?;
    set_input(&mut graph, "sampler", "seed", json!(seed))?;
    set_input(&mut graph, "sampler", "steps", json!(steps))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;

    for (idx, img) in reference_images.iter().enumerate() {
        ensure!(
            !img.trim().is_empty(),
            "MiniMax H3 reference image filename at slot {} must be non-empty",
            idx + 1
        );
        let slot = idx + 1;
        let node_id = format!("ref_{slot}");
        graph.insert(
            node_id.clone(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": img }
            }),
        );
        set_input(
            &mut graph,
            "conditioning",
            &format!("images.image_{slot}"),
            json!([node_id, 0]),
        )?;
    }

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

fn wire_image_edit_reference(
    graph: &mut Map<String, Value>,
    ref_img: Option<&str>,
    denoise: f64,
) -> Result<()> {
    if let Some(img) = ref_img.filter(|s| !s.is_empty()) {
        graph.insert(
            "reference".to_owned(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": img }
            }),
        );
        graph.insert(
            "encode_ref".to_owned(),
            json!({
                "class_type": "VAEEncode",
                "inputs": {
                    "pixels": ["reference", 0],
                    "vae": ["vae", 0],
                }
            }),
        );
        set_input(graph, "sampler", "latent_image", json!(["encode_ref", 0]))?;
        set_input(graph, "sampler", "denoise", json!(denoise))?;
    }
    Ok(())
}

fn attach_optional_lora(
    graph: &mut Map<String, Value>,
    lora_file: Option<&str>,
    lora_strength: f64,
) -> Result<()> {
    if let Some(lora) = lora_file.filter(|s| !s.is_empty()) {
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
        set_input(graph, "sampler", "model", json!(["lora", 0]))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn build_flux3_klein_workflow(
    workflows_dir: &Path,
    prompt: &str,
    negative_prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    denoise: f64,
    reference_image: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "FLUX.3 Klein prompt must be non-empty"
    );
    ensure!(
        allowed_dit_image_size(&format!("{width}x{height}")).is_some(),
        "Unsupported FLUX.3 Klein resolution: {width}x{height}"
    );
    ensure!(
        (1..=50).contains(&steps),
        "FLUX.3 Klein steps must be in 1..=50"
    );
    let spec = load_workflow_spec(workflows_dir, "flux3_klein.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("flux3_klein.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "text", json!(prompt))?;
    set_input(&mut graph, "negative", "text", json!(negative_prompt))?;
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
    wire_image_edit_reference(&mut graph, reference_image, denoise)?;
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_qwen_image_2_1_workflow(
    workflows_dir: &Path,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    denoise: f64,
    lora_file: Option<&str>,
    lora_strength: f64,
    reference_image: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "Qwen-Image 2.1 prompt must be non-empty"
    );
    ensure!(
        allowed_dit_image_size(&format!("{width}x{height}")).is_some(),
        "Unsupported Qwen-Image 2.1 resolution: {width}x{height}"
    );
    ensure!(
        (1..=50).contains(&steps),
        "Qwen-Image 2.1 steps must be in 1..=50"
    );
    let spec = load_workflow_spec(workflows_dir, "qwen_image_2_1_turbo.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("qwen_image_2_1_turbo.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "prompt", json!(prompt))?;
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
    attach_optional_lora(&mut graph, lora_file, lora_strength)?;
    if let Some(img) = reference_image.filter(|s| !s.is_empty()) {
        graph.insert(
            "reference".to_owned(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": img }
            }),
        );
        set_input(&mut graph, "positive", "image1", json!(["reference", 0]))?;
        wire_image_edit_reference(&mut graph, Some(img), denoise)?;
    }
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_moss_image_workflow(
    workflows_dir: &Path,
    prompt: &str,
    negative_prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    denoise: f64,
    lora_file: Option<&str>,
    lora_strength: f64,
    reference_image: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "MOSS-Image prompt must be non-empty"
    );
    ensure!(
        allowed_dit_image_size(&format!("{width}x{height}")).is_some(),
        "Unsupported MOSS-Image resolution: {width}x{height}"
    );
    ensure!(
        (1..=60).contains(&steps),
        "MOSS-Image steps must be in 1..=60"
    );
    let spec = load_workflow_spec(workflows_dir, "moss_image_sft.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("moss_image_sft.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "text", json!(prompt))?;
    set_input(&mut graph, "negative", "text", json!(negative_prompt))?;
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
    attach_optional_lora(&mut graph, lora_file, lora_strength)?;
    wire_image_edit_reference(&mut graph, reference_image, denoise)?;
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_ltx25_workflow(
    workflows_dir: &Path,
    prompt: &str,
    negative_prompt: &str,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
    seed: u64,
    video_cfg: f64,
    audio_cfg: f64,
    generate_audio: bool,
    reference_image: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "LTX-2.5 prompt must be non-empty"
    );
    ensure!(
        allowed_ltx25_size(&format!("{width}x{height}")).is_some(),
        "Unsupported LTX-2.5 resolution: {width}x{height}"
    );
    ensure!(
        (9..=241).contains(&frames) && (frames - 1).is_multiple_of(8),
        "LTX-2.5 frames must be in 9..=241 and satisfy (frames - 1) % 8 == 0"
    );
    ensure!(
        (1..=60).contains(&fps),
        "LTX-2.5 fps must be between 1 and 60"
    );

    let spec = load_workflow_spec(workflows_dir, "ltx25_distilled.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("ltx25_distilled.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "text", json!(prompt))?;
    if !negative_prompt.trim().is_empty() {
        set_input(&mut graph, "negative", "text", json!(negative_prompt))?;
    }
    set_input(
        &mut graph,
        "conditioning",
        "frame_rate",
        json!(f64::from(fps)),
    )?;
    set_input(&mut graph, "video_latent", "width", json!(width))?;
    set_input(&mut graph, "video_latent", "height", json!(height))?;
    set_input(&mut graph, "video_latent", "length", json!(frames))?;
    set_input(&mut graph, "audio_latent", "frames_number", json!(frames))?;
    set_input(&mut graph, "audio_latent", "frame_rate", json!(fps))?;
    set_input(&mut graph, "guider", "video_cfg", json!(video_cfg))?;
    set_input(&mut graph, "guider", "audio_cfg", json!(audio_cfg))?;
    set_input(&mut graph, "noise", "noise_seed", json!(seed))?;
    set_input(&mut graph, "create_video", "fps", json!(f64::from(fps)))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;

    if !generate_audio {
        if let Some(cv) = graph.get_mut("create_video").and_then(Value::as_object_mut)
            && let Some(inputs) = cv.get_mut("inputs").and_then(Value::as_object_mut)
        {
            inputs.remove("audio");
        }
        graph.remove("decode_audio");
    }

    if let Some(ref_img) = reference_image.filter(|s| !s.is_empty()) {
        graph.insert(
            "reference".to_owned(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": ref_img }
            }),
        );
        graph.insert(
            "img2vid".to_owned(),
            json!({
                "class_type": "LTXVImgToVideo",
                "inputs": {
                    "positive": ["conditioning", 0],
                    "negative": ["conditioning", 1],
                    "vae": ["video_vae", 0],
                    "image": ["reference", 0],
                    "width": width,
                    "height": height,
                    "length": frames,
                    "batch_size": 1,
                    "strength": 1.0,
                }
            }),
        );
        set_input(&mut graph, "guider", "positive", json!(["img2vid", 0]))?;
        set_input(&mut graph, "guider", "negative", json!(["img2vid", 1]))?;
        set_input(
            &mut graph,
            "av_latent",
            "video_latent",
            json!(["img2vid", 2]),
        )?;
    }

    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_minimax_h3_video_workflow(
    workflows_dir: &Path,
    prompt: &str,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
    steps: u32,
    cfg: f64,
    seed: u64,
    generate_audio: bool,
    lora_file: Option<&str>,
    lora_strength: f64,
    first_frame: Option<&str>,
    last_frame: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "MiniMax H3 video prompt must be non-empty"
    );
    ensure!(
        allowed_minimax_h3_video_size(&format!("{width}x{height}")).is_some(),
        "Unsupported MiniMax H3 video resolution: {width}x{height}"
    );
    ensure!(
        (17..=145).contains(&frames) && (frames - 1).is_multiple_of(4),
        "MiniMax H3 video frames must be in 17..=145 and satisfy (frames - 1) % 4 == 0"
    );
    ensure!(
        (1..=50).contains(&steps),
        "MiniMax H3 video steps must be in 1..=50"
    );
    ensure!(
        (1..=60).contains(&fps),
        "MiniMax H3 video fps must be in 1..=60"
    );

    let spec = load_workflow_spec(workflows_dir, "minimax_h3_video.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("minimax_h3_video.json missing 'prompt' object")?;

    set_input(&mut graph, "positive", "text", json!(prompt))?;
    set_input(&mut graph, "latent", "width", json!(width))?;
    set_input(&mut graph, "latent", "height", json!(height))?;
    set_input(&mut graph, "latent", "length", json!(frames))?;
    set_input(&mut graph, "sampler", "seed", json!(seed))?;
    set_input(&mut graph, "sampler", "steps", json!(steps))?;
    set_input(&mut graph, "sampler", "cfg", json!(cfg))?;
    set_input(&mut graph, "create_video", "fps", json!(f64::from(fps)))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;
    attach_optional_lora(&mut graph, lora_file, lora_strength)?;

    if !generate_audio {
        if let Some(cv) = graph.get_mut("create_video").and_then(Value::as_object_mut)
            && let Some(inputs) = cv.get_mut("inputs").and_then(Value::as_object_mut)
        {
            inputs.remove("audio");
        }
        graph.remove("decode_audio");
    }

    if let Some(first) = first_frame.filter(|s| !s.is_empty()) {
        graph.insert(
            "first_frame".to_owned(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": first }
            }),
        );
        let mut fl2va_inputs = json!({
            "positive": ["positive", 0],
            "negative": ["negative", 0],
            "vae": ["video_vae", 0],
            "first_image": ["first_frame", 0],
            "width": width,
            "height": height,
            "length": frames,
            "batch_size": 1,
        });
        if let Some(last) = last_frame.filter(|s| !s.is_empty()) {
            graph.insert(
                "last_frame".to_owned(),
                json!({
                    "class_type": "LoadImage",
                    "inputs": { "image": last }
                }),
            );
            fl2va_inputs["last_image"] = json!(["last_frame", 0]);
        }
        graph.insert(
            "fl2va".to_owned(),
            json!({
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": fl2va_inputs,
            }),
        );
        set_input(&mut graph, "sampler", "positive", json!(["fl2va", 0]))?;
        set_input(&mut graph, "sampler", "negative", json!(["fl2va", 1]))?;
        set_input(&mut graph, "sampler", "latent_image", json!(["fl2va", 2]))?;
    }

    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_tts_workflow(
    workflows_dir: &Path,
    model: &str,
    text: &str,
    voice: &str,
    language: &str,
    speed: f64,
    emotion: Option<&str>,
    seed: u64,
    reference_audio: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(!text.trim().is_empty(), "TTS input text must be non-empty");
    let template = match model {
        "zonos3-mini" => "zonos3_mini_tts.json",
        "libra-tts" => "libra_tts.json",
        "drama-3" => "drama_3_tts.json",
        "llada3-live" => "llada3_live.json",
        other => bail!("Unsupported TTS model: {other:?}"),
    };
    let spec = load_workflow_spec(workflows_dir, template)?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .with_context(|| format!("{template} missing 'prompt' object"))?;

    set_input(&mut graph, "synth", "text", json!(text))?;
    set_input(&mut graph, "synth", "voice", json!(voice))?;
    set_input(&mut graph, "synth", "speed", json!(speed))?;
    set_input(&mut graph, "synth", "seed", json!(seed))?;
    if matches!(model, "zonos3-mini" | "drama-3" | "llada3-live") {
        set_input(&mut graph, "synth", "language", json!(language))?;
        if model == "zonos3-mini"
            && let Some(emo) = emotion.filter(|s| !s.is_empty())
        {
            set_input(&mut graph, "synth", "emotion", json!(emo))?;
        }
    }
    if let Some(ref_audio) = reference_audio.filter(|s| !s.is_empty()) {
        graph.insert(
            "ref_audio".to_owned(),
            json!({
                "class_type": "LoadAudio",
                "inputs": { "audio": ref_audio }
            }),
        );
        set_input(
            &mut graph,
            "synth",
            "reference_audio",
            json!(["ref_audio", 0]),
        )?;
    }
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_stt_workflow(
    workflows_dir: &Path,
    model: &str,
    audio_filename: &str,
    language: &str,
    task: &str,
    transcript_mode: &str,
    word_timestamps: bool,
    prompt: &str,
) -> Result<Value> {
    ensure!(
        !audio_filename.trim().is_empty(),
        "STT audio filename must be non-empty"
    );
    let template = match model {
        "cohere-transcribe-2.0" => "cohere_transcribe_2.json",
        "cohere-transcribe-2.0-nano" => "cohere_transcribe_2_nano.json",
        "tinyasr" | "tinyasr-en-ru-uk" => "tinyasr.json",
        other => bail!("Unsupported STT model: {other:?}"),
    };
    let spec = load_workflow_spec(workflows_dir, template)?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .with_context(|| format!("{template} missing 'prompt' object"))?;

    set_input(&mut graph, "audio_in", "audio", json!(audio_filename))?;
    set_input(&mut graph, "asr", "language", json!(language))?;
    set_input(&mut graph, "asr", "task", json!(task))?;
    set_input(&mut graph, "asr", "transcript_mode", json!(transcript_mode))?;
    set_input(&mut graph, "asr", "word_timestamps", json!(word_timestamps))?;
    set_input(&mut graph, "asr", "prompt", json!(prompt))?;
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_groova_music_workflow(
    workflows_dir: &Path,
    style_prompt: &str,
    lyrics: &str,
    cot: bool,
    seed: u64,
    steps: u32,
    cfg: f64,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !style_prompt.trim().is_empty(),
        "GroovaMusic style_prompt must be non-empty"
    );
    let spec = load_workflow_spec(workflows_dir, "groova_music.json")?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .context("groova_music.json missing 'prompt' object")?;
    set_input(&mut graph, "synth", "style_prompt", json!(style_prompt))?;
    set_input(&mut graph, "synth", "lyrics", json!(lyrics))?;
    set_input(&mut graph, "synth", "cot", json!(cot))?;
    set_input(&mut graph, "synth", "seed", json!(seed))?;
    set_input(&mut graph, "synth", "steps", json!(steps))?;
    set_input(&mut graph, "synth", "cfg", json!(cfg))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;
    Ok(Value::Object(graph))
}

#[allow(clippy::too_many_arguments)]
pub fn build_dreamlite2_workflow(
    workflows_dir: &Path,
    model: &str,
    prompt: &str,
    negative_prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    denoise: f64,
    reference_image: Option<&str>,
    filename_prefix: &str,
) -> Result<Value> {
    ensure!(
        !prompt.trim().is_empty(),
        "DreamLite2 prompt must be a non-empty string"
    );
    let template = match model {
        "dreamlite2-base" => "dreamlite2_base.json",
        "dreamlite2-mobile" => "dreamlite2_mobile.json",
        other => bail!("Unsupported DreamLite2 model: {other:?}"),
    };
    let spec = load_workflow_spec(workflows_dir, template)?;
    let mut graph = spec
        .get("prompt")
        .and_then(Value::as_object)
        .cloned()
        .with_context(|| format!("{template} missing 'prompt' object"))?;
    set_input(&mut graph, "positive", "text", json!(prompt))?;
    set_input(&mut graph, "negative", "text", json!(negative_prompt))?;
    set_input(&mut graph, "latent", "width", json!(width))?;
    set_input(&mut graph, "latent", "height", json!(height))?;
    set_input(&mut graph, "sampler", "seed", json!(seed))?;
    set_input(&mut graph, "sampler", "steps", json!(steps))?;
    set_input(&mut graph, "sampler", "cfg", json!(cfg))?;
    set_input(&mut graph, "sampler", "denoise", json!(denoise))?;
    set_input(
        &mut graph,
        "save",
        "filename_prefix",
        json!(filename_prefix),
    )?;
    if let Some(ref_img) = reference_image.filter(|s| !s.is_empty()) {
        graph.insert(
            "ref_image".to_owned(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": ref_img }
            }),
        );
        graph.insert(
            "ref_encode".to_owned(),
            json!({
                "class_type": "VAEEncode",
                "inputs": {
                    "pixels": ["ref_image", 0],
                    "vae": ["vae", 0]
                }
            }),
        );
        set_input(
            &mut graph,
            "sampler",
            "latent_image",
            json!(["ref_encode", 0]),
        )?;
    }
    Ok(Value::Object(graph))
}
