//! Compile checked-in inputs into a portable index and resolve exact installations.

use super::{
    HubConfig, build_http_client, download_single_artifact, load_catalog_entries,
    valid_relative_file, valid_repo_slug,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

type Map<T> = BTreeMap<String, T>;

#[derive(Default, Debug, Serialize, Deserialize)]
struct Model {
    pipelines: BTreeSet<String>,
    tasks: BTreeSet<String>,
    releases: BTreeSet<String>,
    build_recipes: BTreeSet<String>,
}

#[derive(Debug, Serialize, Deserialize, Default)]
pub struct Registry {
    schema: u32,
    artifacts: Map<u64>,
    models: Map<Model>,
    pipelines: Map<Pipeline>,
    tasks: Map<BTreeSet<String>>,
    recipes: Map<Value>,
    profiles: Map<Value>,
    workflows: Map<Value>,
    media_lock: Value,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct Component {
    role: String,
    repo: String,
    revision: String,
    path: String,
    target: String,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct Pipeline {
    model: String,
    runtime: String,
    settings: Value,
    slots: Map<Component>,
    adapters: Map<Component>,
    workflow: Option<String>,
}

fn field<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str()
        .filter(|s| !s.is_empty())
        .with_context(|| format!("missing {k}"))
}

fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| path.display().to_string())
}

fn documents(dir: &Path) -> Result<Map<Value>> {
    let mut docs = Map::new();
    for file in fs::read_dir(dir)? {
        let path = file?.path();
        if path.extension().is_some_and(|s| s == "json") {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .context("invalid document name")?;
            docs.insert(stem.into(), read(&path)?);
        }
    }
    ensure!(!docs.is_empty(), "empty {}", dir.display());
    Ok(docs)
}

fn validate(c: &Component) -> Result<()> {
    ensure!(
        valid_repo_slug(&c.repo)
            && c.revision.len() == 40
            && c.revision.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid pin for {}",
        c.repo
    );
    ensure!(
        valid_relative_file(&c.path) && valid_relative_file(&c.target),
        "invalid path {} -> {}",
        c.path,
        c.target
    );
    ensure!(
        c.sha256.len() == 64 && c.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid digest for {}",
        c.path
    );
    Ok(())
}

impl Registry {
    fn component(&mut self, f: &Value, role: &str) -> Result<Component> {
        let local = field(f, "path")?;
        let c = Component {
            role: role.into(),
            repo: field(f, "repo")?.into(),
            revision: field(f, "revision")?.into(),
            path: f["source_path"].as_str().unwrap_or(local).into(),
            target: f["target"].as_str().unwrap_or(local).into(),
            sha256: field(f, "sha256")?.into(),
        };
        validate(&c)?;
        let bytes = f["bytes"]
            .as_u64()
            .or_else(|| f["size"].as_u64())
            .filter(|n| *n > 0)
            .context("missing file size")?;
        ensure!(
            self.artifacts
                .insert(c.sha256.clone(), bytes)
                .is_none_or(|n| n == bytes),
            "conflicting artifact sizes"
        );
        Ok(c)
    }

    fn register(&mut self, id: String, p: Pipeline, tasks: &[String]) -> Result<()> {
        ensure!(
            !p.slots.is_empty() && !tasks.is_empty(),
            "empty pipeline {id}"
        );
        let model = self.models.entry(p.model.clone()).or_default();
        model.pipelines.insert(id.clone());
        model.tasks.extend(tasks.iter().cloned());
        for slot in p.slots.values() {
            model
                .releases
                .insert(format!("{}@{}", slot.repo, slot.revision));
        }
        for task in tasks {
            self.tasks
                .entry(task.clone())
                .or_default()
                .insert(id.clone());
        }
        ensure!(
            self.pipelines.insert(id.clone(), p).is_none(),
            "duplicate pipeline {id}"
        );
        Ok(())
    }

    fn native(&mut self, profile: &str, mut entry: Value) -> Result<()> {
        let model = field(&entry, "id")?.to_owned();
        let task = match field(&entry, "kind")? {
            "generation" => "text-generation",
            "embedding" => "embedding",
            other => other,
        };
        let tasks = [task.to_owned()];
        let files = entry
            .as_object_mut()
            .and_then(|e| e.remove("files"))
            .context("missing files")?;
        let mut slots = Map::new();
        for (i, f) in files
            .as_array()
            .context("missing files")?
            .iter()
            .enumerate()
        {
            let role = f["role"].as_str().unwrap_or("weights");
            let slot = f["slot"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{role}.{i:04}"));
            ensure!(
                slots.insert(slot, self.component(f, role)?).is_none(),
                "duplicate slot for {model}"
            );
        }
        self.register(
            format!("{model}/{profile}"),
            Pipeline {
                model,
                runtime: "native".into(),
                settings: entry,
                slots,
                adapters: Map::new(),
                workflow: None,
            },
            &tasks,
        )
    }

    fn media(&mut self, dir: &Path) -> Result<()> {
        let bindings: Map<Vec<String>> =
            serde_json::from_value(read(&dir.join("pipelines.json"))?)?;
        let graphs = documents(&dir.join("workflows"))?;
        ensure!(
            graphs.keys().eq(bindings.keys()),
            "workflow and pipeline names differ"
        );
        let lock = read(&dir.join("lock.json"))?;
        let models = lock["models"].as_object().context("missing media models")?;
        let mut covered = BTreeSet::new();
        for (name, graph) in graphs {
            let (model, tasks) = bindings[&name].split_first().context("missing model")?;
            let m = models
                .get(model)
                .with_context(|| format!("unknown model {model}"))?;
            ensure!(
                graph["model_id"].as_str().is_none_or(|id| id == model),
                "wrong model for {name}"
            );
            let prompt = graph.get("prompt").unwrap_or(&graph);
            ensure!(
                prompt.as_object().is_some_and(|nodes| !nodes.is_empty()
                    && nodes
                        .values()
                        .all(|n| n["class_type"].is_string() && n["inputs"].is_object())),
                "invalid graph {name}"
            );
            let mut slots = Map::new();
            for f in m["files"].as_array().context("missing media files")? {
                let role = field(f, "role")?;
                let key = f["slot"].as_str().unwrap_or(role);
                ensure!(
                    slots.insert(key.into(), self.component(f, role)?).is_none(),
                    "duplicate slot {key}"
                );
            }
            let mut adapters = Map::new();
            if let Some(styles) = m["loras"].as_object() {
                for (id, f) in styles {
                    adapters.insert(id.clone(), self.component(f, "lora")?);
                }
            }
            covered.insert(model);
            self.register(
                format!("{model}/{name}"),
                Pipeline {
                    model: model.clone(),
                    runtime: "comfyui".into(),
                    settings: json!({"license":m["license"],"modality":m["modality"]}),
                    slots,
                    adapters,
                    workflow: Some(name.clone()),
                },
                tasks,
            )?;
            self.workflows.insert(name, graph);
        }
        ensure!(covered.len() == models.len(), "unbound media model");
        self.media_lock = lock;
        Ok(())
    }

    pub fn compile(root: &Path) -> Result<Self> {
        let report = crate::verify_catalog(root)?;
        ensure!(report.ok, "{:?}", report.errors);
        let dir = root.join("catalog");
        let generation: BTreeSet<String> =
            serde_json::from_value(read(&dir.join("generation.json"))?)?;
        let mut reg = Self {
            schema: 2,
            recipes: documents(&dir.join("recipes"))?,
            ..Self::default()
        };
        reg.recipes.retain(|id, _| generation.contains(id));
        for (id, r) in &reg.recipes {
            ensure!(r["model"] == *id, "recipe ID mismatch {id}");
            let model = reg.models.entry(id.clone()).or_default();
            model.tasks.insert("text-generation".into());
            if let Some(recipes) = r["dubu_recipes"].as_object() {
                model.build_recipes.extend(recipes.keys().cloned());
            }
        }
        for (profile, mut doc) in documents(&dir.join("profiles"))? {
            ensure!(doc["profile"] == profile, "profile ID mismatch {profile}");
            for key in ["default_generation", "live_generation"] {
                if doc[key].as_str().is_some_and(|id| !generation.contains(id)) {
                    doc.as_object_mut().context("invalid profile")?.remove(key);
                }
            }
            if let Some(nodes) = doc.get_mut("minimum_nodes").and_then(Value::as_object_mut) {
                nodes.retain(|id, _| generation.contains(id));
            }
            let entries = doc["models"].take();
            let mut ids = Vec::new();
            for m in entries.as_array().context("missing profile entries")? {
                if m["kind"] == "generation" && !generation.contains(field(m, "id")?) {
                    continue;
                }
                ids.push(format!("{}/{}", field(m, "id")?, profile));
                reg.native(&profile, m.clone())?;
            }
            doc["models"] = json!(ids);
            reg.profiles.insert(profile, doc);
        }
        reg.media(&dir.join("media"))?;
        // Each optional file specifies one complete, independently tested combination.
        let configs = dir.join("configurations");
        if configs.is_dir() {
            for (name, entry) in documents(&configs)? {
                if entry["kind"] == "generation" && !generation.contains(field(&entry, "id")?) {
                    continue;
                }
                field(&entry, "release")?;
                field(&entry, "variant")?;
                field(&entry, "profile")?;
                reg.native(&name, entry)?;
            }
        }
        for id in generation {
            ensure!(
                reg.models
                    .get(&id)
                    .is_some_and(|model| model.tasks.contains("text-generation")),
                "unknown generation selection {id}"
            );
        }
        for (id, pipeline) in &reg.pipelines {
            for style in pipeline.adapters.keys() {
                reg.resolve(id, std::slice::from_ref(style))?;
            }
            reg.resolve(id, &[])?;
        }
        Ok(reg)
    }
}

#[derive(Debug, Serialize)]
pub struct Installation {
    schema: u32,
    id: String,
    pipeline: Pipeline,
    artifacts: Map<u64>,
    workflow: Option<Value>,
    styles: Vec<Value>,
}

impl Registry {
    pub fn open(path: &Path) -> Result<Self> {
        let raw = fs::read(path)?;
        let index = read(&path.with_file_name("catalog.json"))?;
        Self::decode(index, &raw)
    }

    pub fn fetch(hub: &HubConfig) -> Result<Self> {
        use std::io::Read;
        let client = build_http_client()?;
        let fetch = |name: &str, limit: u64| -> Result<Vec<u8>> {
            let mut buf = Vec::new();
            super::fetch_hub_response(&client, hub, &hub.repo, &hub.revision, name, 0)?
                .take(limit + 1)
                .read_to_end(&mut buf)?;
            ensure!(buf.len() as u64 <= limit, "{name} exceeds size limit");
            Ok(buf)
        };
        let index =
            serde_json::from_slice(&fetch("catalog.json", super::MAX_REMOTE_CATALOG_BYTES)?)?;
        Self::decode(index, &fetch("registry.json", 64 * 1024 * 1024)?)
    }

    fn decode(index: Value, raw: &[u8]) -> Result<Self> {
        ensure!(index["registry"]["schema"] == 2, "unsupported registry");
        ensure!(
            index["registry"]["sha256"] == digest(raw),
            "registry checksum mismatch"
        );
        Ok(serde_json::from_slice(raw)?)
    }
    pub fn resolve(&self, id: &str, styles: &[String]) -> Result<Installation> {
        ensure!(self.schema == 2, "unsupported catalog version");
        let mut p = self.pipelines.get(id).context("unknown pipeline")?.clone();
        let mut selected = Vec::new();
        ensure!(styles.len() <= 1, "only single adapters are validated");
        for style in styles {
            let component = p
                .adapters
                .remove(style)
                .context("unknown or repeated adapter")?;
            let spec = &self.media_lock["models"][&p.model]["loras"][style];
            ensure!(
                spec["sha256"] == component.sha256,
                "adapter metadata mismatch"
            );
            selected.push(spec.clone());
            ensure!(
                p.slots
                    .insert(format!("adapter.{style}"), component)
                    .is_none(),
                "slot collision"
            );
        }
        p.adapters.clear();
        let mut artifacts = Map::new();
        let mut targets = BTreeSet::new();
        ensure!(!p.slots.is_empty(), "empty installation");
        for c in p.slots.values() {
            validate(c)?;
            ensure!(
                targets.insert(c.target.to_ascii_lowercase()),
                "duplicate target {}",
                c.target
            );
            let size = *self
                .artifacts
                .get(&c.sha256)
                .context("unregistered artifact")?;
            ensure!(size > 0, "empty artifact");
            artifacts.insert(c.sha256.clone(), size);
        }
        let workflow = p
            .workflow
            .as_ref()
            .map(|name| {
                self.workflows
                    .get(name)
                    .cloned()
                    .context("missing workflow")
            })
            .transpose()?;
        Ok(Installation {
            schema: 2,
            id: id.into(),
            pipeline: p,
            artifacts,
            workflow,
            styles: selected,
        })
    }
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

impl Installation {
    /// Use a private per-account cache. Only complete installations become visible.
    pub fn install(&self, home: &Path) -> Result<std::path::PathBuf> {
        let lock = serde_json::to_vec_pretty(self)?;
        let installs = home.join("installations");
        let cache = home.join("blobs/sha256");
        fs::create_dir_all(&installs)?;
        fs::create_dir_all(&cache)?;
        let dest = installs.join(digest(&lock));
        let tmp = tempfile::tempdir_in(&installs)?;
        let client = build_http_client()?;
        let hub = HubConfig::from_env(None, None, None, None)?;
        let guard = fs::File::create(home.join("catalog.lock"))?;
        guard.try_lock().context("catalog cache in use")?;
        for c in self.pipeline.slots.values() {
            let blob = cache.join(&c.sha256);
            download_single_artifact(
                &client,
                &hub,
                &c.repo,
                &c.revision,
                &c.path,
                &blob,
                Some(self.artifacts[&c.sha256]),
                Some(&c.sha256),
                false,
            )?;
            let path = tmp.path().join("models").join(&c.target);
            fs::create_dir_all(path.parent().context("missing parent")?)?;
            fs::hard_link(blob, path)?;
        }
        fs::write(tmp.path().join("lock.json"), &lock)?;
        if dest.exists() {
            ensure!(
                fs::read(dest.join("lock.json"))? == lock,
                "installation lock mismatch"
            );
            for c in self.pipeline.slots.values() {
                ensure!(
                    super::hash_file(&dest.join("models").join(&c.target))?.1 == c.sha256,
                    "modified installation"
                );
            }
        } else {
            fs::rename(tmp.path(), &dest)?;
        }
        Ok(dest)
    }
}

/// Keep the legacy entry point small. The registry contains all profile alternatives.
pub fn publish_files(root: &Path, out: &Path) -> Result<()> {
    let registry = Registry::compile(root)?;
    let bundle = serde_json::to_vec_pretty(&registry)?;
    let entries = load_catalog_entries(Some(&root.join("catalog")));
    let legacy = serde_json::to_vec_pretty(
        &json!({"schema":1,"models":entries,"registry":{"path":"registry.json","schema":2,"sha256":digest(&bundle)}}),
    )?;
    ensure!(
        super::parse_catalog_manifest_bytes(&legacy, "generated").len() == entries.len(),
        "legacy parser mismatch"
    );
    fs::create_dir(out)?;
    fs::write(out.join("registry.json"), bundle)?;
    fs::write(out.join("catalog.json"), legacy)?;
    fs::write(
        out.join("media-lock.json"),
        serde_json::to_vec_pretty(&registry.media_lock)?,
    )?;
    fs::write(
        out.join("workflows.json"),
        serde_json::to_vec_pretty(&registry.workflows)?,
    )?;
    fs::write(
        out.join("README.md"),
        include_str!("../../assets/catalog-card.md"),
    )?;
    println!(
        "{} pipelines, {} artifacts, {} workflows",
        registry.pipelines.len(),
        registry.artifacts.len(),
        registry.workflows.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
    }

    #[test]
    fn reproducible_and_legacy_compatible() -> Result<()> {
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
        let path = first.join("registry.json");
        let reg = Registry::open(&path)?;
        let expected: BTreeSet<_> = [
            "deepseek-4-1-flash",
            "gemma-4-31b",
            "mistral-5-nano",
            "qwen4-35b-a3b",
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
        let legacy = read(&first.join("catalog.json"))?;
        let aliases: BTreeSet<_> = legacy["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["kind"] == "generation")
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(aliases, expected);
        assert!(reg.profiles["20gb"].get("default_generation").is_none());
        assert!(reg.resolve("qwen3-embedding-0.6b/20gb", &[]).is_ok());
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
        fs::write(&path, b"{}")?;
        assert!(Registry::open(&path).is_err());
        Ok(())
    }

    #[test]
    fn scoped_adapters_and_shared_encoders() -> Result<()> {
        let mut reg = Registry::compile(root())?;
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
}
