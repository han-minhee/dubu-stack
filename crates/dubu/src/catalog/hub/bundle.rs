//! Compile checked-in inputs into a portable index and resolve exact installations.

use super::{
    CatalogFileSpec, CatalogModelEntry, GIB_F, HubConfig, build_http_client,
    download_single_artifact, merge_catalog_entry, valid_relative_file, valid_repo_slug,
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
        let lock = read(&dir.join("models.json"))?;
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
        let report = crate::catalog::verify_catalog(root)?;
        ensure!(report.ok, "{:?}", report.errors);
        let dir = root.join("catalog");
        let model_docs = crate::catalog::profile::load_model_docs(&dir.join("models"))?;
        let mut reg = Self {
            schema: 2,
            ..Self::default()
        };
        let mut generation = BTreeSet::new();
        for (id, doc) in &model_docs {
            if doc.kind == crate::catalog::profile::Kind::Generation && !doc.starter {
                generation.insert(id.clone());
                let raw_val = serde_json::to_value(doc)?;
                let model = reg.models.entry(id.clone()).or_default();
                model.tasks.insert("text-generation".into());
                if let Some(recipes) = raw_val.get("dubu_recipes").and_then(Value::as_object) {
                    model.build_recipes.extend(recipes.keys().cloned());
                }
                reg.recipes.insert(id.clone(), raw_val);
            }
        }
        for (profile, raw_doc) in documents(&dir.join("profiles"))? {
            let raw_bytes = serde_json::to_vec(&raw_doc)?;
            let nodes = raw_doc.get("nodes").and_then(Value::as_u64).unwrap_or(1) as usize;
            let manifest = crate::catalog::profile::Manifest::parse_with_models(
                &raw_bytes,
                &model_docs,
                nodes,
                true,
            )?;
            ensure!(
                manifest.profile.as_deref() == Some(profile.as_str()),
                "profile ID mismatch {profile}"
            );
            let mut ids = Vec::new();
            for m in &manifest.models {
                ids.push(format!("{}/{}", m.id, profile));
                reg.native(&profile, serde_json::to_value(m)?)?;
            }
            let mut doc = raw_doc;
            doc["models"] = json!(ids);
            reg.profiles.insert(profile, doc);
        }
        reg.media(&dir.join("media"))?;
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
        let expected_sha = fs::read_to_string(path.with_file_name("registry.json.sha256"))
            .context("missing registry.json.sha256")?;
        Self::decode(expected_sha.trim(), &raw)
    }

    pub fn fetch(hub: &HubConfig) -> Result<Self> {
        use std::io::Read;
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(20))
            .build()?;
        let fetch = |name: &str, limit: u64| -> Result<Vec<u8>> {
            let mut buf = Vec::new();
            super::fetch_hub_response(&client, hub, &hub.repo, &hub.revision, name, 0)?
                .take(limit + 1)
                .read_to_end(&mut buf)?;
            ensure!(buf.len() as u64 <= limit, "{name} exceeds size limit");
            Ok(buf)
        };
        // Fetch both small files together. A racing catalog update fails checksum
        // verification and leaves the last successful snapshot intact.
        std::thread::scope(|scope| {
            let registry = scope.spawn(|| fetch("registry.json", 64 * 1024 * 1024));
            let expected_sha = String::from_utf8(fetch("registry.json.sha256", 256)?)
                .context("invalid UTF-8 in registry.json.sha256")?;
            let raw = registry
                .join()
                .map_err(|_| anyhow::anyhow!("registry fetch failed"))??;
            Self::decode(expected_sha.trim(), &raw)
        })
    }

    fn decode(expected_sha: &str, raw: &[u8]) -> Result<Self> {
        let expected_hex = expected_sha.split_whitespace().next().unwrap_or_default();
        ensure!(
            expected_hex.len() == 64 && expected_hex == digest(raw),
            "registry checksum mismatch"
        );
        let reg: Self = serde_json::from_slice(raw)?;
        ensure!(
            reg.schema == 2,
            "unsupported registry schema {}",
            reg.schema
        );
        Ok(reg)
    }

    /// Project native generation/embedding pipelines in this v2 registry into catalog entries.
    pub fn catalog_entries(&self, source_label: &str) -> Vec<CatalogModelEntry> {
        let mut by_id = BTreeMap::new();
        for pipeline in self.pipelines.values() {
            if pipeline.runtime != "native" {
                continue;
            }
            let kind = if self
                .models
                .get(&pipeline.model)
                .is_some_and(|m| m.tasks.contains("embedding"))
            {
                "embedding"
            } else {
                "generation"
            };
            let context = pipeline
                .settings
                .get("context")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok());
            let files: Vec<CatalogFileSpec> = pipeline
                .slots
                .values()
                .map(|c| CatalogFileSpec {
                    path: c.target.clone(),
                    bytes: self.artifacts.get(&c.sha256).copied(),
                    sha256: Some(c.sha256.clone()),
                    repo: Some(c.repo.clone()),
                    revision: Some(c.revision.clone()),
                    source_path: Some(c.path.clone()),
                })
                .collect();
            if files.is_empty()
                || !super::valid_alias(&pipeline.model)
                || pipeline.slots.values().any(|c| {
                    !valid_repo_slug(&c.repo)
                        || !super::valid_revision(&c.revision)
                        || !valid_relative_file(&c.target)
                        || !valid_relative_file(&c.path)
                        || c.sha256.len() != 64
                        || !c.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                })
            {
                continue;
            }
            let Some(total_bytes) = files
                .iter()
                .try_fold(0u64, |n, f| n.checked_add(f.bytes.filter(|b| *b > 0)?))
            else {
                continue;
            };
            let lazy_bytes = pipeline
                .settings
                .get("lazy_table_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let resident_bytes = total_bytes.saturating_sub(lazy_bytes);
            merge_catalog_entry(
                &mut by_id,
                CatalogModelEntry {
                    id: pipeline.model.clone(),
                    kind: kind.to_owned(),
                    context,
                    approx_gib: (resident_bytes > 0).then_some((resident_bytes as f64) / GIB_F),
                    source: source_label.to_owned(),
                    files,
                },
            );
        }
        by_id.into_values().collect()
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

/// Publish the schema-2 registry and companion metadata files.
pub fn publish_files(root: &Path, out: &Path) -> Result<()> {
    let registry = Registry::compile(root)?;
    let bundle = serde_json::to_vec_pretty(&registry)?;
    let sha = digest(&bundle);
    fs::create_dir(out)?;
    fs::write(out.join("registry.json"), &bundle)?;
    fs::write(
        out.join("native-weights.json"),
        include_bytes!("../../../catalog/native-weights.json"),
    )?;
    fs::write(out.join("registry.json.sha256"), format!("{sha}\n"))?;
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
        include_str!("../../../assets/catalog-card.md"),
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
            "hy4-1-flash",
            "ling-3-3-flash",
            "muse-glimmer-1-5",
            "muse-glimmer-1-5-uncensored",
            "nemochonk-flash-422b-a24b-preview",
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
