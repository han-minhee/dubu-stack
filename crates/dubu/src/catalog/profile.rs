use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MAX_MANIFEST: usize = 1024 * 1024;
pub const DEFAULT_EMBEDDING: &str = "qwen3-embedding-0.6b";
pub(crate) static SHARD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$").expect("valid shard regex")
});

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Generation,
    Embedding,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Cache {
    F16,
    Q4,
    Q8,
    K4V3,
    K4V2,
}

impl Cache {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q4 => "q4",
            Self::Q8 => "q8",
            Self::K4V3 => "k4v3",
            Self::K4V2 => "k4v2",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Placement {
    #[default]
    Pooled,
    Head,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Artifact {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
}

impl Artifact {
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or_default()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct KvLayer {
    pub layer: u64,
    pub cells: u64,
    pub k: u64,
    pub v: u64,
}

/// Canonical model entry loaded from `catalog/models/<id>.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelDoc {
    pub schema: u64,
    pub id: String,
    pub kind: Kind,
    #[serde(default)]
    pub starter: bool,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub dimensions: Option<u64>,
    #[serde(default)]
    pub context: Option<u64>,
    #[serde(default)]
    pub slots: Option<u64>,
    #[serde(default)]
    pub cache: Option<Cache>,
    #[serde(default)]
    pub default_variant: Option<String>,
    pub variants: BTreeMap<String, ModelVariant>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelVariant {
    #[serde(default)]
    pub quant: Option<String>,
    pub files: Vec<Artifact>,
    #[serde(default)]
    pub kv_bytes_by_context: BTreeMap<String, u64>,
    #[serde(default)]
    pub lazy_table: bool,
    #[serde(default)]
    pub lazy_table_bytes: Option<u64>,
    #[serde(default)]
    pub placement: Option<Placement>,
    #[serde(default)]
    pub request_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub microbatch: Option<u64>,
    #[serde(default)]
    pub cache: Option<Cache>,
    #[serde(default)]
    pub slots: Option<u64>,
    #[serde(default)]
    pub note: Option<String>,
}

impl ModelVariant {
    /// Checked sum of all file byte sizes for this variant.
    pub(crate) fn checked_total_bytes(&self) -> Result<u64> {
        checked_byte_sum(self.files.iter().map(|f| f.bytes))
            .context("model variant byte total overflow")
    }

    /// Total byte size of all files in this variant (saturates to `u64::MAX` on overflow).
    pub fn total_bytes(&self) -> u64 {
        checked_byte_sum(self.files.iter().map(|f| f.bytes)).unwrap_or(u64::MAX)
    }
}

pub(crate) fn checked_byte_sum(iter: impl IntoIterator<Item = u64>) -> Option<u64> {
    let mut total = 0u64;
    for b in iter {
        total = total.checked_add(b)?;
    }
    Some(total)
}

/// Thin model reference inside a schema-2 `catalog/profiles/<profile>.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProfileModelRef {
    pub id: String,
    pub variant: String,
    #[serde(default)]
    pub context: Option<u64>,
    #[serde(default)]
    pub slots: Option<u64>,
    #[serde(default)]
    pub cache: Option<Cache>,
    #[serde(default)]
    pub microbatch: Option<u64>,
    #[serde(default)]
    pub placement: Option<Placement>,
    #[serde(default)]
    pub request_timeout_seconds: Option<u64>,
    #[serde(default)]
    pub kv_bytes: Option<u64>,
    #[serde(default)]
    pub kv_layout: Option<Vec<KvLayer>>,
}

pub fn load_model_docs(models_dir: &Path) -> Result<BTreeMap<String, ModelDoc>> {
    let mut docs = BTreeMap::new();
    for entry in
        fs::read_dir(models_dir).with_context(|| format!("read {}", models_dir.display()))?
    {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid model filename")?;
        let raw = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let doc: ModelDoc =
            serde_json::from_slice(&raw).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            doc.id == stem,
            "{}: id '{}' does not match filename '{stem}'",
            path.display(),
            doc.id
        );
        docs.insert(doc.id.clone(), doc);
    }
    ensure!(
        !docs.is_empty(),
        "no model docs in {}",
        models_dir.display()
    );
    Ok(docs)
}

pub fn load_embedded_model_docs() -> BTreeMap<String, ModelDoc> {
    let mut docs = BTreeMap::new();
    for (name, raw) in crate::catalog::hub::embedded_catalog::EMBEDDED_MODELS {
        let doc: ModelDoc = serde_json::from_str(raw)
            .unwrap_or_else(|err| panic!("embedded model {name} failed to parse: {err}"));
        docs.insert(doc.id.clone(), doc);
    }
    docs
}

pub fn load_embedded_profile_raw(profile: &str) -> Option<&'static str> {
    let file_name = format!("{profile}.json");
    crate::catalog::hub::embedded_catalog::EMBEDDED_PROFILE_MANIFESTS
        .iter()
        .find(|(name, _)| *name == file_name)
        .map(|(_, raw)| *raw)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Model {
    pub id: String,
    pub kind: Kind,
    pub context: u64,
    pub slots: u64,
    pub cache: Cache,
    pub files: Vec<Artifact>,
    #[serde(default)]
    pub kv_bytes: Option<u64>,
    #[serde(default)]
    pub kv_layout: Option<Vec<KvLayer>>,
    #[serde(default)]
    pub dimensions: Option<u64>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub placement: Placement,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_timeout_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub microbatch: Option<u64>,
    #[serde(default)]
    pub lazy_table: bool,
    #[serde(default)]
    pub lazy_table_bytes: Option<u64>,
}

impl Model {
    pub fn resident_bytes(&self) -> Result<u64> {
        let bytes = self.files.iter().try_fold(0u64, |total, artifact| {
            total
                .checked_add(artifact.bytes)
                .context("weight size overflow")
        })?;
        bytes
            .checked_sub(self.lazy_table_bytes.unwrap_or_default())
            .context("lazy table exceeds model size")
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.context > 0
                && self.context.is_multiple_of(256)
                && (1..=32).contains(&self.slots)
                && self.context.checked_mul(self.slots).is_some(),
            "{}: invalid context or slots",
            self.id
        );
        ensure!(self.kv_bytes != Some(0), "{}: invalid KV budget", self.id);
        ensure!(
            (1..=100).contains(&self.files.len()),
            "{}: invalid file count",
            self.id
        );
        ensure!(
            self.microbatch
                .is_none_or(|n| self.kind == Kind::Generation && matches!(n, 128 | 256 | 512)),
            "{}: invalid generation microbatch",
            self.id
        );
        for item in &self.files {
            validate_artifact(item).with_context(|| format!("{}: invalid file lock", self.id))?;
        }
        let all_dubu_shards = !self.files.is_empty()
            && self
                .files
                .iter()
                .all(|item| crate::core::is_shard_extension(item.name()));
        if !all_dubu_shards && (self.files.len() > 1 || SHARD.is_match(self.files[0].name())) {
            let parts = SHARD
                .captures(self.files[0].name())
                .context("missing first GGUF shard")?;
            for (index, item) in self.files.iter().enumerate() {
                ensure!(
                    item.name()
                        == format!(
                            "{}-{:05}-of-{:05}.gguf",
                            &parts[1],
                            index + 1,
                            self.files.len()
                        ),
                    "{}: incomplete, unordered or mixed GGUF shards",
                    self.id
                );
            }
        }
        let resident = self.resident_bytes()?;
        ensure!(
            match self.lazy_table_bytes {
                Some(size) => self.lazy_table && size != 0 && resident != 0,
                None => !self.lazy_table,
            },
            "{}: invalid lazy lookup table budget",
            self.id
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct ThinManifest {
    pub schema: u64,
    pub nodes: usize,
    pub status: String,
    #[serde(default)]
    pub profile: Option<String>,
    pub limit_gib: Vec<u64>,
    #[serde(default)]
    pub default_generation: Option<String>,
    #[serde(default)]
    pub live_generation: Option<String>,
    pub models: Vec<ProfileModelRef>,
    #[serde(default)]
    pub minimum_nodes: HashMap<String, usize>,
}

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub schema: u64,
    pub nodes: usize,
    pub status: String,
    #[serde(default)]
    pub profile: Option<String>,
    pub limit_gib: Vec<u64>,
    pub default_generation: Option<String>,
    #[serde(default)]
    pub live_generation: Option<String>,
    pub models: Vec<Model>,
    #[serde(default)]
    minimum_nodes: HashMap<String, usize>,
}

fn ascii_component(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

pub fn valid_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn valid_repo(repo: &str, revision: &str) -> bool {
    repo.split_once('/').is_some_and(|(owner, name)| {
        ascii_component(owner)
            && ascii_component(name)
            && !matches!(owner, "." | "..")
            && !matches!(name, "." | "..")
    }) && valid_hex(revision, 40)
}

fn valid_path(value: &str, source: bool) -> bool {
    !value.bytes().any(|b| b < 32 || b == b'\\')
        && value
            .split('/')
            .all(|part| !matches!(part, "" | "." | ".."))
        && (value.ends_with(".gguf")
            || crate::core::is_shard_extension(value)
            || (source && value.ends_with(".gguf_file")))
}

pub(crate) fn validate_artifact(item: &Artifact) -> Result<()> {
    ensure!(
        valid_path(&item.path, false)
            && ascii_component(item.name())
            && item.bytes > 0
            && valid_hex(&item.sha256, 64),
        "invalid GGUF artifact path, size or SHA-256"
    );
    match (&item.repo, &item.revision) {
        (Some(repo), Some(revision)) => {
            ensure!(
                valid_repo(repo, revision),
                "weights require an immutable lock"
            );
            ensure!(
                item.source_path
                    .as_deref()
                    .is_none_or(|path| valid_path(path, true)),
                "invalid source path"
            );
        }
        (None, None) => ensure!(
            item.source_path.is_none() && item.path.starts_with("weights/"),
            "catalog-owned weights must be under weights/"
        ),
        _ => bail!("missing immutable weight lock"),
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    let allowed = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    id.len() <= 80
        && id.bytes().next().is_some_and(allowed)
        && id.bytes().all(|b| allowed(b) || b == b'-')
}

fn embedding_dimensions(id: &str) -> Option<u64> {
    match id {
        DEFAULT_EMBEDDING => Some(1024),
        "qwen3-embedding-4b" => Some(2560),
        "qwen3-embedding-8b" => Some(4096),
        _ => None,
    }
}

fn resolve_ref(r: &ProfileModelRef, models: &BTreeMap<String, ModelDoc>) -> Result<Model> {
    let doc = models
        .get(&r.id)
        .with_context(|| format!("unknown catalog model '{}'", r.id))?;
    let var = doc
        .variants
        .get(&r.variant)
        .with_context(|| format!("model '{}' has no variant '{}'", r.id, r.variant))?;
    let context = r
        .context
        .or(doc.context)
        .with_context(|| format!("{}/{}: missing context", r.id, r.variant))?;
    let slots = r.slots.or(var.slots).or(doc.slots).unwrap_or(1);
    let cache = r.cache.or(var.cache).or(doc.cache).unwrap_or(Cache::Q8);
    let kv_bytes = r
        .kv_bytes
        .or_else(|| var.kv_bytes_by_context.get(&context.to_string()).copied());
    Ok(Model {
        id: doc.id.clone(),
        kind: doc.kind,
        context,
        slots,
        cache,
        files: var.files.clone(),
        kv_bytes,
        kv_layout: r.kv_layout.clone(),
        dimensions: doc.dimensions,
        optional: doc.optional,
        placement: r.placement.or(var.placement).unwrap_or_default(),
        request_timeout_seconds: r.request_timeout_seconds.or(var.request_timeout_seconds),
        microbatch: r.microbatch.or(var.microbatch),
        lazy_table: var.lazy_table,
        lazy_table_bytes: var.lazy_table_bytes,
    })
}

impl Manifest {
    /// Parses a schema-2 thin profile (resolved against embedded catalog models).
    pub fn parse(raw: &[u8], nodes: usize, allow_candidate: bool) -> Result<Self> {
        let embedded = load_embedded_model_docs();
        Self::parse_with_models(raw, &embedded, nodes, allow_candidate)
    }

    pub fn parse_with_models(
        raw: &[u8],
        models: &BTreeMap<String, ModelDoc>,
        nodes: usize,
        allow_candidate: bool,
    ) -> Result<Self> {
        ensure!(raw.len() <= MAX_MANIFEST, "manifest exceeds 1 MiB");
        let source: Value = serde_json::from_slice(raw)?;
        let schema = source.get("schema").and_then(Value::as_u64).unwrap_or(0);
        ensure!(
            schema == 2,
            "unsupported manifest schema {schema} (expected 2)"
        );
        let thin: ThinManifest = serde_json::from_value(source.clone())?;
        let resolved_models: Vec<Model> = thin
            .models
            .iter()
            .map(|r| resolve_ref(r, models))
            .collect::<Result<_>>()?;
        let manifest = Self {
            schema: thin.schema,
            nodes: thin.nodes,
            status: thin.status,
            profile: thin.profile,
            limit_gib: thin.limit_gib,
            default_generation: thin.default_generation,
            live_generation: thin.live_generation,
            models: resolved_models,
            minimum_nodes: thin.minimum_nodes,
        };
        manifest.validate_common(&source, nodes, allow_candidate)?;
        Ok(manifest)
    }

    fn validate_common(&self, source: &Value, nodes: usize, allow_candidate: bool) -> Result<()> {
        ensure!(
            self.nodes == nodes && (1..=4).contains(&nodes),
            "unknown manifest schema or tier"
        );
        ensure!(
            !source.get("profile").is_some_and(Value::is_null),
            "null profile"
        );
        if let Some(profile) = &self.profile {
            ensure!(valid_id(profile), "invalid profile name");
        }
        ensure!(
            self.status == "qualified" || (allow_candidate && self.status == "candidate"),
            "catalog tier is not qualified"
        );
        ensure!(
            self.limit_gib.len() == nodes && !self.limit_gib.contains(&0),
            "missing per-node LLM memory limits"
        );
        ensure!(
            (1..=32).contains(&self.models.len()),
            "invalid number of models"
        );
        let mut ids = HashSet::new();
        let mut generation = HashSet::new();
        let raw_models = source["models"].as_array().context("missing models")?;
        for (model, _original) in self.models.iter().zip(raw_models) {
            ensure!(
                ids.insert(model.id.as_str()),
                "duplicate model ID {}",
                model.id
            );
            match model.kind {
                Kind::Generation => {
                    ensure!(
                        valid_id(&model.id)
                            && embedding_dimensions(&model.id).is_none()
                            && !model.optional,
                        "{}: invalid generation ID",
                        model.id
                    );
                    generation.insert(model.id.as_str());
                }
                Kind::Embedding => ensure!(
                    model.dimensions.is_some()
                        && model.dimensions == embedding_dimensions(&model.id)
                        && model.slots == 1
                        && model.optional == (model.id != DEFAULT_EMBEDDING),
                    "{}: invalid embedding profile",
                    model.id
                ),
            }
            ensure!(
                model.request_timeout_seconds.is_none_or(|seconds| {
                    model.kind == Kind::Generation && (115..=21600).contains(&seconds)
                }),
                "{}: invalid generation request timeout",
                model.id
            );
            model.validate()?;
        }
        ensure!(!generation.is_empty(), "missing generation model");
        ensure!(
            self.minimum_nodes.len() <= 32
                && self.minimum_nodes.iter().all(|(id, &tier)| {
                    valid_id(id)
                        && embedding_dimensions(id).is_none()
                        && !ids.contains(id.as_str())
                        && (nodes + 1..=4).contains(&tier)
                }),
            "invalid minimum node requirements"
        );
        if generation.len() > 1 || source.get("default_generation").is_some() {
            ensure!(
                self.default_generation
                    .as_deref()
                    .is_some_and(|id| generation.contains(id)),
                "default_generation must name a generation model"
            );
        }
        if source.get("live_generation").is_some() {
            ensure!(
                self.live_generation
                    .as_deref()
                    .is_some_and(|id| generation.contains(id)),
                "live_generation must name a generation model"
            );
        }
        Ok(())
    }

    pub fn select(&mut self, default: &str, generation: &str, embeddings: &str) -> Result<String> {
        let optional = selections(embeddings)?;
        let mut allowed = selections(generation)?
            .into_iter()
            .map(str::to_owned)
            .collect::<HashSet<_>>();
        let fallback = self
            .models
            .iter()
            .find(|model| model.kind == Kind::Generation)
            .context("missing generation")?;
        let default = if !default.is_empty() {
            default
        } else if !generation.is_empty() {
            generation.split(',').next().unwrap_or_default()
        } else {
            self.default_generation.as_deref().unwrap_or(&fallback.id)
        };
        ensure!(
            allowed.is_empty() || allowed.contains(default),
            "startup model is outside the generation allowlist"
        );
        allowed.insert(default.to_owned());
        for name in &allowed {
            if let Some(nodes) = self.minimum_nodes.get(name) {
                bail!("{name} requires at least {nodes} nodes");
            }
            ensure!(
                self.models
                    .iter()
                    .any(|m| m.kind == Kind::Generation && m.id == *name),
                "generation selection contains an ID outside the catalog: {name}"
            );
        }
        for name in &optional {
            ensure!(
                self.models
                    .iter()
                    .any(|m| m.kind == Kind::Embedding && m.optional && m.id == *name),
                "unknown optional embedding: {name}"
            );
        }
        let default = default.to_owned();
        self.models.retain(|m| match m.kind {
            Kind::Generation => allowed.contains(m.id.as_str()),
            Kind::Embedding => !m.optional || optional.contains(m.id.as_str()),
        });
        self.default_generation = Some(default.clone());
        Ok(default)
    }
}

fn selections(value: &str) -> Result<HashSet<&str>> {
    let items = value.split(',').filter(|_| !value.is_empty());
    let names: HashSet<_> = items.clone().collect();
    ensure!(
        items.count() == names.len() && !names.contains(""),
        "empty or duplicate selection"
    );
    Ok(names)
}

pub fn generation_budget(manifest: &Manifest, nodes: &[u64], measured: &[u64]) -> Result<Vec<u64>> {
    ensure!(
        nodes.len() == manifest.limit_gib.len() && measured.len() == manifest.models.len(),
        "model or node capacity count mismatch"
    );
    let mut budgets = nodes
        .iter()
        .zip(&manifest.limit_gib)
        .map(|(total, limit)| {
            ensure!(
                *total >= *limit,
                "node capacity ({total} GiB) is below profile LLM memory limit ({limit} GiB)"
            );
            Ok(*limit)
        })
        .collect::<Result<Vec<_>>>()?;
    let required = manifest
        .models
        .iter()
        .zip(measured)
        .map(|(model, kv)| {
            model
                .resident_bytes()?
                .checked_add(*kv)
                .context("model memory exceeds range")
        })
        .collect::<Result<Vec<_>>>()?;
    let local = manifest
        .models
        .iter()
        .zip(&required)
        .filter(|(m, _)| m.kind == Kind::Embedding)
        .try_fold(0u64, |sum, (_, size)| {
            sum.checked_add(*size)
                .context("embedding budget exceeds range")
        })?;
    let head_limit_bytes = budgets
        .first()
        .context("missing head budget")?
        .checked_mul(GIB)
        .context("head budget exceeds range")?;
    let head_available_bytes = head_limit_bytes
        .checked_sub(local)
        .filter(|&n| n >= GIB)
        .context("embeddings exhaust head capacity")?;
    let pooled_limit_bytes = budgets
        .iter()
        .try_fold(0u64, |sum, size| {
            sum.checked_add(*size)
                .context("pooled budget exceeds range")
        })?
        .checked_mul(GIB)
        .context("pooled budget exceeds range")?;
    let pooled_available_bytes = pooled_limit_bytes
        .checked_sub(local)
        .context("embeddings exhaust pooled capacity")?;
    budgets[0] = head_available_bytes / GIB;
    for (model, size) in manifest
        .models
        .iter()
        .zip(required)
        .filter(|(model, _)| model.kind == Kind::Generation)
    {
        let available_bytes = if model.placement == Placement::Head {
            head_available_bytes
        } else {
            pooled_available_bytes
        };
        ensure!(
            size <= available_bytes,
            "{}: profile exceeds GTT budget",
            model.id
        );
    }
    Ok(budgets)
}

pub fn inspect_model(model: &Model, directory: &Path) -> Result<u64> {
    if !model.files.is_empty()
        && model
            .files
            .iter()
            .all(|f| crate::core::is_shard_extension(f.name()))
    {
        for artifact in &model.files {
            let path = directory.join(artifact.name());
            crate::core::ShardFile::open(&path)
                .with_context(|| format!("{}: invalid .dubu ({})", model.id, path.display()))?;
        }
        return Ok(model.kv_bytes.unwrap_or_default());
    }
    crate::catalog::gguf_geometry::inspect(model, directory)
        .with_context(|| format!("{}: invalid GGUF", model.id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_profiles_resolve_and_fit_within_declared_budget() -> Result<()> {
        for (expected_profile, nodes, raw) in [
            (
                "20gb",
                1,
                include_bytes!("../../../../catalog/profiles/20gb.json").as_slice(),
            ),
            (
                "28gb",
                1,
                include_bytes!("../../../../catalog/profiles/28gb.json").as_slice(),
            ),
            (
                "42gb",
                1,
                include_bytes!("../../../../catalog/profiles/42gb.json").as_slice(),
            ),
            (
                "56gb",
                1,
                include_bytes!("../../../../catalog/profiles/56gb.json").as_slice(),
            ),
            (
                "84gb",
                1,
                include_bytes!("../../../../catalog/profiles/84gb.json").as_slice(),
            ),
            (
                "100gb",
                1,
                include_bytes!("../../../../catalog/profiles/100gb.json").as_slice(),
            ),
            (
                "180gb",
                1,
                include_bytes!("../../../../catalog/profiles/180gb.json").as_slice(),
            ),
            (
                "200gb-2node",
                2,
                include_bytes!("../../../../catalog/profiles/200gb-2node.json").as_slice(),
            ),
            (
                "400gb-4node",
                4,
                include_bytes!("../../../../catalog/profiles/400gb-4node.json").as_slice(),
            ),
            (
                "480gb",
                1,
                include_bytes!("../../../../catalog/profiles/480gb.json").as_slice(),
            ),
        ] {
            assert!(Manifest::parse(raw, nodes, false).is_err());
            let parsed = Manifest::parse(raw, nodes, true)?;
            assert_eq!(parsed.profile.as_deref(), Some(expected_profile));

            for model in parsed.models.iter().filter(|m| m.kind == Kind::Generation) {
                let mut per_model = Manifest::parse(raw, nodes, true)?;
                per_model.select(&model.id, "", "")?;
                let kv: Vec<u64> = per_model
                    .models
                    .iter()
                    .map(|m| m.kv_bytes.unwrap_or_default())
                    .collect();
                let budgets = generation_budget(&per_model, &parsed.limit_gib, &kv)?;
                assert!(budgets[0] < parsed.limit_gib[0]);
            }

            if let Some(live) = &parsed.live_generation {
                assert!(
                    parsed
                        .models
                        .iter()
                        .any(|m| m.kind == Kind::Generation && m.id == *live)
                );
            }

            let mut selected = Manifest::parse(raw, nodes, true)?;
            let default_id = selected.select("", "", "")?;
            assert_eq!(
                Some(default_id.as_str()),
                parsed.default_generation.as_deref()
            );
            assert_eq!(selected.models.len(), 2);
            assert_eq!(selected.models[1].id, DEFAULT_EMBEDDING);
        }

        let twenty_raw = include_bytes!("../../../../catalog/profiles/20gb.json").as_slice();
        let twenty = Manifest::parse(twenty_raw, 1, true)?;
        assert_eq!(twenty.profile.as_deref(), Some("20gb"));
        assert_eq!(twenty.models.len(), 6);
        Ok(())
    }

    #[test]
    fn cache_serde_accepts_canonical_names_only() -> Result<()> {
        for (raw, expected) in [
            ("\"f16\"", Cache::F16),
            ("\"q8\"", Cache::Q8),
            ("\"q4\"", Cache::Q4),
            ("\"k4v3\"", Cache::K4V3),
            ("\"k4v2\"", Cache::K4V2),
        ] {
            let parsed: Cache = serde_json::from_str(raw)?;
            assert_eq!(parsed, expected);
            assert_eq!(serde_json::to_string(&parsed)?, raw);
        }
        assert!(serde_json::from_str::<Cache>("\"q4_0\"").is_err());
        Ok(())
    }

    #[test]
    fn generation_budget_checks_combined_bytes_without_double_rounding() -> Result<()> {
        let make_model = |id: &str, kind: Kind, bytes: u64| Model {
            id: id.to_owned(),
            kind,
            context: 32768,
            slots: 1,
            cache: Cache::Q8,
            files: vec![Artifact {
                path: format!("weights/{id}.dubu"),
                bytes,
                sha256: "a".repeat(64),
                repo: None,
                revision: None,
                source_path: None,
            }],
            kv_bytes: None,
            kv_layout: None,
            dimensions: (kind == Kind::Embedding).then_some(1024),
            optional: false,
            placement: Placement::Head,
            request_timeout_seconds: None,
            microbatch: None,
            lazy_table: false,
            lazy_table_bytes: None,
        };
        let emb_bytes = (1.03 * GIB as f64) as u64;
        let fits_gen_bytes = (18.01 * GIB as f64) as u64;
        let over_gen_bytes = 19 * GIB;

        let manifest_fits = Manifest {
            schema: 2,
            nodes: 1,
            status: "candidate".to_owned(),
            profile: Some("20gb".to_owned()),
            limit_gib: vec![20],
            default_generation: Some("gen".to_owned()),
            live_generation: None,
            models: vec![
                make_model("gen", Kind::Generation, fits_gen_bytes),
                make_model(DEFAULT_EMBEDDING, Kind::Embedding, emb_bytes),
            ],
            minimum_nodes: HashMap::new(),
        };
        assert_eq!(generation_budget(&manifest_fits, &[20], &[0, 0])?, vec![18]);

        let manifest_over = Manifest {
            models: vec![
                make_model("gen", Kind::Generation, over_gen_bytes),
                make_model(DEFAULT_EMBEDDING, Kind::Embedding, emb_bytes),
            ],
            ..manifest_fits
        };
        assert!(generation_budget(&manifest_over, &[20], &[0, 0]).is_err());
        Ok(())
    }
}
