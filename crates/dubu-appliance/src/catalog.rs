use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};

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
    Q4_0,
    #[serde(rename = "q4", alias = "q4_h", alias = "q4h")]
    Q4,
    #[serde(rename = "q8", alias = "q8_0")]
    Q8,
    #[serde(rename = "k4v3", alias = "k4v3h", alias = "k4_v3_h")]
    K4V3,
    #[serde(rename = "k4v2", alias = "k4v2h", alias = "k4_v2_h")]
    K4V2,
}

impl Cache {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4 => "q4",
            Self::Q8 => "q8",
            Self::K4V3 => "k4v3",
            Self::K4V2 => "k4v2",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LoadMode {
    #[default]
    None,
    Dio,
}

impl LoadMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Dio => "dio",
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

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Artifact {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub repo: Option<String>,
    pub revision: Option<String>,
    pub source_path: Option<String>,
}

impl Artifact {
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or_default()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct KvLayer {
    pub layer: u64,
    pub cells: u64,
    pub k: u64,
    pub v: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Model {
    pub id: String,
    pub kind: Kind,
    pub context: u64,
    pub slots: u64,
    pub cache: Cache,
    pub files: Vec<Artifact>,
    pub kv_bytes: Option<u64>,
    pub kv_layout: Option<Vec<KvLayer>>,
    pub dimensions: Option<u64>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub placement: Placement,
    pub reasoning: Option<String>,
    pub reasoning_budget_tokens: Option<u64>,
    pub prompt_cache_ram_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_timeout_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub microbatch: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<LoadMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_split: Option<Vec<u64>>,
    #[serde(default)]
    pub lazy_table: bool,
    pub lazy_table_bytes: Option<u64>,
    #[serde(default)]
    pub kv_unified: bool,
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
            self.reasoning_budget_tokens
                .is_none_or(|n| self.kind == Kind::Generation && n < self.context),
            "{}: invalid reasoning budget",
            self.id
        );
        ensure!(
            self.prompt_cache_ram_mib
                .is_none_or(|n| self.kind == Kind::Generation && n == 0),
            "{}: invalid prompt cache setting",
            self.id
        );
        ensure!(
            self.microbatch
                .is_none_or(|n| self.kind == Kind::Generation && matches!(n, 128 | 256 | 512)),
            "{}: invalid generation microbatch",
            self.id
        );
        ensure!(
            self.load_mode.is_none() || self.kind == Kind::Generation,
            "{}: load mode requires a generation profile",
            self.id
        );
        for item in &self.files {
            validate_artifact(item).with_context(|| format!("{}: invalid file lock", self.id))?;
        }
        let all_dubu_shards = !self.files.is_empty()
            && self
                .files
                .iter()
                .all(|item| dubu_core::is_dubu_extension(item.name()));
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
            || dubu_core::is_dubu_extension(value)
            || (source && value.ends_with(".gguf_file")))
}

fn validate_artifact(item: &Artifact) -> Result<()> {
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
        _ => anyhow::bail!("missing immutable weight lock"),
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

impl Manifest {
    pub fn parse(raw: &[u8], nodes: usize, allow_candidate: bool) -> Result<Self> {
        ensure!(raw.len() <= MAX_MANIFEST, "manifest exceeds 1 MiB");
        let source: serde_json::Value = serde_json::from_slice(raw)?;
        let manifest: Self = serde_json::from_value(source.clone())?;
        ensure!(
            manifest.schema == 1 && manifest.nodes == nodes && (1..=4).contains(&nodes),
            "unknown manifest schema or tier"
        );
        ensure!(
            !source
                .get("profile")
                .is_some_and(serde_json::Value::is_null),
            "null profile"
        );
        if let Some(profile) = &manifest.profile {
            ensure!(valid_id(profile), "invalid profile name");
        }
        ensure!(
            manifest.status == "qualified" || (allow_candidate && manifest.status == "candidate"),
            "catalog tier is not qualified"
        );
        ensure!(
            manifest.limit_gib.len() == nodes && !manifest.limit_gib.contains(&0),
            "missing per-node LLM memory limits"
        );
        ensure!(
            (1..=32).contains(&manifest.models.len()),
            "invalid number of models"
        );
        let mut ids = HashSet::new();
        let mut generation = HashSet::new();
        for (model, original) in manifest
            .models
            .iter()
            .zip(source["models"].as_array().context("missing models")?)
        {
            ensure!(
                ids.insert(model.id.as_str()),
                "duplicate model ID {}",
                model.id
            );
            // Optional typed values must retain the same presence rules as the publisher.
            if let Some(key) = ["repo", "revision", "source_path"].into_iter().find(|key| {
                original["files"].as_array().is_some_and(|files| {
                    files
                        .iter()
                        .any(|file| file.get(key).is_some_and(serde_json::Value::is_null))
                })
            }) {
                anyhow::bail!("{}: null {key} in file lock", model.id);
            }
            for key in [
                "reasoning",
                "reasoning_budget_tokens",
                "prompt_cache_ram_mib",
                "request_timeout_seconds",
                "microbatch",
                "load_mode",
                "tensor_split",
                "lazy_table_bytes",
                "kv_layout",
                "kv_unified",
            ] {
                ensure!(
                    !original.get(key).is_some_and(serde_json::Value::is_null),
                    "{}: null {key}",
                    model.id
                );
            }
            if let Some(split) = &model.tensor_split {
                ensure!(
                    model.kind == Kind::Generation
                        && model.placement == Placement::Pooled
                        && nodes == 2
                        && split.len() == 2
                        && split.iter().all(|n| (1..=256).contains(n)),
                    "{}: tensor split requires two positive pooled shares",
                    model.id
                );
            }
            match model.kind {
                Kind::Generation => {
                    ensure!(
                        valid_id(&model.id)
                            && embedding_dimensions(&model.id).is_none()
                            && !model.optional,
                        "{}: invalid generation ID",
                        model.id
                    );
                    ensure!(
                        model
                            .reasoning
                            .as_deref()
                            .is_none_or(|mode| matches!(mode, "on" | "off" | "auto")),
                        "{}: invalid reasoning mode",
                        model.id
                    );
                    generation.insert(model.id.as_str());
                }
                Kind::Embedding => ensure!(
                    model.dimensions.is_some()
                        && model.dimensions == embedding_dimensions(&model.id)
                        && model.slots == 1
                        && model.optional == (model.id != DEFAULT_EMBEDDING)
                        && [
                            "placement",
                            "lazy_table",
                            "lazy_table_bytes",
                            "reasoning",
                            "kv_layout",
                            "kv_unified"
                        ]
                        .iter()
                        .all(|key| original.get(key).is_none()),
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
            manifest.minimum_nodes.len() <= 32
                && manifest.minimum_nodes.iter().all(|(id, &tier)| {
                    valid_id(id)
                        && embedding_dimensions(id).is_none()
                        && !ids.contains(id.as_str())
                        && (nodes + 1..=4).contains(&tier)
                }),
            "invalid minimum node requirements"
        );
        if generation.len() > 1 || source.get("default_generation").is_some() {
            ensure!(
                manifest
                    .default_generation
                    .as_deref()
                    .is_some_and(|id| generation.contains(id)),
                "default_generation must name a generation model"
            );
        }
        if source.get("live_generation").is_some() {
            ensure!(
                manifest
                    .live_generation
                    .as_deref()
                    .is_some_and(|id| generation.contains(id)),
                "live_generation must name a generation model"
            );
        }
        Ok(manifest)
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
                anyhow::bail!("{name} requires at least {nodes} nodes");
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
    let head = budgets.first_mut().context("missing head budget")?;
    *head = head
        .checked_sub(local.div_ceil(GIB))
        .filter(|n| *n > 0)
        .context("embeddings exhaust head capacity")?;
    let pooled = budgets.iter().try_fold(0u64, |sum, size| {
        sum.checked_add(*size)
            .context("pooled budget exceeds range")
    })?;
    for (model, size) in manifest
        .models
        .iter()
        .zip(required)
        .filter(|(model, _)| model.kind == Kind::Generation)
    {
        let available = if model.placement == Placement::Head {
            budgets[0]
        } else {
            pooled
        };
        ensure!(
            size.div_ceil(GIB) <= available,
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
            .all(|f| dubu_core::is_dubu_extension(f.name()))
    {
        for artifact in &model.files {
            let path = directory.join(artifact.name());
            dubu_core::DubuShardFile::open(&path)
                .with_context(|| format!("{}: invalid .dubu ({})", model.id, path.display()))?;
        }
        return Ok(model.kv_bytes.unwrap_or_default());
    }
    crate::gguf::inspect(model, directory).with_context(|| format!("{}: invalid GGUF", model.id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_profiles_validate_and_fit_within_declared_budget() -> Result<()> {
        for (expected_profile, nodes, raw) in [
            (
                "28gb",
                1,
                include_bytes!("../../../catalog/profiles/28gb.json").as_slice(),
            ),
            (
                "42gb",
                1,
                include_bytes!("../../../catalog/profiles/42gb.json").as_slice(),
            ),
            (
                "56gb",
                1,
                include_bytes!("../../../catalog/profiles/56gb.json").as_slice(),
            ),
            (
                "84gb",
                1,
                include_bytes!("../../../catalog/profiles/84gb.json").as_slice(),
            ),
            (
                "100gb",
                1,
                include_bytes!("../../../catalog/profiles/100gb.json").as_slice(),
            ),
            (
                "180gb",
                1,
                include_bytes!("../../../catalog/profiles/180gb.json").as_slice(),
            ),
            (
                "200gb-2node",
                2,
                include_bytes!("../../../catalog/profiles/200gb-2node.json").as_slice(),
            ),
            (
                "400gb-4node",
                4,
                include_bytes!("../../../catalog/profiles/400gb-4node.json").as_slice(),
            ),
            (
                "480gb",
                1,
                include_bytes!("../../../catalog/profiles/480gb.json").as_slice(),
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
                assert!(
                    budgets[0] < parsed.limit_gib[0],
                    "{expected_profile}/{} budget did not reserve embeddings headroom under hard roof",
                    model.id
                );
            }

            if let Some(live) = &parsed.live_generation {
                assert!(
                    parsed
                        .models
                        .iter()
                        .any(|m| m.kind == Kind::Generation && m.id == *live),
                    "{expected_profile}: invalid live_generation {live}"
                );
            }

            let mut selected = Manifest::parse(raw, nodes, true)?;
            let default_id = selected.select("", "", "")?;
            assert_eq!(
                Some(default_id.as_str()),
                parsed.default_generation.as_deref(),
                "{expected_profile}: default generation mismatch"
            );
            assert_eq!(selected.models.len(), 2);
            assert_eq!(selected.models[1].id, DEFAULT_EMBEDDING);
        }

        let embed_only = include_bytes!("../../../catalog/profiles/20gb.json").as_slice();
        let err = Manifest::parse(embed_only, 1, true).unwrap_err();
        assert!(
            err.to_string().contains("missing generation model"),
            "unexpected 20gb error: {err}"
        );
        Ok(())
    }

    #[test]
    fn selection_explains_a_model_available_on_a_larger_tier() -> Result<()> {
        let mut value: serde_json::Value =
            serde_json::from_slice(include_bytes!("../../../catalog/profiles/100gb.json"))?;
        value["minimum_nodes"] = serde_json::json!({"pair-model": 2});
        let mut manifest = Manifest::parse(&serde_json::to_vec(&value)?, 1, true)?;
        let error = manifest.select("pair-model", "", "").unwrap_err();
        assert_eq!(error.to_string(), "pair-model requires at least 2 nodes");
        value["minimum_nodes"] = serde_json::json!({"gemma-4-31b": 2});
        assert!(Manifest::parse(&serde_json::to_vec(&value)?, 1, true).is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_live_generation_and_null_profile_metadata() -> Result<()> {
        let mut bad: serde_json::Value =
            serde_json::from_slice(include_bytes!("../../../catalog/profiles/100gb.json"))?;
        bad["live_generation"] = serde_json::json!(DEFAULT_EMBEDDING);
        assert!(Manifest::parse(&serde_json::to_vec(&bad)?, 1, true).is_err());

        let mut null_profile: serde_json::Value =
            serde_json::from_slice(include_bytes!("../../../catalog/profiles/100gb.json"))?;
        null_profile["profile"] = serde_json::Value::Null;
        assert!(Manifest::parse(&serde_json::to_vec(&null_profile)?, 1, true).is_err());
        Ok(())
    }

    #[test]
    fn accepts_dubu_artifacts_in_size_profiles() -> Result<()> {
        let mut val: serde_json::Value =
            serde_json::from_slice(include_bytes!("../../../catalog/profiles/28gb.json"))?;
        val["models"][0]["files"] = serde_json::json!([
            {
                "path": "weights/model-28gb.dubu",
                "bytes": 24000000000u64,
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            }
        ]);
        let parsed = Manifest::parse(&serde_json::to_vec(&val)?, 1, true)?;
        assert_eq!(parsed.profile.as_deref(), Some("28gb"));
        assert_eq!(parsed.models[0].files[0].name(), "model-28gb.dubu");
        Ok(())
    }

    #[test]
    fn cache_serde_accepts_canonical_and_legacy_aliases() -> Result<()> {
        for (raw, expected, canonical) in [
            ("\"f16\"", Cache::F16, "\"f16\""),
            ("\"q4_0\"", Cache::Q4_0, "\"q4_0\""),
            ("\"q8\"", Cache::Q8, "\"q8\""),
            ("\"q8_0\"", Cache::Q8, "\"q8\""),
            ("\"q4\"", Cache::Q4, "\"q4\""),
            ("\"q4_h\"", Cache::Q4, "\"q4\""),
            ("\"q4h\"", Cache::Q4, "\"q4\""),
            ("\"k4v3\"", Cache::K4V3, "\"k4v3\""),
            ("\"k4v3h\"", Cache::K4V3, "\"k4v3\""),
            ("\"k4_v3_h\"", Cache::K4V3, "\"k4v3\""),
            ("\"k4v2\"", Cache::K4V2, "\"k4v2\""),
            ("\"k4v2h\"", Cache::K4V2, "\"k4v2\""),
            ("\"k4_v2_h\"", Cache::K4V2, "\"k4v2\""),
        ] {
            let parsed: Cache = serde_json::from_str(raw)?;
            assert_eq!(parsed, expected, "raw={raw}");
            assert_eq!(serde_json::to_string(&parsed)?, canonical);
        }
        Ok(())
    }
}
