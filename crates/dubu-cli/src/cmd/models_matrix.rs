//! Enriched catalog matrix rows (`std` vs `uncensored` vs `media`, tiers, fit, hints).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::fit::{FitVerdict, ModelAssessment};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ModelVariant {
    Standard,
    Uncensored,
    Media,
}

impl ModelVariant {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Standard => "std",
            Self::Uncensored => "uncensored",
            Self::Media => "media",
        }
    }

    #[cfg(feature = "tui")]
    pub(crate) fn short_label(self) -> &'static str {
        match self {
            Self::Standard => "std",
            Self::Uncensored => "uncens",
            Self::Media => "media",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModelMatrixRow {
    pub id: String,
    pub variant: ModelVariant,
    pub kind: String,
    pub tiers: Vec<String>,
    pub size_gib: Option<f64>,
    pub context: Option<usize>,
    pub fit: String,
    pub fit_verdict: FitVerdict,
    pub est_decode_tok_s: Option<f64>,
    pub status: String,
    pub installed: bool,
    pub loaded: bool,
    pub recommended: bool,
    pub source: String,
    pub hint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct MatrixFilter {
    pub uncensored: bool,
    pub standard: bool,
    pub fit_only: bool,
    pub media: bool,
    pub installed: bool,
    pub tier: Option<String>,
    pub modality: Option<String>,
    pub include_catalog: bool,
}

impl MatrixFilter {
    pub(crate) fn matches(&self, row: &ModelMatrixRow) -> bool {
        if self.installed && !(row.installed || row.loaded) {
            return false;
        }
        if self.fit_only && matches!(row.fit_verdict, FitVerdict::DoesNotFit { .. }) {
            return false;
        }
        if self.uncensored && row.variant != ModelVariant::Uncensored {
            return false;
        }
        if self.standard && row.variant != ModelVariant::Standard {
            return false;
        }
        if self.media && row.variant != ModelVariant::Media {
            return false;
        }
        if !self.media && row.variant == ModelVariant::Media && !self.include_catalog {
            return false;
        }
        if let Some(ref t) = self.tier {
            let needle = t.trim().to_ascii_lowercase();
            if !needle.is_empty()
                && !row
                    .tiers
                    .iter()
                    .any(|item| item.to_ascii_lowercase().contains(&needle))
            {
                return false;
            }
        }
        if let Some(ref modality) = self.modality {
            let needle = modality.trim().to_ascii_lowercase();
            if !needle.is_empty() && row.kind.to_ascii_lowercase() != needle {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Default, Clone)]
struct CatalogModelMeta {
    tiers: Vec<String>,
    kind: Option<String>,
    recommended_hint: Option<String>,
}

pub(crate) fn is_uncensored(id: &str, source: &str) -> bool {
    let id_l = id.to_ascii_lowercase();
    let src_l = source.to_ascii_lowercase();
    id_l.contains("uncensored")
        || id_l.contains("abliterated")
        || id_l.contains("heretic")
        || src_l.contains("uncensored")
        || src_l.contains("heretic")
}

fn find_catalog_models_dir(catalog_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = catalog_dir {
        let p = dir.join("models");
        if p.is_dir() {
            return Some(p);
        }
        if dir.is_dir() {
            return Some(dir.to_path_buf());
        }
    }
    let cwd = Path::new("catalog/models");
    if cwd.is_dir() {
        return Some(cwd.to_path_buf());
    }
    None
}

fn load_catalog_meta(catalog_dir: Option<&Path>) -> BTreeMap<String, CatalogModelMeta> {
    let mut out = BTreeMap::new();
    let Some(dir) = find_catalog_models_dir(catalog_dir) else {
        return out;
    };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(id) = doc.get("id").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let mut tiers: Vec<String> = doc
            .get("variants")
            .and_then(serde_json::Value::as_object)
            .map(|vars| vars.keys().cloned().collect())
            .unwrap_or_default();
        tiers.sort();
        let kind = doc
            .get("kind")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let hint = doc
            .get("notes")
            .or_else(|| doc.get("summary"))
            .and_then(serde_json::Value::as_str)
            .map(|s| s.chars().take(40).collect());
        out.insert(
            id.to_owned(),
            CatalogModelMeta {
                tiers,
                kind,
                recommended_hint: hint,
            },
        );
    }
    out
}

pub(crate) fn build_llm_rows(
    assessments: &[ModelAssessment],
    catalog_dir: Option<&Path>,
) -> Vec<ModelMatrixRow> {
    let meta = load_catalog_meta(catalog_dir);
    assessments
        .iter()
        .map(|m| {
            let info = meta.get(&m.id);
            let variant = if is_uncensored(&m.id, &m.source) {
                ModelVariant::Uncensored
            } else {
                ModelVariant::Standard
            };
            let tiers = info
                .map(|i| i.tiers.clone())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| {
                    m.size_gib
                        .map(|g| vec![format!("{g:.1}G")])
                        .unwrap_or_default()
                });
            let fit = match &m.verdict {
                FitVerdict::FitsInUma => "UMA".to_owned(),
                FitVerdict::StreamsFromSsd { .. } => "SSD".to_owned(),
                FitVerdict::DoesNotFit { .. } => "TOO BIG".to_owned(),
            };
            let status = if m.loaded {
                "loaded".to_owned()
            } else if m.installed {
                "installed".to_owned()
            } else {
                "hub".to_owned()
            };
            let kind = info
                .and_then(|i| i.kind.clone())
                .unwrap_or_else(|| m.kind.clone());
            let mut hint_parts = Vec::new();
            if m.recommended {
                hint_parts.push("best fit".to_owned());
            }
            if kind == "embedding" {
                hint_parts.push("embed".to_owned());
            } else if let Some(s) = m.est_decode_tok_s
                && s.is_finite()
                && s > 0.0
            {
                hint_parts.push(format!("~{:.0} t/s", s.max(1.0)));
            }
            if matches!(m.verdict, FitVerdict::StreamsFromSsd { .. }) {
                hint_parts.push("ssd-offload".to_owned());
            } else if let FitVerdict::DoesNotFit { deficit_gib } = m.verdict {
                hint_parts.push(format!("+{deficit_gib:.0}G short"));
            }
            if hint_parts.is_empty()
                && let Some(h) = info.and_then(|i| i.recommended_hint.clone())
            {
                hint_parts.push(h);
            }
            ModelMatrixRow {
                id: m.id.clone(),
                variant,
                kind,
                tiers,
                size_gib: m.size_gib,
                context: m.context,
                fit,
                fit_verdict: m.verdict.clone(),
                est_decode_tok_s: m.est_decode_tok_s,
                status,
                installed: m.installed,
                loaded: m.loaded,
                recommended: m.recommended,
                source: m.source.clone(),
                hint: if hint_parts.is_empty() {
                    "—".to_owned()
                } else {
                    hint_parts.join(" · ")
                },
                primary_path: m.primary_path.clone(),
            }
        })
        .collect()
}

pub(crate) fn build_media_rows(lock_path: &Path) -> Vec<ModelMatrixRow> {
    let Ok(lock_data) = dubu_core::core::media_lock::load_lock(lock_path) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(lock_data.models.len());
    for (id, entry) in &lock_data.models {
        let modality = entry.modality_str().to_owned();
        let tiers = if entry.loras.is_empty() {
            vec![format!("{}f", entry.files.len())]
        } else {
            vec![format!("{}f+{}L", entry.files.len(), entry.loras.len())]
        };
        let hint = if entry.license.is_empty() {
            modality.clone()
        } else {
            format!("{modality} · {}", entry.license)
        };
        out.push(ModelMatrixRow {
            id: id.clone(),
            variant: ModelVariant::Media,
            kind: modality,
            tiers,
            size_gib: None,
            context: None,
            fit: "MEDIA".to_owned(),
            fit_verdict: FitVerdict::FitsInUma,
            est_decode_tok_s: None,
            status: "hub".to_owned(),
            installed: false,
            loaded: false,
            recommended: false,
            source: "catalog/media/models.json".to_owned(),
            hint,
            primary_path: None,
        });
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

pub(crate) fn format_tiers(tiers: &[String]) -> String {
    if tiers.is_empty() {
        return "—".to_owned();
    }
    if tiers.len() <= 3 {
        tiers.join(",")
    } else {
        format!("{},{},+{}", tiers[0], tiers[1], tiers.len() - 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_uncensored_and_filters_matrix() {
        assert!(is_uncensored("gemma-4-31b-uncensored", "hub"));
        assert!(is_uncensored("custom", "local/heretic-run"));
        assert!(!is_uncensored("gemma-4-31b", "dubu-stack/gemma-4-31b"));

        let std_row = ModelMatrixRow {
            id: "qwen4-35b-a3b".to_owned(),
            variant: ModelVariant::Standard,
            kind: "generation".to_owned(),
            tiers: vec!["20gb".to_owned(), "28gb".to_owned()],
            size_gib: Some(20.0),
            context: Some(32768),
            fit: "UMA".to_owned(),
            fit_verdict: FitVerdict::FitsInUma,
            est_decode_tok_s: Some(50.0),
            status: "installed".to_owned(),
            installed: true,
            loaded: false,
            recommended: true,
            source: "hub".to_owned(),
            hint: "best fit".to_owned(),
            primary_path: None,
        };
        let unc_row = ModelMatrixRow {
            id: "qwen4-35b-a3b-uncensored".to_owned(),
            variant: ModelVariant::Uncensored,
            fit: "TOO BIG".to_owned(),
            fit_verdict: FitVerdict::DoesNotFit { deficit_gib: 10.0 },
            installed: false,
            status: "hub".to_owned(),
            ..std_row.clone()
        };

        let f_unc = MatrixFilter {
            uncensored: true,
            include_catalog: true,
            ..MatrixFilter::default()
        };
        assert!(!f_unc.matches(&std_row));
        assert!(f_unc.matches(&unc_row));

        let f_fit = MatrixFilter {
            fit_only: true,
            include_catalog: true,
            ..MatrixFilter::default()
        };
        assert!(f_fit.matches(&std_row));
        assert!(!f_fit.matches(&unc_row));

        let f_tier = MatrixFilter {
            tier: Some("28gb".to_owned()),
            include_catalog: true,
            ..MatrixFilter::default()
        };
        assert!(f_tier.matches(&std_row));
    }
}
