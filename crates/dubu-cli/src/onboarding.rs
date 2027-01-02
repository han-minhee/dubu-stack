//! First-run setup is scoped to the selected configuration, including read-only deployments.
use anyhow::Result;
#[cfg(any(feature = "tui", test))]
use anyhow::ensure;
#[cfg(feature = "tui")]
use anyhow::{Context, bail};
#[cfg(feature = "tui")]
use dubu_catalog::catalog::{
    ModelRegistry, ModelSpec, Paths, PullOptions, hub::discover_catalog, pull_model,
    recommend_model, resolve_selected_hub,
};
use dubu_core::core::DubuConfig;
#[cfg(feature = "tui")]
use dubu_core::core::{MemoryBudget, MemoryTopology};
use std::fs;
use std::io::Write;
#[cfg(feature = "tui")]
use std::io::{self, IsTerminal};
use std::path::Path;
#[cfg(feature = "tui")]
use std::path::PathBuf;

pub fn initialized(path: &Path) -> Result<bool> {
    if !path.try_exists()? {
        return Ok(false);
    }
    let patch = DubuConfig::load_toml_patch(path)?;
    if patch.setup_version != Some(1) {
        return Ok(false);
    }
    DubuConfig::load_from_file(path)?;
    Ok(true)
}

pub fn complete(path: &Path) -> Result<()> {
    if initialized(path)? {
        return Ok(());
    }
    DubuConfig::load_from_file(path)?;
    let mut doc = fs::read_to_string(path)?.parse::<toml::Table>()?;
    doc.insert("setup_version".into(), 1.into());
    save(path, &doc)
}

pub(crate) fn save(path: &Path, doc: &toml::Table) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(toml::to_string_pretty(doc)?.as_bytes())?;
    tmp.as_file().sync_all()?;
    DubuConfig::load_from_file(tmp.path())?;
    tmp.persist(path)?;
    Ok(())
}

#[cfg(feature = "tui")]
fn ask(label: &str, default: &str) -> Result<String> {
    print!("  {label} [{default}]  ");
    io::stdout().flush()?;
    let mut line = String::new();
    ensure!(io::stdin().read_line(&mut line)? > 0, "setup cancelled");
    match line.trim() {
        ":q" => bail!("setup cancelled"),
        "" => Ok(default.to_owned()),
        v => Ok(v.to_owned()),
    }
}

#[cfg(any(feature = "tui", test))]
fn validate_backend(name: &str) -> Result<()> {
    use dubu::BackendPreference::*;
    let available = match dubu::BackendPreference::parse(name)? {
        Auto => true,
        Wgpu => cfg!(any(feature = "wgpu", feature = "vulkan", feature = "metal")),
        Vulkan => cfg!(any(feature = "wgpu", feature = "vulkan")) && !cfg!(target_os = "macos"),
        Dx12 => cfg!(all(feature = "wgpu", target_os = "windows")),
        Metal => cfg!(all(
            target_os = "macos",
            any(feature = "wgpu", feature = "metal")
        )),
        MetalNative => cfg!(all(target_os = "macos", feature = "metal-native")),
        Hip => cfg!(feature = "hip"),
        Cuda => cfg!(feature = "cuda"),
        Cpu => cfg!(feature = "cpu"),
    };
    ensure!(
        available,
        "backend {name} unavailable in this build. Choose auto or install a matching binary"
    );
    Ok(())
}

#[cfg(any(feature = "tui", test))]
fn local_model_bytes(path: &Path) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    let size = |file: &Path| {
        file.metadata()
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len())
    };
    if name.ends_with(".dubu") {
        return size(path);
    }
    let stem = name.strip_suffix(".gguf")?;
    if let Some((prefix, total)) = stem.rsplit_once("-of-")
        && total.len() == 5
        && let Ok(count) = total.parse::<usize>()
        && let Some((base, index)) = prefix.rsplit_once('-')
        && index.len() == 5
        && index.bytes().all(|c| c.is_ascii_digit())
    {
        if index != "00001" || !(1..=1024).contains(&count) {
            return None;
        }
        return (1..=count).try_fold(0u64, |n, i| {
            n.checked_add(size(
                &path.with_file_name(format!("{base}-{i:05}-of-{count:05}.gguf")),
            )?)
        });
    }
    size(path)
}

#[cfg(feature = "tui")]
fn wizard(path: &Path) -> Result<DubuConfig> {
    let mut paths = Paths::resolve();
    paths.config_path = path.to_owned();
    let topo = MemoryTopology::detect();
    let budget = MemoryBudget::for_topology(&topo).allocatable_bytes();
    let gib = budget as f64 / 1073741824.0;
    let saved = if path.exists() {
        Some(DubuConfig::load_toml_patch(path)?)
    } else {
        None
    };
    let backend = crate::cmd::info::peek_backend_preference(Some(path), &[], None);
    let (adapter, active, mut cfg) = crate::cmd::setup::probe_stack_best_effort(&backend, &topo);
    if let Some(patch) = saved {
        cfg.merge_partial(patch, None);
    }
    dubu_npu::npu::set_auto_deps_enabled(cfg.runtime.auto_deps);
    if cfg.runtime.auto_deps {
        let auto = dubu_npu::npu::ensure_stack_runtime_deps_auto(cfg.npu.preferred_vendor);
        if let dubu_npu::npu::MemlockAdjustResult::Raised {
            from_bytes,
            to_bytes,
        } = auto.memlock
        {
            let to_s = if to_bytes == u64::MAX {
                "unlimited".to_owned()
            } else {
                format!("{} MiB", to_bytes / (1024 * 1024))
            };
            println!(
                "  Raised soft RLIMIT_MEMLOCK ({} MiB -> {to_s})",
                from_bytes / (1024 * 1024)
            );
        }
        for act in &auto.installed {
            println!(
                "  Installed {}/{} (SHA-256 verified)",
                act.vendor, act.artifact
            );
        }
    }
    let registry = ModelRegistry::load(&paths.registry_path)?;
    let hub = resolve_selected_hub(&paths, None, None)?;
    let snapshot = discover_catalog(&paths, None, &hub);
    let mut entries = snapshot.entries;
    let starter = dubu_catalog::catalog::hub::built_in_starter_entry();
    entries.retain(|e| e.id != starter.id);
    entries.push(starter);
    let docs = dubu_catalog::catalog::load_embedded_model_docs();
    for entry in &mut entries {
        let Some(doc) = docs.get(&entry.id) else {
            continue;
        };
        let Some(variant) = doc
            .default_variant
            .as_ref()
            .and_then(|id| doc.variants.get(id))
        else {
            continue;
        };
        // Use the nearest profiled context at or above the configured size.
        let kv = variant
            .kv_bytes_by_context
            .iter()
            .filter_map(|(n, bytes)| Some((n.parse::<usize>().ok()?, *bytes)))
            .filter(|(n, _)| *n > 0)
            .min_by_key(|(n, _)| (*n < cfg.engine.ctx, n.abs_diff(cfg.engine.ctx)))
            .map_or(0.0, |(n, bytes)| {
                bytes as f64 * (cfg.engine.ctx as f64 / n as f64).max(1.0)
            });
        let resident_table = if cfg.ssd.mode == dubu_core::core::SsdOffloadMode::Off {
            variant.lazy_table_bytes.unwrap_or_default()
        } else {
            0
        };
        if let Some(estimate) = entry.approx_gib.as_mut() {
            *estimate += (kv + resident_table as f64) / 1073741824.0;
        }
    }
    let free = paths.available_model_bytes();
    entries.retain(|e| {
        let bytes = e
            .files
            .iter()
            .try_fold(0u64, |n, f| n.checked_add(f.bytes?));
        !matches!((free,bytes),(Some(avail),Some(need)) if need>avail)
    });
    let rec = recommend_model(gib, &entries);
    let fits = |p: &Path| local_model_bytes(p).is_some_and(|size| size < budget);
    let local = cfg
        .runtime
        .default_model
        .as_deref()
        .filter(|v| {
            fits(Path::new(v))
                || registry
                    .models
                    .get(*v)
                    .is_some_and(|m| m.total_bytes < budget && fits(&m.primary_path))
        })
        .or_else(|| {
            registry
                .models
                .values()
                .filter(|m| m.total_bytes < budget && fits(&m.primary_path))
                .max_by_key(|m| m.installed_at_unix)
                .map(|m| m.id.as_str())
        });
    let recommended = local.unwrap_or(&rec.recommended);
    println!(
        "\n  dubu  /  First-time setup\n\n  {adapter} · {active} · {gib:.1} GiB available\n  Enter accepts default · :s opens dashboard without saving · :q cancels."
    );
    if let Some(old) = &cfg.runtime.default_model {
        println!("  Previous model  {old}");
    }
    if local.is_none() {
        println!("  {}", rec.reason);
        if rec.starter != rec.recommended {
            println!("  Smaller download available: {}", rec.starter);
        }
    }
    println!("  Downloadable models ({})", snapshot.label);
    for entry in entries
        .iter()
        .filter(|e| e.kind == "generation" && !e.files.is_empty())
    {
        let size = entry
            .files
            .iter()
            .try_fold(0u64, |sum, f| sum.checked_add(f.bytes?))
            .map(|n| format!(" · {:.1} GiB download", n as f64 / 1073741824.0))
            .unwrap_or_default();
        println!("    {}{}", entry.id, size);
    }
    let model = ask("Model ID or local GGUF / .dubu file", recommended)?;
    if model == ":s" {
        return Ok(cfg);
    }
    let local = registry
        .resolve_path(&model)
        .unwrap_or_else(|| PathBuf::from(&model));
    let download = !local.exists();
    if download {
        let entry = entries
            .iter()
            .find(|e| e.id == model)
            .context("choose an installed model, catalog ID with sufficient free disk space or existing model file")?;
        ensure!(entry.kind == "generation", "choose a text generation model");
        if let Some(size) = entry.approx_gib {
            ensure!(
                size * 1.10 < gib,
                "model needs more available memory. Try {}",
                rec.starter
            );
        }
        let bytes = entry.files.iter().map(|f| f.bytes).sum::<Option<u64>>();
        if let Some(size) = bytes.map(|n| n as f64 / 1073741824.0) {
            println!("  Download approximately {size:.2} GiB");
        } else {
            println!("  Download size unavailable");
        }
    } else {
        ensure!(
            fits(&local)
                && registry
                    .models
                    .get(&model)
                    .is_none_or(|m| m.total_bytes < budget),
            "choose a GGUF or .dubu file that fits available memory. Convert Safetensors first with dubu quantize"
        );
    }
    let backend = ask("Backend", &cfg.runtime.backend)?;
    validate_backend(&backend)?;
    let port = ask("Local port", &cfg.server.port.to_string())?.parse::<u16>()?;
    ensure!(port != 0, "choose a nonzero port");
    let _port_check = std::net::TcpListener::bind(("127.0.0.1", port))
        .context("local port unavailable. Choose a free port during setup")?;
    let reserve = ask(
        "RAM reserved for other applications (0 to 1)",
        &cfg.engine
            .reserve_ram_fraction
            .map_or_else(|| "auto".into(), |v| v.to_string()),
    )?;
    let mut doc = if path.is_file() {
        fs::read_to_string(path)?.parse::<toml::Table>()?
    } else {
        toml::Table::new()
    };
    let mut put = |section: &str, key: &str, val: toml::Value| -> Result<()> {
        doc.entry(section.to_owned())
            .or_insert_with(|| toml::Value::Table(Default::default()))
            .as_table_mut()
            .context("invalid configuration section")?
            .insert(key.into(), val);
        Ok(())
    };
    if reserve != "auto" {
        let n = reserve.parse::<f64>()?;
        ensure!((0.0..1.0).contains(&n), "invalid RAM fraction");
        put("engine", "reserve_ram_fraction", n.into())?;
    }
    put("runtime", "backend", backend.into())?;
    put("server", "host", "127.0.0.1".into())?;
    put("server", "port", i64::from(port).into())?;
    let action = if download {
        "Download, save and start"
    } else {
        "Save and start"
    };
    let answer = ask(
        &format!("{action} {model} on 127.0.0.1:{port}? (yes/no)"),
        "yes",
    )?;
    ensure!(
        matches!(answer.to_lowercase().as_str(), "y" | "yes"),
        "setup cancelled"
    );
    let selected = if download {
        pull_model(
            &ModelSpec::parse(&model)?,
            &hub,
            &paths,
            &PullOptions::default(),
        )?
        .id
    } else if Path::new(&model).is_file() {
        std::path::absolute(&model)?.to_string_lossy().into_owned()
    } else {
        model
    };
    put("runtime", "default_model", selected.into())?;
    if reserve == "auto"
        && let Some(t) = doc.get_mut("engine").and_then(toml::Value::as_table_mut)
    {
        t.remove("reserve_ram_fraction");
    }
    doc.insert("setup_version".into(), 1.into());
    save(path, &doc)?;
    Ok(DubuConfig::load_from_file(path)?)
}

/// Run interactive first-time setup only when launching the bare TUI in a terminal
/// against an uninitialized config file. CLI subcommands, `--help`, and `--version`
/// work immediately with hardware defaults.
#[cfg(feature = "tui")]
pub async fn first_run_tui(path: &Path) -> Result<Option<(String, Option<String>)>> {
    if initialized(path)? {
        return Ok(None);
    }
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(None);
    }
    let selected = path.to_owned();
    let cfg = tokio::task::spawn_blocking(move || wizard(&selected)).await??;
    if !initialized(path)? {
        return Ok(None);
    }
    let model = cfg.runtime.default_model.context("missing model")?;
    Ok(Some((model, None)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_model_needs_all_shards_and_counts_total_bytes() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let first = tmp.path().join("a-00001-of-00002.gguf");
        let second = tmp.path().join("a-00002-of-00002.gguf");
        fs::write(&first, b"123")?;
        assert_eq!(local_model_bytes(&first), None);
        fs::write(&second, b"45")?;
        assert_eq!(local_model_bytes(&first), Some(5));
        assert_eq!(local_model_bytes(&second), None);
        Ok(())
    }
    #[test]
    fn reject_unavailable_backends() {
        assert!(validate_backend("auto").is_ok());
        assert!(validate_backend("bogus").is_err());
        assert_eq!(validate_backend("cuda").is_ok(), cfg!(feature = "cuda"));
    }
    #[test]
    fn setup_is_explicit_and_preserves_existing_settings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dubu.toml");
        assert!(!initialized(&path)?);
        fs::write(&path, "[server]\nport = 21007\n")?;
        assert!(!initialized(&path)?);
        complete(&path)?;
        assert!(initialized(&path)?);
        assert_eq!(DubuConfig::load_from_file(&path)?.server.port, 21007);
        fs::write(&path, "setup_version = 1\n[server]\nport = 'bad'\n")?;
        assert!(initialized(&path).is_err());
        Ok(())
    }
}
