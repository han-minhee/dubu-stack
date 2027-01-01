//! Content-addressed persistent NVMe KV cache manifest, CRC32 integrity checks,
//! model/config fingerprinting, and recurrent checkpoint serialization.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv::{EvictionClass, KvCacheConfig, KvError, RecurrentStateSnapshot, Result};
use dubu_kernels::kernels::{Device, sampling};

pub const KV_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const KV_MANIFEST_FILENAME: &str = "dubu-kv-manifest.json";
pub const KV_STORE_FILENAME: &str = "dubu-kv-store.bin";
pub const KV_RECURRENT_FILENAME: &str = "dubu-kv-recurrent.bin";

const RECURRENT_MAGIC: &[u8; 8] = b"DUBURC01";
static MANIFEST_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn crc32_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let mut crc = i as u32;
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
            *slot = crc;
        }
        table
    })
}

/// Compute IEEE 802.3 CRC32 checksum for persistent KV integrity verification.
pub fn crc32(bytes: &[u8]) -> u32 {
    let table = crc32_table();
    let mut crc = !0u32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ table[idx];
    }
    !crc
}

/// Byte span of an accompanying serialized `RecurrentStateSnapshot` inside `dubu-kv-recurrent.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecurrentCkptRef {
    pub offset: u64,
    pub len: u32,
    pub crc32: u32,
}

/// Single persisted KV block entry indexed by `(lora_scope, block_hash)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvManifestEntry {
    pub lora_scope: u64,
    pub block_hash: u64,
    pub offset: u64,
    pub len: u32,
    pub crc32: u32,
    pub hits: u32,
    #[serde(default)]
    pub eviction_class: EvictionClass,
    #[serde(default)]
    pub parent_hash: Option<u64>,
    #[serde(default)]
    pub recurrent_ckpt: Option<RecurrentCkptRef>,
}

/// Versioned manifest persisted alongside `dubu-kv-store.bin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvManifest {
    pub schema_version: u32,
    pub model_fingerprint: String,
    pub kv_dtype: String,
    pub layer_specs_hash: u64,
    pub block_size: usize,
    pub record_bytes: usize,
    pub slot_bytes: usize,
    pub next_offset: u64,
    #[serde(default)]
    pub daily_bytes_written: u64,
    #[serde(default)]
    pub entries: Vec<KvManifestEntry>,
}

impl KvManifest {
    pub fn empty(
        model_fingerprint: String,
        config: &KvCacheConfig,
        record_bytes: usize,
        slot_bytes: usize,
    ) -> Self {
        Self {
            schema_version: KV_MANIFEST_SCHEMA_VERSION,
            model_fingerprint,
            kv_dtype: config.dtype.name().to_owned(),
            layer_specs_hash: compute_layer_specs_hash(config),
            block_size: config.block_size,
            record_bytes,
            slot_bytes,
            next_offset: 0,
            daily_bytes_written: 0,
            entries: Vec::new(),
        }
    }
}

/// Outcome of loading and validating a persisted KV manifest against the current engine config.
pub struct LoadedManifest {
    pub manifest: KvManifest,
    pub fingerprint_mismatch: bool,
    pub rejected_corrupt: u64,
    pub existed: bool,
}

/// Deterministic SHA-256 hash (truncated to `u64`) of KV geometry & per-layer specs.
pub fn compute_layer_specs_hash(config: &KvCacheConfig) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(config.n_layers.to_le_bytes());
    hasher.update(config.n_kv_heads.to_le_bytes());
    hasher.update(config.head_dim.to_le_bytes());
    hasher.update(config.block_size.to_le_bytes());
    hasher.update(config.dtype.name().as_bytes());
    hasher.update(config.row_pad_bytes.to_le_bytes());
    for spec in &config.layer_specs {
        hasher.update(spec.n_kv_heads.to_le_bytes());
        hasher.update(spec.head_dim.to_le_bytes());
        hasher.update([u8::from(spec.kv_tied_k_v), u8::from(spec.is_recurrent)]);
        hasher.update(spec.shared_source.unwrap_or(usize::MAX).to_le_bytes());
        hasher.update(spec.window_size.to_le_bytes());
        hasher.update(spec.indexer_k_dim.to_le_bytes());
    }
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 >= 8 bytes"))
}

/// Fast model fingerprint built from metadata and file size (avoids hashing multi-GB weights).
pub fn compute_model_fingerprint(
    model_path: &Path,
    arch_tag: &str,
    n_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
) -> String {
    let mut hasher = Sha256::new();
    if let Some(name) = model_path.file_name().and_then(|s| s.to_str()) {
        hasher.update(name.as_bytes());
    }
    if let Ok(meta) = fs::metadata(model_path) {
        hasher.update(meta.len().to_le_bytes());
    }
    hasher.update(arch_tag.as_bytes());
    hasher.update(n_layers.to_le_bytes());
    hasher.update(hidden_size.to_le_bytes());
    hasher.update(vocab_size.to_le_bytes());
    hex::encode(hasher.finalize())
}

pub fn manifest_path(dir: &Path) -> PathBuf {
    dir.join(KV_MANIFEST_FILENAME)
}

pub fn store_path(dir: &Path) -> PathBuf {
    dir.join(KV_STORE_FILENAME)
}

pub fn recurrent_store_path(dir: &Path) -> PathBuf {
    dir.join(KV_RECURRENT_FILENAME)
}

/// Load and validate `dubu-kv-manifest.json` against the expected fingerprint, dtype, geometry,
/// and physical backing file lengths. Corrupt or mismatched entries are discarded safely.
pub fn load_manifest(
    dir: &Path,
    expected_fingerprint: &str,
    config: &KvCacheConfig,
    record_bytes: usize,
    slot_bytes: usize,
    store_file_len: u64,
    recurrent_file_len: u64,
) -> LoadedManifest {
    let path = manifest_path(dir);
    let empty = || {
        KvManifest::empty(
            expected_fingerprint.to_owned(),
            config,
            record_bytes,
            slot_bytes,
        )
    };
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return LoadedManifest {
                manifest: empty(),
                fingerprint_mismatch: false,
                rejected_corrupt: 0,
                existed: false,
            };
        }
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "failed reading KV manifest; starting fresh");
            return LoadedManifest {
                manifest: empty(),
                fingerprint_mismatch: false,
                rejected_corrupt: 1,
                existed: true,
            };
        }
    };
    let mut manifest: KvManifest = match serde_json::from_str(&raw) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "corrupt KV manifest JSON; starting fresh");
            return LoadedManifest {
                manifest: empty(),
                fingerprint_mismatch: false,
                rejected_corrupt: 1,
                existed: true,
            };
        }
    };

    let expected_specs = compute_layer_specs_hash(config);
    let compatible = manifest.schema_version == KV_MANIFEST_SCHEMA_VERSION
        && manifest.model_fingerprint == expected_fingerprint
        && manifest.kv_dtype == config.dtype.name()
        && manifest.layer_specs_hash == expected_specs
        && manifest.block_size == config.block_size
        && manifest.record_bytes == record_bytes
        && manifest.slot_bytes == slot_bytes;
    if !compatible {
        tracing::warn!(
            path = %path.display(),
            found_schema = manifest.schema_version,
            found_dtype = %manifest.kv_dtype,
            expected_dtype = config.dtype.name(),
            "KV manifest mismatch against loaded model/config; ignoring persisted entries"
        );
        return LoadedManifest {
            manifest: empty(),
            fingerprint_mismatch: true,
            rejected_corrupt: 0,
            existed: true,
        };
    }

    let mut rejected = 0u64;
    manifest.entries.retain_mut(|entry| {
        let ok_len = (entry.len as usize) == record_bytes
            && entry
                .offset
                .checked_add(entry.len as u64)
                .is_some_and(|end| end <= store_file_len);
        if !ok_len {
            rejected += 1;
            return false;
        }
        if let Some(rc) = entry.recurrent_ckpt {
            let rc_ok = rc
                .offset
                .checked_add(rc.len as u64)
                .is_some_and(|end| end <= recurrent_file_len);
            if !rc_ok {
                entry.recurrent_ckpt = None;
                rejected += 1;
            }
        }
        true
    });

    LoadedManifest {
        manifest,
        fingerprint_mismatch: false,
        rejected_corrupt: rejected,
        existed: true,
    }
}

/// Atomically persist `manifest` via write-temp + `sync_all` + rename.
pub fn save_manifest_atomic(dir: &Path, manifest: &KvManifest) -> Result<()> {
    fs::create_dir_all(dir)
        .map_err(|e| KvError::SpillIo(format!("create persist dir {}: {e}", dir.display())))?;
    let seq = MANIFEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "{KV_MANIFEST_FILENAME}.tmp.{}.{seq}",
        std::process::id()
    ));
    let dst = manifest_path(dir);
    let bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|e| KvError::SpillIo(format!("serialize KV manifest: {e}")))?;

    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, &dst)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(KvError::SpillIo(format!(
            "atomic KV manifest save {}: {e}",
            dst.display()
        )));
    }
    Ok(())
}

/// Serialize all GPU recurrent state buffers (`conv_states`, `ssm_states`) into a CRC-protected blob.
pub fn serialize_recurrent_snapshot(
    dev: &Device,
    snap: &RecurrentStateSnapshot,
) -> Result<Vec<u8>> {
    let mut conv_keys: Vec<usize> = snap.conv_states.keys().copied().collect();
    conv_keys.sort_unstable();
    let mut ssm_keys: Vec<usize> = snap.ssm_states.keys().copied().collect();
    ssm_keys.sort_unstable();

    let mut out = Vec::new();
    out.extend_from_slice(RECURRENT_MAGIC);
    out.extend_from_slice(&(conv_keys.len() as u32).to_le_bytes());
    for key in conv_keys {
        let buf = &snap.conv_states[&key];
        let mut host = vec![0u8; buf.len * 4];
        dev.read_bytes_into(buf, host.len(), &mut host)
            .map_err(|e| KvError::SpillIo(format!("read conv_state[{key}]: {e}")))?;
        out.extend_from_slice(&(key as u64).to_le_bytes());
        out.extend_from_slice(&(buf.len as u32).to_le_bytes());
        out.extend_from_slice(&host);
    }
    out.extend_from_slice(&(ssm_keys.len() as u32).to_le_bytes());
    for key in ssm_keys {
        let buf = &snap.ssm_states[&key];
        let mut host = vec![0u8; buf.len * 4];
        dev.read_bytes_into(buf, host.len(), &mut host)
            .map_err(|e| KvError::SpillIo(format!("read ssm_state[{key}]: {e}")))?;
        out.extend_from_slice(&(key as u64).to_le_bytes());
        out.extend_from_slice(&(buf.len as u32).to_le_bytes());
        out.extend_from_slice(&host);
    }
    Ok(out)
}

/// Deserialize a `RecurrentStateSnapshot` blob into GPU buffers with strict bounds checks.
pub fn deserialize_recurrent_snapshot(
    dev: &Device,
    bytes: &[u8],
) -> Option<RecurrentStateSnapshot> {
    if bytes.len() < RECURRENT_MAGIC.len() + 8 || &bytes[..8] != RECURRENT_MAGIC {
        return None;
    }
    let mut cursor = 8usize;
    let read_u32 = |c: &mut usize| -> Option<u32> {
        let end = c.checked_add(4)?;
        let s = bytes.get(*c..end)?;
        *c = end;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let read_u64 = |c: &mut usize| -> Option<u64> {
        let end = c.checked_add(8)?;
        let s = bytes.get(*c..end)?;
        *c = end;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    };

    let mut snap = RecurrentStateSnapshot::default();
    let n_conv = read_u32(&mut cursor)?;
    for _ in 0..n_conv {
        let key = usize::try_from(read_u64(&mut cursor)?).ok()?;
        let words = usize::try_from(read_u32(&mut cursor)?).ok()?;
        let byte_len = words.checked_mul(4)?;
        let end = cursor.checked_add(byte_len)?;
        let payload = bytes.get(cursor..end)?;
        cursor = end;
        if words > 0 {
            let gpu = dev.create_u32_from_bytes(payload);
            snap.conv_states.insert(key, gpu);
        } else {
            snap.conv_states.insert(key, dev.empty_u32(1));
        }
    }
    let n_ssm = read_u32(&mut cursor)?;
    for _ in 0..n_ssm {
        let key = usize::try_from(read_u64(&mut cursor)?).ok()?;
        let words = usize::try_from(read_u32(&mut cursor)?).ok()?;
        let byte_len = words.checked_mul(4)?;
        let end = cursor.checked_add(byte_len)?;
        let payload = bytes.get(cursor..end)?;
        cursor = end;
        if words > 0 {
            let gpu = dev.create_u32_from_bytes(payload);
            snap.ssm_states.insert(key, gpu);
        } else {
            snap.ssm_states.insert(key, dev.empty_u32(1));
        }
    }
    if cursor != bytes.len() {
        return None;
    }
    Some(snap)
}

/// Helper to read a GPU KV block into a packed host byte buffer matching `LayerBlockLayout` order.
pub(super) fn read_gpu_kv_block_bytes(
    dev: &Device,
    k_layers: &[dubu_kernels::kernels::GpuBuffer],
    v_layers: &[dubu_kernels::kernels::GpuBuffer],
    indexer_k_layers: &[dubu_kernels::kernels::GpuBuffer],
    layouts: &[super::spill::LayerBlockLayout],
    phys: u32,
    staging_buf: &dubu_kernels::kernels::GpuBuffer,
    host_buf: &mut Vec<u8>,
    record_bytes: usize,
) -> Result<Vec<u8>> {
    let mut dst_off = 0usize;
    for layout in layouts {
        let l = layout.layer_idx;
        let k_off = (phys as usize) * layout.k_words;
        sampling::copy_u32_range(
            dev,
            &k_layers[l],
            staging_buf,
            k_off,
            dst_off,
            layout.k_words,
        );
        dst_off += layout.k_words;
        if layout.has_v {
            let v_off = (phys as usize) * layout.v_words;
            sampling::copy_u32_range(
                dev,
                &v_layers[l],
                staging_buf,
                v_off,
                dst_off,
                layout.v_words,
            );
            dst_off += layout.v_words;
        }
        if layout.ik_words > 0 {
            let ik_off = (phys as usize) * layout.ik_words;
            sampling::copy_u32_range(
                dev,
                &indexer_k_layers[l],
                staging_buf,
                ik_off,
                dst_off,
                layout.ik_words,
            );
            dst_off += layout.ik_words;
        }
    }
    dev.read_bytes_into(staging_buf, record_bytes, host_buf)
        .map_err(|e| KvError::SpillIo(e.to_string()))?;
    Ok(host_buf[..record_bytes].to_vec())
}
