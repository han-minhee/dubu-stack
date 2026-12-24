use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde::de::DeserializeOwned;

pub(crate) const SNAPSHOT_PREAMBLE_BYTES: u64 = 16;
const SNAPSHOT_BUF_BYTES: usize = 1024 * 1024;

pub(crate) fn create_snapshot_writer(
    path: &Path,
    magic: &[u8; 8],
    kind: &str,
) -> Result<(BufWriter<File>, u64)> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| format!("failed to create {kind} snapshot {}", path.display()))?;
    let mut writer = BufWriter::with_capacity(SNAPSHOT_BUF_BYTES, file);
    writer.write_all(magic)?;
    writer.write_all(&0u64.to_le_bytes())?;
    Ok((writer, SNAPSHOT_PREAMBLE_BYTES))
}

pub(crate) fn finish_snapshot_writer<H: Serialize>(
    mut writer: BufWriter<File>,
    header_offset: u64,
    header: &H,
) -> Result<()> {
    let json = serde_json::to_vec(header)?;
    writer.write_all(&json)?;
    writer.flush()?;

    let mut file = writer
        .into_inner()
        .map_err(|e| anyhow::anyhow!("flush failed: {}", e.error()))?;
    file.seek(SeekFrom::Start(8))?;
    file.write_all(&header_offset.to_le_bytes())?;
    file.flush()?;
    Ok(())
}

pub(crate) fn open_snapshot_reader<H: DeserializeOwned>(
    path: &Path,
    magic: &[u8; 8],
    expected_version: u32,
    kind: &str,
    version_of: impl FnOnce(&H) -> u32,
) -> Result<(BufReader<File>, H)> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {kind} snapshot {}", path.display()))?;
    let mut preamble = [0u8; 16];
    file.read_exact(&mut preamble)?;
    if &preamble[0..8] != magic {
        let magic_str = std::str::from_utf8(magic).unwrap_or("?");
        bail!(
            "invalid {kind} snapshot magic in {} (expected {magic_str})",
            path.display()
        );
    }
    let header_offset = u64::from_le_bytes(preamble[8..16].try_into().unwrap());
    let file_len = file.metadata()?.len();
    if header_offset < SNAPSHOT_PREAMBLE_BYTES || header_offset >= file_len {
        bail!("corrupt {kind} snapshot header offset {header_offset} (file_len={file_len})");
    }
    file.seek(SeekFrom::Start(header_offset))?;
    let mut header_bytes = vec![0u8; (file_len - header_offset) as usize];
    file.read_exact(&mut header_bytes)?;
    let header: H = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("failed to parse {kind} snapshot header"))?;
    let version = version_of(&header);
    if version != expected_version {
        bail!("unsupported {kind} snapshot version {version} (expected {expected_version})");
    }
    file.seek(SeekFrom::Start(SNAPSHOT_PREAMBLE_BYTES))?;
    Ok((BufReader::with_capacity(SNAPSHOT_BUF_BYTES, file), header))
}
