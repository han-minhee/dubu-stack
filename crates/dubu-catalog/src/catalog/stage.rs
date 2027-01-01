use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, header, redirect};
use sha2::{Digest, Sha256};

use crate::catalog::profile::{
    Artifact, GIB, Kind, MAX_MANIFEST, Manifest, Model, inspect_model, valid_repo,
};

pub struct Hub<'a> {
    pub repo: &'a str,
    pub revision: &'a str,
    pub token: &'a str,
}

impl Hub<'_> {
    fn fetch(&self, path: &str, offset: u64) -> Result<Response> {
        ensure!(
            valid_repo(self.repo, self.revision),
            "invalid Hub repo or immutable revision"
        );
        let client = Client::builder()
            .https_only(true)
            .redirect(redirect::Policy::none())
            .connect_timeout(Duration::from_secs(60))
            .timeout(Duration::from_secs(60))
            .build()?;
        let mut url = Url::parse("https://huggingface.co")?;
        url.path_segments_mut()
            .map_err(|()| anyhow::anyhow!("invalid Hub URL"))?
            .extend(self.repo.split('/'))
            .push("resolve")
            .push(self.revision)
            .extend(path.split('/'));
        let mut send_token = true;
        for _ in 0..10 {
            let mut request = client
                .get(url.clone())
                .header(header::ACCEPT_ENCODING, "identity");
            if offset > 0 {
                request = request.header(header::RANGE, format!("bytes={offset}-"));
            }
            if send_token && !self.token.is_empty() {
                request = request.bearer_auth(self.token);
            }
            let response = request.send().map_err(reqwest::Error::without_url)?;
            if response.status().is_redirection() {
                url = url
                    .join(
                        header_value(&response, header::LOCATION)?
                            .context("missing Hub redirect location")?,
                    )
                    .map_err(|_| anyhow::anyhow!("invalid Hub redirect"))?;
                ensure!(
                    url.scheme() == "https"
                        && url.username().is_empty()
                        && url.password().is_none(),
                    "artifact redirect must use HTTPS without URL credentials"
                );
                send_token &= url.host_str() == Some("huggingface.co")
                    && url.port_or_known_default() == Some(443);
                continue;
            }
            ensure!(
                matches!(
                    response.status(),
                    StatusCode::OK | StatusCode::PARTIAL_CONTENT
                ),
                "Hugging Face returned HTTP {} for {}/{path}",
                response.status(),
                self.repo
            );
            return Ok(response);
        }
        bail!("too many Hub redirects")
    }

    pub fn manifest_for_size_budget(
        &self,
        nodes: usize,
        per_node_limit_gib: u64,
        profile: Option<&str>,
        path: Option<&Path>,
        candidate: bool,
        offline: bool,
    ) -> Result<Manifest> {
        let file_name = match profile.filter(|s| !s.is_empty()) {
            Some(name) => {
                ensure!(
                    name.len() <= 80
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                        && !name.starts_with('-')
                        && !name.ends_with('-'),
                    "invalid profile name `{name}`"
                );
                format!("{name}.json")
            }
            None => format!(
                "{}.json",
                dubu_core::core::select_size_profile_name(nodes, per_node_limit_gib)
            ),
        };
        let reader: Box<dyn Read> = match path {
            Some(path) if path.is_dir() => {
                Box::new(File::open(path.join(&file_name)).with_context(|| {
                    format!("open local manifest {file_name} for {nodes} nodes")
                })?)
            }
            Some(path) => Box::new(File::open(path).context("open local manifest")?),
            None => {
                ensure!(!offline, "offline mode requires DUBU_MANIFEST_FILE");
                let response = self.fetch(&format!("configs/{file_name}"), 0)?;
                ensure!(
                    response.status() == StatusCode::OK,
                    "invalid Hub manifest response"
                );
                Box::new(response)
            }
        };
        let mut raw = Vec::new();
        reader
            .take((MAX_MANIFEST + 1) as u64)
            .read_to_end(&mut raw)?;
        Manifest::parse(&raw, nodes, candidate)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    Buffered,
    Direct,
}

pub struct StagedModel {
    pub first: PathBuf,
    pub kv_bytes: u64,
}

impl StagedModel {
    pub fn runtime_model(&self, root: &Path, model: &Model) -> Result<PathBuf> {
        let category = match model.kind {
            Kind::Generation => "chat",
            Kind::Embedding => "embeddings",
        };
        let source = self
            .first
            .parent()
            .context("missing staged model directory")?;
        let model_dir = root.join("models").join(category).join(&model.id);
        fs::create_dir_all(&model_dir)?;
        for artifact in &model.files {
            let link = model_dir.join(artifact.name());
            let target = source.join(artifact.name());
            match fs::read_link(&link) {
                Ok(existing) => ensure!(
                    existing == target,
                    "stale runtime model link {}",
                    link.display()
                ),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    std::os::unix::fs::symlink(target, &link)?;
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(model_dir.join(model.files[0].name()))
    }
}

fn open_read(path: &Path, direct: bool) -> io::Result<File> {
    let flags = libc::O_NOFOLLOW | libc::O_NONBLOCK | if direct { libc::O_DIRECT } else { 0 };
    OpenOptions::new().read(true).custom_flags(flags).open(path)
}

fn same_file(left: &Metadata, right: &Metadata) -> bool {
    left.dev() == right.dev() && left.ino() == right.ino()
}

fn unchanged(left: &Metadata, right: &Metadata) -> bool {
    same_file(left, right)
        && left.len() == right.len()
        && left.ctime() == right.ctime()
        && left.ctime_nsec() == right.ctime_nsec()
}

fn verify(
    path: &Path,
    artifact: &Artifact,
    mode: VerifyMode,
    expected: Option<&Metadata>,
) -> Result<bool> {
    let mut file = open_read(path, mode == VerifyMode::Direct)
        .with_context(|| format!("open {} for cache verification", artifact.name()))?;
    let before = file.metadata()?;
    ensure!(
        before.is_file()
            && before.len() == artifact.bytes
            && expected.is_none_or(|m| unchanged(m, &before)),
        "{}: cache file changed or has wrong size",
        artifact.name()
    );
    let mut digest = Sha256::new();
    if mode == VerifyMode::Direct {
        const BLOCK: usize = 4 * 1024 * 1024;
        const ALIGN: usize = 4096;
        let mut storage = vec![0; BLOCK + ALIGN];
        let prefix = storage.as_ptr().align_offset(ALIGN);
        let buffer = &mut storage[prefix..prefix + BLOCK];
        for offset in (0..before.len()).step_by(BLOCK) {
            let count = file
                .read_at(buffer, offset)
                .context("direct cache verification read")?;
            ensure!(
                count as u64 == (before.len() - offset).min(BLOCK as u64),
                "short direct verification read"
            );
            digest.update(&buffer[..count]);
        }
    } else {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            digest.update(&buf[..n]);
        }
    }
    ensure!(
        unchanged(&before, &file.metadata()?) && unchanged(&before, &fs::symlink_metadata(path)?),
        "{}: cache file changed during verification",
        artifact.name()
    );
    Ok(hex::encode(digest.finalize()) == artifact.sha256)
}

fn header_value(response: &Response, name: header::HeaderName) -> Result<Option<&str>> {
    let mut values = response.headers().get_all(name).iter();
    let first = values
        .next()
        .map(|value| value.to_str().map(str::trim))
        .transpose()?;
    ensure!(
        values.next().is_none(),
        "duplicate artifact response header"
    );
    Ok(first)
}

fn download(mut response: Response, file: &mut File, offset: u64, size: u64) -> Result<()> {
    ensure!(
        header_value(&response, header::CONTENT_ENCODING)?
            .is_none_or(|value| value.eq_ignore_ascii_case("identity")),
        "encoded artifact response"
    );
    let range = header_value(&response, header::CONTENT_RANGE)?;
    let start = if response.status() == StatusCode::OK {
        ensure!(
            range.is_none(),
            "unexpected Content-Range for full artifact"
        );
        0
    } else {
        ensure!(size > 0 && offset < size, "invalid locked artifact range");
        let end = size
            .checked_sub(1)
            .context("invalid locked artifact range")?;
        ensure!(
            offset > 0 && range == Some(format!("bytes {offset}-{end}/{size}").as_str()),
            "invalid artifact Content-Range"
        );
        offset
    };
    let remaining = size
        .checked_sub(start)
        .context("invalid locked artifact range")?;
    if let Some(length) = header_value(&response, header::CONTENT_LENGTH)? {
        ensure!(
            !length.is_empty()
                && length.bytes().all(|byte| byte.is_ascii_digit())
                && length.parse::<u64>()? == remaining,
            "artifact Content-Length does not match locked range"
        );
    }
    file.seek(SeekFrom::Start(start))?;
    if start == 0 {
        file.set_len(0)?;
    }
    let result = (|| {
        let bytes = io::copy(&mut (&mut response).take(remaining), file)
            .map_err(|_| anyhow::anyhow!("artifact transfer was interrupted"))?;
        ensure!(bytes == remaining, "truncated artifact download");
        if response.read(&mut [0])? != 0 {
            file.set_len(start)?;
            bail!("download exceeded locked size");
        }
        Ok(())
    })();
    file.sync_all()?;
    result
}

fn free_bytes(path: &Path) -> Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: statvfs writes into the output pointer on success; path is a C string.
    ensure!(
        unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } == 0,
        "{}",
        io::Error::last_os_error()
    );
    // SAFETY: successful statvfs initialized the output.
    let stat = unsafe { stat.assume_init() };
    stat.f_bavail
        .checked_mul(stat.f_frsize)
        .context("filesystem free-space calculation overflow")
}

fn stage_blob(
    blob: &Path,
    artifact: &Artifact,
    hub: &Hub<'_>,
    offline: bool,
    mode: VerifyMode,
) -> Result<()> {
    match fs::symlink_metadata(blob) {
        Ok(_) => {
            ensure!(
                verify(blob, artifact, mode, None)?,
                "cached artifact failed integrity"
            );
            return Ok(());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let partial = blob.with_extension("part");
    let previous = match fs::symlink_metadata(&partial) {
        Ok(metadata) => {
            ensure!(
                metadata.is_file() && metadata.nlink() == 1,
                "invalid partial artifact"
            );
            if metadata.len() > artifact.bytes {
                ensure!(!offline, "missing offline artifact");
                fs::remove_file(&partial)?;
                None
            } else {
                Some(metadata)
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let offset = previous.as_ref().map_or(0, Metadata::len);
    if offset < artifact.bytes {
        ensure!(!offline, "missing offline artifact");
        let needed = artifact
            .bytes
            .checked_sub(offset)
            .context("invalid locked artifact range")?;
        ensure!(
            free_bytes(blob.parent().context("cache path has no parent")?)?
                .saturating_sub(20 * GIB)
                >= needed,
            "insufficient model cache disk space"
        );
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(previous.is_none())
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&partial)?;
    let current = file.metadata()?;
    ensure!(
        current.is_file()
            && current.nlink() == 1
            && current.len() == offset
            && previous
                .as_ref()
                .is_none_or(|prior| unchanged(prior, &current)),
        "partial artifact changed"
    );
    if offset < artifact.bytes {
        let source = Hub {
            repo: artifact.repo.as_deref().unwrap_or(hub.repo),
            revision: artifact.revision.as_deref().unwrap_or(hub.revision),
            token: hub.token,
        };
        let response = source.fetch(
            artifact.source_path.as_deref().unwrap_or(&artifact.path),
            offset,
        )?;
        download(response, &mut file, offset, artifact.bytes)?;
    }
    let finished = file.metadata()?;
    if !verify(&partial, artifact, mode, Some(&finished))? {
        fs::remove_file(&partial)?;
        bail!("download hash mismatch");
    }
    file.sync_all()?;
    ensure!(
        unchanged(&finished, &fs::symlink_metadata(&partial)?),
        "partial artifact changed during staging"
    );
    fs::rename(&partial, blob)?;
    File::open(blob.parent().context("cache path has no parent")?)?.sync_all()?;
    Ok(())
}

pub fn stage(
    manifest: &Manifest,
    root: &Path,
    hub: &Hub<'_>,
    offline: bool,
    mode: VerifyMode,
) -> Result<Vec<StagedModel>> {
    fs::create_dir_all(root)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(root.join(".lock"))?;
    ensure!(lock.metadata()?.is_file(), "invalid cache lock");
    lock.lock()?;
    let digest = hex::encode(Sha256::digest(serde_json::to_vec(&manifest.models)?));
    let release = root.join("releases").join(digest);
    manifest
        .models
        .iter()
        .map(|model| {
            let directory = release.join(&model.id);
            fs::create_dir_all(&directory)?;
            for artifact in &model.files {
                let blob = root.join(&artifact.sha256);
                stage_blob(&blob, artifact, hub, offline, mode)
                    .with_context(|| artifact.name().to_owned())?;
                let link = directory.join(artifact.name());
                match fs::symlink_metadata(&link) {
                    Ok(existing) => ensure!(
                        existing.is_file() && same_file(&existing, &fs::symlink_metadata(&blob)?),
                        "stale staged artifact {}",
                        artifact.name()
                    ),
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        fs::hard_link(&blob, &link)?
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            let kv_bytes = inspect_model(model, &directory)?;
            ensure!(
                model.kv_bytes == Some(kv_bytes)
                    || (manifest.status == "candidate" && model.kv_bytes.is_none()),
                "{}: catalog KV byte count differs from GGUF",
                model.id
            );
            Ok(StagedModel {
                first: directory.join(model.files[0].name()).canonicalize()?,
                kv_bytes,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn offline_catalog_selects_the_configured_tier() -> Result<()> {
        let configs = tempfile::tempdir()?;
        let one = configs.path().join("100gb.json");
        let two = configs.path().join("200gb-2node.json");
        let twenty = configs.path().join("20gb.json");
        fs::write(
            &one,
            include_bytes!("../../../../catalog/profiles/100gb.json"),
        )?;
        fs::write(
            &two,
            include_bytes!("../../../../catalog/profiles/200gb-2node.json"),
        )?;
        fs::write(
            &twenty,
            include_bytes!("../../../../catalog/profiles/20gb.json"),
        )?;
        let hub = Hub {
            repo: "",
            revision: "",
            token: "",
        };
        assert_eq!(
            hub.manifest_for_size_budget(1, 100, None, Some(configs.path()), true, true)?
                .nodes,
            1
        );
        assert_eq!(
            hub.manifest_for_size_budget(2, 100, None, Some(configs.path()), true, true)?
                .nodes,
            2
        );
        assert_eq!(
            hub.manifest_for_size_budget(1, 100, Some("20gb"), Some(configs.path()), true, true)?
                .profile
                .as_deref(),
            Some("20gb")
        );
        assert_eq!(
            hub.manifest_for_size_budget(1, 22, None, Some(configs.path()), true, true)?
                .profile
                .as_deref(),
            Some("20gb")
        );
        assert_eq!(
            hub.manifest_for_size_budget(1, 100, None, Some(&one), true, true)?
                .nodes,
            1
        );
        assert!(
            hub.manifest_for_size_budget(2, 100, None, Some(&one), true, true)
                .is_err()
        );
        assert!(
            hub.manifest_for_size_budget(4, 100, None, Some(configs.path()), true, true)
                .is_err()
        );
        Ok(())
    }

    fn fetch_fixture(status_and_body: &'static [u8]) -> Result<Response> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        std::thread::spawn(move || {
            if let Ok((mut client, _)) = listener.accept() {
                let _ = client.set_read_timeout(Some(Duration::from_secs(3)));
                let mut request = std::io::BufReader::new(&mut client);
                loop {
                    let mut line = String::new();
                    use std::io::BufRead;
                    if request.read_line(&mut line).unwrap_or_default() == 0 || line == "\r\n" {
                        break;
                    }
                }
                let _ = client.write_all(status_and_body);
            }
        });
        Ok(Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(3))
            .build()?
            .get(format!("http://{address}/weights"))
            .send()?)
    }

    #[test]
    fn transfer_resumes_only_the_locked_range() -> Result<()> {
        let mut partial = tempfile::tempfile()?;
        partial.write_all(b"old")?;
        let bad = fetch_fixture(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 2-5/6\r\nContent-Length: 3\r\n\r\nnew")?;
        assert!(download(bad, &mut partial, 3, 6).is_err());
        assert_eq!(partial.metadata()?.len(), 3);
        let good = fetch_fixture(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-5/6\r\nContent-Length: 3\r\n\r\nnew")?;
        download(good, &mut partial, 3, 6)?;
        partial.rewind()?;
        let mut actual = Vec::new();
        partial.read_to_end(&mut actual)?;
        assert_eq!(actual, b"oldnew");
        Ok(())
    }
}
