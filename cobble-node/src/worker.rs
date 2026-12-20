//! The worker service: hosts one pipeline stage per QUIC stream and answers
//! `Backend` calls over the wire.
//!
//! Threading: backend calls are hard CPU work (GEMMs), so they never run on a
//! tokio worker thread. Each call moves the `Box<dyn Backend>` into
//! `spawn_blocking` and moves it back out — the backend is `Send` but not
//! `Sync`, and this hands it to exactly one thread at a time without a mutex.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cobble_core::{Backend, ModelConfig, StageAssignment, TensorData};
use cobble_net::{Listener, ModelSource, NodeProfile, Request, Response, PROTOCOL_VERSION};
use tokio::io::AsyncWriteExt as _;

use crate::auth::TokenRegistry;
use crate::cache::ShardCache;
use crate::{make_backend, profile, NodeError, MAX_SHARD_BYTES, SHARD_CHUNK};

/// Builds a local backend from its wire identifier. Injectable so a mobile
/// build can refuse anything but `cpu`, and so tests can serve a stub stage
/// without a 400 MB model on disk.
pub type BackendFactory =
    Arc<dyn Fn(&str) -> Result<Box<dyn Backend>, NodeError> + Send + Sync + 'static>;

/// Identity this worker presents to a coordinator.
#[derive(Clone)]
pub struct WorkerConfig {
    /// Cluster the worker believes it belongs to; a mismatched `Hello` is refused.
    pub cluster: String,
    pub node_id: String,
    pub node_name: String,
    pub backend_factory: BackendFactory,
    /// Where shards sent by a coordinator are kept between sessions.
    pub cache: ShardCache,
    /// Join tokens and issued node keys. A fresh registry has neither, so a
    /// worker refuses every peer until a token is minted for a QR code.
    pub auth: Arc<Mutex<TokenRegistry>>,
}

impl WorkerConfig {
    pub fn new(cluster: impl Into<String>) -> Self {
        let node_name = profile::default_node_name();
        Self {
            cluster: cluster.into(),
            node_id: node_name.clone(),
            node_name,
            backend_factory: Arc::new(make_backend),
            cache: ShardCache::default_location(),
            auth: Arc::new(Mutex::new(TokenRegistry::ephemeral())),
        }
    }

    /// Supply the credential registry. Without this a worker accepts nobody.
    pub fn with_auth(mut self, registry: TokenRegistry) -> Self {
        self.auth = Arc::new(Mutex::new(registry));
        self
    }

    /// Override how backends are built.
    pub fn with_backend_factory(mut self, factory: BackendFactory) -> Self {
        self.backend_factory = factory;
        self
    }

    /// Override where shards are cached. Mobile hosts must do this: only the
    /// platform layer knows the app's sandboxed cache directory.
    pub fn with_cache(mut self, cache: ShardCache) -> Self {
        self.cache = cache;
        self
    }
}

impl std::fmt::Debug for WorkerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerConfig")
            .field("cluster", &self.cluster)
            .field("node_id", &self.node_id)
            .field("node_name", &self.node_name)
            .finish_non_exhaustive()
    }
}

/// Accept coordinators until the listener is closed.
pub async fn serve(listener: Arc<Listener>, config: WorkerConfig) -> Result<(), NodeError> {
    loop {
        match listener.accept().await {
            Ok(conn) => {
                let config = config.clone();
                tokio::spawn(async move {
                    if let Err(e) = serve_connection(conn, config).await {
                        // A coordinator going away mid-session is routine, not
                        // a worker fault: log and keep listening.
                        eprintln!("cobble-node: connection ended: {e}");
                    }
                });
            }
            Err(cobble_net::TransportError::Closed) => return Ok(()),
            Err(e) => return Err(e.into()),
        }
    }
}

/// One coordinator. Each bidirectional stream it opens is an independent stage
/// with its own backend and KV cache, so a single connection can host several
/// spans of the same model.
pub async fn serve_connection(
    conn: cobble_net::Connection,
    config: WorkerConfig,
) -> Result<(), NodeError> {
    loop {
        let channel = match conn.accept_channel().await {
            Ok(c) => c,
            // The coordinator closed the connection: normal shutdown.
            Err(cobble_net::TransportError::Connection(_)) => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        let config = config.clone();
        tokio::spawn(async move {
            if let Err(e) = serve_stage(channel, config).await {
                eprintln!("cobble-node: stage ended: {e}");
            }
        });
    }
}

/// Serve one stage until its stream closes.
async fn serve_stage(
    mut channel: cobble_net::transport::Channel,
    config: WorkerConfig,
) -> Result<(), NodeError> {
    let mut stage: Option<Box<dyn Backend>> = None;
    loop {
        let (request, tensor) = match channel.recv::<Request>().await {
            Ok(v) => v,
            // Clean end-of-stream, or the peer vanished: either way we are done.
            Err(cobble_net::TransportError::Read(_))
            | Err(cobble_net::TransportError::Connection(_)) => return Ok(()),
            Err(e) => return Err(e.into()),
        };

        // Shard upload is handled here rather than in `handle`, because it must
        // read the raw payload that follows the frame off this very stream.
        if let Request::PutShard { id, bytes } = &request {
            let result = receive_shard(&mut channel, id, *bytes, &config.cache).await;
            let response = match result {
                Ok(()) => Response::Ok,
                Err(e) => {
                    config.cache.discard_partial(id);
                    Response::Err {
                        message: e.to_string(),
                    }
                }
            };
            channel.send(&response, None).await?;
            continue;
        }

        // A failing request answers with `Err` and keeps the stage alive, so a
        // coordinator can report the problem instead of seeing a dead node.
        match handle(request, tensor, &mut stage, &config).await {
            Ok((response, tensor)) => channel.send(&response, tensor.as_ref()).await?,
            Err(e) => {
                channel
                    .send(
                        &Response::Err {
                            message: e.to_string(),
                        },
                        None,
                    )
                    .await?
            }
        }
    }
}

async fn handle(
    request: Request,
    tensor: Option<TensorData>,
    stage: &mut Option<Box<dyn Backend>>,
    config: &WorkerConfig,
) -> Result<(Response, Option<TensorData>), NodeError> {
    match request {
        Request::Hello {
            protocol,
            cluster,
            credential,
        } => {
            if protocol != PROTOCOL_VERSION {
                return Err(NodeError::ProtocolMismatch {
                    ours: PROTOCOL_VERSION,
                    theirs: protocol,
                });
            }
            if cluster != config.cluster {
                return Err(NodeError::WrongCluster {
                    ours: config.cluster.clone(),
                    theirs: cluster,
                });
            }
            // Scoped so the guard is released before the response is built;
            // the registry is only ever held across synchronous work.
            let issued_key = {
                let mut registry = config.auth.lock().expect("auth registry poisoned");
                registry.redeem(&credential)?
            };
            Ok((
                Response::Hello {
                    protocol: PROTOCOL_VERSION,
                    node_id: config.node_id.clone(),
                    profile: current_profile(config),
                    issued_key,
                },
                None,
            ))
        }

        Request::Load {
            model,
            config: model_config,
            assignment,
            backend,
        } => {
            let path = resolve_model(model, &config.cache)?;
            let cfg: ModelConfig = model_config.into();
            let assignment: StageAssignment = assignment.into();
            let mut new_stage = (config.backend_factory)(&backend)?;
            // Loading dequantizes and reshapes hundreds of MB: strictly blocking.
            let (new_stage, result) = tokio::task::spawn_blocking(move || {
                let r = new_stage.load(&path, &cfg, &assignment);
                (new_stage, r)
            })
            .await?;
            result?;
            *stage = Some(new_stage);
            Ok((Response::Ok, None))
        }

        Request::Forward { positions } => {
            let hidden = tensor.ok_or(NodeError::MissingTensor("Forward"))?;
            let positions = positions.into();
            let out = on_stage(stage, move |b| b.forward(hidden, positions)).await?;
            Ok((Response::Tensor, Some(out)))
        }

        Request::Embed { tokens } => {
            let out = on_stage(stage, move |b| b.embed(&tokens)).await?;
            Ok((Response::Tensor, Some(out)))
        }

        Request::LmHead => {
            let hidden = tensor.ok_or(NodeError::MissingTensor("LmHead"))?;
            let out = on_stage(stage, move |b| b.lm_head(hidden)).await?;
            Ok((Response::Tensor, Some(out)))
        }

        Request::Reset => {
            on_stage(stage, |b| b.reset()).await?;
            Ok((Response::Ok, None))
        }

        Request::HasShard { id } => Ok((
            Response::ShardStatus {
                present: config.cache.contains(&id),
            },
            None,
        )),

        // Handled in `serve_stage`, which owns the stream the payload follows on.
        Request::PutShard { .. } => Err(NodeError::MissingTensor("PutShard")),

        Request::Ping => Ok((Response::Ok, None)),
    }
}

/// Read `bytes` of raw shard payload off `channel` into the cache.
///
/// Written to a `.part` file and renamed only on success, so an interrupted
/// transfer can never be mistaken for a complete shard.
async fn receive_shard(
    channel: &mut cobble_net::transport::Channel,
    id: &str,
    bytes: u64,
    cache: &ShardCache,
) -> Result<(), NodeError> {
    if bytes > MAX_SHARD_BYTES {
        return Err(NodeError::ShardTooLarge(bytes));
    }
    cache.ensure_dir()?;
    let partial = cache.partial_path(id);
    let mut file = tokio::fs::File::create(&partial).await?;

    let mut buf = vec![0u8; SHARD_CHUNK];
    let mut left = bytes;
    while left > 0 {
        let n = (left as usize).min(buf.len());
        channel.read_bytes(&mut buf[..n]).await?;
        file.write_all(&buf[..n]).await?;
        left -= n as u64;
    }
    // Flush before the rename: otherwise the shard can appear complete while
    // its tail is still in the page cache and a crash would leave it truncated.
    file.flush().await?;
    file.sync_all().await?;
    drop(file);
    cache.commit(id)?;
    Ok(())
}

/// Run a blocking backend call, lending the backend to a blocking thread and
/// taking it back afterwards.
async fn on_stage<F, T>(stage: &mut Option<Box<dyn Backend>>, f: F) -> Result<T, NodeError>
where
    F: FnOnce(&mut Box<dyn Backend>) -> Result<T, cobble_core::BackendError> + Send + 'static,
    T: Send + 'static,
{
    let mut backend = stage.take().ok_or(NodeError::NoStageLoaded)?;
    let (backend, result) = tokio::task::spawn_blocking(move || {
        let r = f(&mut backend);
        (backend, r)
    })
    .await?;
    // Restored even on error: a failed forward does not invalidate the stage.
    *stage = Some(backend);
    Ok(result?)
}

fn resolve_model(model: ModelSource, cache: &ShardCache) -> Result<PathBuf, NodeError> {
    match model {
        ModelSource::LocalPath(p) => Ok(PathBuf::from(p)),
        ModelSource::Shard { id, .. } => {
            if cache.contains(&id) {
                Ok(cache.path(&id))
            } else {
                Err(NodeError::ShardUnavailable(id))
            }
        }
    }
}

fn current_profile(config: &WorkerConfig) -> NodeProfile {
    profile::collect(config.node_name.clone())
}
