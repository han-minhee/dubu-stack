//! `RemoteBackend`: a pipeline stage that lives on another machine.
//!
//! This is the whole point of `cobble-core`'s design rule that only
//! `TensorData` crosses a `Backend` boundary — `PipelineSession` needs no
//! changes at all to drive a stage over the network.
//!
//! **Threading contract:** `Backend` is a synchronous trait, so every call
//! blocks on the tokio runtime via `Handle::block_on`. That panics if invoked
//! from a runtime worker thread, so the generation loop must run on an ordinary
//! thread (`spawn_blocking`, a `std::thread`, or `main`) while the runtime lives
//! elsewhere. [`RemoteBackend::connect`] checks this up front and returns
//! [`NodeError::CalledFromRuntime`] rather than panicking later mid-decode.

use std::net::SocketAddr;
use std::time::Duration;

use cobble_core::{Backend, BackendError, ModelConfig, Positions, StageAssignment, TensorData};
use cobble_net::transport::Channel;
use cobble_net::{
    Connection, Credential, ModelSource, NodeProfile, Request, Response, WireModelConfig,
    PROTOCOL_VERSION,
};
use tokio::io::AsyncReadExt as _;
use tokio::runtime::Handle;

use crate::auth::KeyStore;
use crate::cache::ShardCache;
use crate::{shard, NodeError, SHARD_CHUNK};

pub struct RemoteBackend {
    handle: Handle,
    connection: Connection,
    channel: Channel,
    name: String,
    /// Which backend the remote node should instantiate for this stage.
    backend_kind: String,
    node_id: String,
    profile: NodeProfile,
    /// Set by [`RemoteBackend::ship_weights`]. When `None`, `load` addresses the
    /// model by path and the node is assumed to have it already.
    source: Option<ModelSource>,
    /// Present when this connection redeemed a join token.
    issued_key: Option<String>,
}

/// Progress of getting a stage's weights onto a node, for a UI to display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardProgress {
    /// The node already had this shard; nothing to send.
    AlreadyPresent,
    /// Building the sub-GGUF locally.
    Carving,
    Sending {
        sent: u64,
        total: u64,
    },
    Done {
        total: u64,
    },
}

impl RemoteBackend {
    /// Dial a worker that is listening (fixed machines: `cobble serve`), then
    /// claim one stage stream on it.
    ///
    /// `handle` must belong to a runtime running on *other* threads; see the
    /// module's threading contract.
    pub fn connect(
        handle: &Handle,
        addr: SocketAddr,
        fingerprint: [u8; 32],
        cluster: &str,
        backend_kind: &str,
        credential: Credential,
    ) -> Result<Self, NodeError> {
        if Handle::try_current().is_ok() {
            return Err(NodeError::CalledFromRuntime);
        }
        let connection = handle.block_on(Connection::connect(addr, fingerprint))?;
        Self::attach(handle, connection, cluster, backend_kind, credential)
    }

    /// Dial using a remembered node key when one exists, falling back to the
    /// ticket's single-use join token for a first pairing. Any key the node
    /// issues is written back to `keys`, so the token is spent exactly once.
    pub fn connect_with_ticket(
        handle: &Handle,
        ticket: &cobble_net::JoinTicket,
        backend_kind: &str,
        keys: &KeyStore,
    ) -> Result<Self, NodeError> {
        let addr: SocketAddr = format!("{}:{}", ticket.host, ticket.port)
            .parse()
            .map_err(|_| NodeError::BadAddress(format!("{}:{}", ticket.host, ticket.port)))?;
        let credential = match keys.key_for(&ticket.fingerprint) {
            Some(key) => Credential::NodeKey(key),
            None => Credential::JoinToken(ticket.token.clone()),
        };
        let remote = Self::connect(
            handle,
            addr,
            ticket.fingerprint,
            &ticket.cluster,
            backend_kind,
            credential,
        )?;
        if let Some(key) = remote.issued_key() {
            keys.remember(&ticket.fingerprint, key)?;
        }
        Ok(remote)
    }

    /// Claim a stage stream on an existing connection, whichever side dialed.
    ///
    /// QUIC is symmetric once connected: only the direction of the initial
    /// handshake differs. A phone that scanned a QR code dials *in* to the
    /// coordinator, and the coordinator opens stage streams back down that same
    /// connection — so the mobile join path is this call, not [`connect`].
    ///
    /// [`connect`]: Self::connect
    pub fn attach(
        handle: &Handle,
        connection: Connection,
        cluster: &str,
        backend_kind: &str,
        credential: Credential,
    ) -> Result<Self, NodeError> {
        if Handle::try_current().is_ok() {
            return Err(NodeError::CalledFromRuntime);
        }
        let (connection, channel, node_id, profile, issued_key) = handle.block_on(async {
            let mut channel = connection.open_channel().await?;
            channel
                .send(
                    &Request::Hello {
                        protocol: PROTOCOL_VERSION,
                        cluster: cluster.to_string(),
                        credential,
                    },
                    None,
                )
                .await?;
            match channel.recv::<Response>().await? {
                (
                    Response::Hello {
                        protocol,
                        node_id,
                        profile,
                        issued_key,
                    },
                    _,
                ) => {
                    if protocol != PROTOCOL_VERSION {
                        return Err(NodeError::ProtocolMismatch {
                            ours: PROTOCOL_VERSION,
                            theirs: protocol,
                        });
                    }
                    Ok((connection, channel, node_id, profile, issued_key))
                }
                (Response::Err { message }, _) => Err(NodeError::Remote(message)),
                (other, _) => Err(NodeError::UnexpectedResponse(format!("{other:?}"))),
            }
        })?;

        Ok(Self {
            name: format!("{backend_kind}@{node_id}"),
            handle: handle.clone(),
            connection,
            channel,
            backend_kind: backend_kind.to_string(),
            node_id,
            profile,
            source: None,
            issued_key,
        })
    }

    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    pub fn profile(&self) -> &NodeProfile {
        &self.profile
    }

    /// The long-lived key this node issued in exchange for a join token, if the
    /// handshake redeemed one. Store it: the token will not work twice.
    pub fn issued_key(&self) -> Option<&str> {
        self.issued_key.as_deref()
    }

    /// Smoothed round-trip time to this node — the latency floor for every
    /// decode step routed through it.
    pub fn rtt(&self) -> Duration {
        self.connection.rtt()
    }

    /// Send a request and wait for its response on this stage's stream.
    fn call(
        &mut self,
        request: &Request,
        tensor: Option<&TensorData>,
    ) -> Result<(Response, Option<TensorData>), NodeError> {
        // Split the borrow: `block_on` needs `&self.handle` while the future
        // needs `&mut self.channel`.
        let Self {
            handle, channel, ..
        } = self;
        let (response, tensor) = handle.block_on(async {
            channel.send(request, tensor).await?;
            channel.recv::<Response>().await
        })?;
        match response {
            Response::Err { message } => Err(NodeError::Remote(message)),
            other => Ok((other, tensor)),
        }
    }

    /// A call whose reply must carry a tensor.
    fn call_tensor(
        &mut self,
        request: &Request,
        tensor: Option<&TensorData>,
    ) -> Result<TensorData, BackendError> {
        match self.call(request, tensor).map_err(execution)? {
            (Response::Tensor, Some(t)) => Ok(t),
            (Response::Tensor, None) => Err(BackendError::Execution(format!(
                "node {} answered {request:?} without a tensor",
                self.node_id
            ))),
            (other, _) => Err(BackendError::Execution(format!(
                "node {} answered {request:?} with {other:?}",
                self.node_id
            ))),
        }
    }

    /// A call whose reply must be a bare acknowledgement.
    fn call_ok(&mut self, request: &Request) -> Result<(), NodeError> {
        match self.call(request, None)? {
            (Response::Ok, _) => Ok(()),
            (other, _) => Err(NodeError::UnexpectedResponse(format!("{other:?}"))),
        }
    }

    /// Make sure this node holds the weights for `assignment`, shipping them if
    /// not, and arrange for the next [`load`] to use them.
    ///
    /// The shard is carved locally (and cached, so a second node running the
    /// same span costs no extra work), skipped entirely if the node already has
    /// it, and otherwise streamed on a dedicated QUIC stream.
    ///
    /// [`load`]: Backend::load
    pub fn ship_weights(
        &mut self,
        source: &std::path::Path,
        model_id: &str,
        cfg: &ModelConfig,
        assignment: &StageAssignment,
        cache: &ShardCache,
        mut progress: impl FnMut(ShardProgress),
    ) -> Result<(), NodeError> {
        let id = shard::shard_id(model_id, assignment);

        // Ask before carving: a node that rejoins a cluster it has served
        // before needs nothing at all.
        if let (Response::ShardStatus { present: true }, _) =
            self.call(&Request::HasShard { id: id.clone() }, None)?
        {
            progress(ShardProgress::AlreadyPresent);
            self.source = Some(ModelSource::Shard { id, bytes: 0 });
            return Ok(());
        }

        cache.ensure_dir()?;
        let local = cache.path(&id);
        if !local.is_file() {
            progress(ShardProgress::Carving);
            // Carve to a temporary name first so a concurrent coordinator never
            // sees a half-written shard.
            let partial = cache.partial_path(&id);
            shard::write_shard_file(source, assignment, cfg, &partial)?;
            cache.commit(&id)?;
        }
        let bytes = std::fs::metadata(&local)?.len();

        progress(ShardProgress::Sending {
            sent: 0,
            total: bytes,
        });
        let Self {
            handle, connection, ..
        } = self;
        handle.block_on(async {
            // A stream of its own: a 100 MB transfer must not sit in front of
            // the activations flowing on a stage stream.
            let mut bulk = connection.open_channel().await?;
            bulk.send(
                &Request::PutShard {
                    id: id.clone(),
                    bytes,
                },
                None,
            )
            .await?;

            let mut file = tokio::fs::File::open(&local).await?;
            let mut buf = vec![0u8; SHARD_CHUNK];
            let mut sent = 0u64;
            while sent < bytes {
                let n = (bytes - sent) as usize;
                let n = n.min(buf.len());
                file.read_exact(&mut buf[..n]).await?;
                bulk.write_bytes(&buf[..n]).await?;
                sent += n as u64;
                progress(ShardProgress::Sending { sent, total: bytes });
            }

            match bulk.recv::<Response>().await? {
                (Response::Ok, _) => Ok(()),
                (Response::Err { message }, _) => Err(NodeError::Remote(message)),
                (other, _) => Err(NodeError::UnexpectedResponse(format!("{other:?}"))),
            }
        })?;

        progress(ShardProgress::Done { total: bytes });
        self.source = Some(ModelSource::Shard { id, bytes });
        Ok(())
    }

    /// Liveness probe; also refreshes quinn's RTT estimate.
    pub fn ping(&mut self) -> Result<Duration, NodeError> {
        let start = std::time::Instant::now();
        self.call_ok(&Request::Ping)?;
        Ok(start.elapsed())
    }
}

fn execution(e: NodeError) -> BackendError {
    BackendError::Execution(e.to_string())
}

impl Backend for RemoteBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn load(
        &mut self,
        gguf_path: &std::path::Path,
        cfg: &ModelConfig,
        assignment: &StageAssignment,
    ) -> Result<(), BackendError> {
        // With `ship_weights` the node loads the shard it was sent; otherwise
        // the model is addressed by path and the node must already have it
        // (a shared filesystem, or the same model downloaded independently).
        let model = self
            .source
            .clone()
            .unwrap_or_else(|| ModelSource::LocalPath(gguf_path.to_string_lossy().into_owned()));
        let request = Request::Load {
            model,
            config: WireModelConfig::from(cfg),
            assignment: assignment.into(),
            backend: self.backend_kind.clone(),
        };
        self.call_ok(&request)
            .map_err(|e| BackendError::Load(e.to_string()))
    }

    fn forward(
        &mut self,
        hidden: TensorData,
        positions: Positions,
    ) -> Result<TensorData, BackendError> {
        self.call_tensor(
            &Request::Forward {
                positions: positions.into(),
            },
            Some(&hidden),
        )
    }

    fn reset(&mut self) -> Result<(), BackendError> {
        self.call_ok(&Request::Reset).map_err(execution)
    }

    fn embed(&mut self, tokens: &[u32]) -> Result<TensorData, BackendError> {
        self.call_tensor(
            &Request::Embed {
                tokens: tokens.to_vec(),
            },
            None,
        )
    }

    fn lm_head(&mut self, hidden_last: TensorData) -> Result<TensorData, BackendError> {
        self.call_tensor(&Request::LmHead, Some(&hidden_last))
    }
}

impl std::fmt::Debug for RemoteBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteBackend")
            .field("name", &self.name)
            .field("node_id", &self.node_id)
            .field("address", &self.connection.remote_address())
            .finish_non_exhaustive()
    }
}

impl Drop for RemoteBackend {
    fn drop(&mut self) {
        let _ = self.channel.finish();
        self.connection.close();
    }
}
