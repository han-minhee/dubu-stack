//! QUIC transport with fingerprint-pinned TLS.
//!
//! There is no PKI and no OS trust store. A coordinator generates a
//! self-signed certificate once; its SHA-256 fingerprint travels to the node
//! inside the [`JoinTicket`](crate::JoinTicket) QR code, and the node pins it.
//! An attacker on the same LAN who learns the join token still cannot
//! impersonate the coordinator, because they cannot produce a certificate with
//! the pinned fingerprint.
//!
//! Stream discipline: one long-lived bidirectional stream per pipeline stage
//! carries the request/response frames. QUIC guarantees ordering within a
//! stream, so a decode step's activations cannot overtake the previous step's,
//! and no handshake is paid per token. Bulk transfers (weight shards) get their
//! own stream so a 200 MB download cannot head-of-line block decoding.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use sha2::{Digest, Sha256};

use cobble_core::TensorData;

use crate::wire::{decode_frame, encode_frame, MAX_FRAME_BYTES};
use crate::WireError;

const ALPN: &[u8] = b"cobble/1";

/// Idle timeout. Generous enough to survive a phone's radio power-saving pause,
/// short enough that a coordinator notices a node that walked out of range.
const MAX_IDLE: Duration = Duration::from_secs(30);
/// Keep-alives must be comfortably below `MAX_IDLE`; they also keep NAT and
/// Wi-Fi power-save state warm between prompts.
const KEEP_ALIVE: Duration = Duration::from_secs(5);

#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    #[error("generate certificate: {0}")]
    Certificate(#[from] rcgen::Error),
    #[error("tls: {0}")]
    Tls(#[from] rustls::Error),
    #[error("this build's crypto provider has no QUIC-compatible cipher suite")]
    NoQuicCipherSuite,
    #[error("connect: {0}")]
    Connect(#[from] quinn::ConnectError),
    #[error("connection: {0}")]
    Connection(#[from] quinn::ConnectionError),
    #[error("write: {0}")]
    Write(#[from] quinn::WriteError),
    #[error("read: {0}")]
    Read(#[from] quinn::ReadExactError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error("peer announced a {0} byte frame, over the limit")]
    FrameTooLarge(usize),
    #[error("listener closed")]
    Closed,
    #[error("`{0}` is not a usable server name")]
    BadServerName(String),
    #[error("identity file is corrupt")]
    BadIdentity,
}

/// The name every cobble certificate is issued for. Pinning makes the name
/// itself meaningless for security, but rustls still requires a valid one.
pub const SERVER_NAME: &str = "cobble.local";

/// A coordinator's long-lived TLS identity.
pub struct ServerIdentity {
    cert: CertificateDer<'static>,
    key: PrivateKeyDer<'static>,
    fingerprint: [u8; 32],
}

impl ServerIdentity {
    /// Generate a fresh self-signed certificate and key.
    pub fn generate() -> Result<Self, TransportError> {
        let ck = rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_string()])?;
        let cert = ck.cert.der().clone();
        let fingerprint = fingerprint_of(&cert);
        Ok(Self {
            cert,
            key: PrivateKeyDer::try_from(ck.signing_key.serialize_der())
                .map_err(|e| TransportError::Tls(rustls::Error::General(e.to_string())))?,
            fingerprint,
        })
    }

    /// The value that goes into a join ticket / QR code.
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Load a saved identity, generating and saving one if `path` is empty.
    ///
    /// Identity must outlive the process: peers remember a node by its
    /// certificate fingerprint, so regenerating on every start would invalidate
    /// every stored node key and force a fresh QR scan after each restart.
    pub fn load_or_generate(path: &Path) -> Result<Self, TransportError> {
        match Self::load(path) {
            Ok(identity) => Ok(identity),
            Err(TransportError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                let identity = Self::generate()?;
                identity.save(path)?;
                Ok(identity)
            }
            Err(e) => Err(e),
        }
    }

    /// Serialize as `u32 len | cert DER | u32 len | key DER`.
    pub fn save(&self, path: &Path) -> Result<(), TransportError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out = Vec::new();
        for part in [self.cert.as_ref(), self.key.secret_der()] {
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
            out.extend_from_slice(part);
        }
        let tmp = path.with_extension("part");
        std::fs::write(&tmp, &out)?;
        std::fs::rename(&tmp, path)?;
        restrict_permissions(path);
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, TransportError> {
        let bytes = std::fs::read(path)?;
        let mut rest = bytes.as_slice();
        let mut take = || -> Result<Vec<u8>, TransportError> {
            let (head, tail) = rest
                .split_at_checked(4)
                .ok_or(TransportError::BadIdentity)?;
            let len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
            let (body, tail) = tail
                .split_at_checked(len)
                .ok_or(TransportError::BadIdentity)?;
            rest = tail;
            Ok(body.to_vec())
        };
        let cert = CertificateDer::from(take()?);
        let key = PrivateKeyDer::try_from(take()?)
            .map_err(|e| TransportError::Tls(rustls::Error::General(e.to_string())))?;
        let fingerprint = fingerprint_of(&cert);
        Ok(Self {
            cert,
            key,
            fingerprint,
        })
    }
}

/// The identity file holds a private key.
#[cfg(unix)]
fn restrict_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn restrict_permissions(_path: &Path) {}

/// SHA-256 over the certificate's DER encoding.
pub fn fingerprint_of(cert: &CertificateDer<'_>) -> [u8; 32] {
    Sha256::digest(cert.as_ref()).into()
}

fn provider() -> Arc<CryptoProvider> {
    // Constructed explicitly rather than via `install_default`, so cobble never
    // depends on process-global crypto state a host app may have already set.
    Arc::new(rustls::crypto::ring::default_provider())
}

fn transport_config() -> Arc<quinn::TransportConfig> {
    let mut tc = quinn::TransportConfig::default();
    tc.max_idle_timeout(Some(MAX_IDLE.try_into().expect("idle timeout in range")));
    tc.keep_alive_interval(Some(KEEP_ALIVE));
    Arc::new(tc)
}

/// Accepts node connections on a UDP port.
pub struct Listener {
    endpoint: quinn::Endpoint,
    fingerprint: [u8; 32],
}

impl Listener {
    /// Bind to `addr`. Pass port 0 to let the OS choose (tests do this).
    ///
    /// Must be called from within a tokio runtime.
    pub fn bind(addr: SocketAddr, identity: &ServerIdentity) -> Result<Self, TransportError> {
        let mut tls = rustls::ServerConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_no_client_auth()
            .with_single_cert(vec![identity.cert.clone()], identity.key.clone_key())?;
        tls.alpn_protocols = vec![ALPN.to_vec()];

        let quic =
            QuicServerConfig::try_from(tls).map_err(|_| TransportError::NoQuicCipherSuite)?;
        let mut server = quinn::ServerConfig::with_crypto(Arc::new(quic));
        server.transport_config(transport_config());

        Ok(Self {
            endpoint: quinn::Endpoint::server(server, addr)?,
            fingerprint: identity.fingerprint,
        })
    }

    /// The bound address, with the real port resolved when 0 was requested.
    pub fn local_addr(&self) -> Result<SocketAddr, TransportError> {
        Ok(self.endpoint.local_addr()?)
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Wait for the next node to connect. `Err(Closed)` once the endpoint is shut down.
    pub async fn accept(&self) -> Result<Connection, TransportError> {
        let incoming = self.endpoint.accept().await.ok_or(TransportError::Closed)?;
        Ok(Connection {
            conn: incoming.await?,
        })
    }

    /// Stop accepting and let in-flight connections drain.
    pub async fn shutdown(&self) {
        self.endpoint.close(0u32.into(), b"shutdown");
        self.endpoint.wait_idle().await;
    }
}

/// A live connection to a peer. Cheap to clone — quinn connections are handles.
#[derive(Clone, Debug)]
pub struct Connection {
    conn: quinn::Connection,
}

impl Connection {
    /// Dial a coordinator, accepting only a certificate matching `fingerprint`.
    ///
    /// Must be called from within a tokio runtime.
    pub async fn connect(addr: SocketAddr, fingerprint: [u8; 32]) -> Result<Self, TransportError> {
        let provider = provider();
        let mut tls = rustls::ClientConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(PinnedFingerprint {
                fingerprint,
                provider,
            }))
            .with_no_client_auth();
        tls.alpn_protocols = vec![ALPN.to_vec()];

        let quic =
            QuicClientConfig::try_from(tls).map_err(|_| TransportError::NoQuicCipherSuite)?;
        let mut client = quinn::ClientConfig::new(Arc::new(quic));
        client.transport_config(transport_config());

        // Bind an ephemeral local socket in the same family as the target.
        let bind: SocketAddr = if addr.is_ipv6() {
            "[::]:0".parse().expect("valid v6 wildcard")
        } else {
            "0.0.0.0:0".parse().expect("valid v4 wildcard")
        };
        let endpoint = quinn::Endpoint::client(bind)?;
        let conn = endpoint.connect_with(client, addr, SERVER_NAME)?.await?;
        Ok(Self { conn })
    }

    /// Open the stream for one pipeline stage. The coordinator calls this; the
    /// worker answers with [`accept_channel`](Self::accept_channel).
    pub async fn open_channel(&self) -> Result<Channel, TransportError> {
        let (send, recv) = self.conn.open_bi().await?;
        Ok(Channel { send, recv })
    }

    pub async fn accept_channel(&self) -> Result<Channel, TransportError> {
        let (send, recv) = self.conn.accept_bi().await?;
        Ok(Channel { send, recv })
    }

    /// Smoothed round-trip time. This is the per-hop latency the UI surfaces —
    /// on Wi-Fi it can exceed the compute time of the layers the node runs.
    pub fn rtt(&self) -> Duration {
        self.conn.rtt()
    }

    pub fn remote_address(&self) -> SocketAddr {
        self.conn.remote_address()
    }

    pub fn close(&self) {
        self.conn.close(0u32.into(), b"bye");
    }
}

/// A request/response channel over one QUIC bidirectional stream.
///
/// Frames are `u32` length-prefixed; the body layout is [`crate::wire`]'s.
pub struct Channel {
    send: quinn::SendStream,
    recv: quinn::RecvStream,
}

impl Channel {
    pub async fn send<M: serde::Serialize>(
        &mut self,
        msg: &M,
        tensor: Option<&TensorData>,
    ) -> Result<(), TransportError> {
        let body = encode_frame(msg, tensor)?;
        let len: u32 = body
            .len()
            .try_into()
            .map_err(|_| WireError::FrameTooLarge(body.len()))?;
        self.send.write_all(&len.to_le_bytes()).await?;
        self.send.write_all(&body).await?;
        Ok(())
    }

    pub async fn recv<M: serde::de::DeserializeOwned>(
        &mut self,
    ) -> Result<(M, Option<TensorData>), TransportError> {
        let mut len = [0u8; 4];
        self.recv.read_exact(&mut len).await?;
        let len = u32::from_le_bytes(len) as usize;
        if len > MAX_FRAME_BYTES {
            return Err(TransportError::FrameTooLarge(len));
        }
        let mut body = vec![0u8; len];
        self.recv.read_exact(&mut body).await?;
        Ok(decode_frame(&body)?)
    }

    /// Write raw bytes with no framing.
    ///
    /// Used for bulk payloads (weight shards) whose length the peer already
    /// learned from the preceding frame. Framing them normally would mean
    /// holding a whole ~100 MB shard in memory on both ends.
    pub async fn write_bytes(&mut self, buf: &[u8]) -> Result<(), TransportError> {
        self.send.write_all(buf).await?;
        Ok(())
    }

    /// Read exactly `buf.len()` raw bytes; the counterpart to [`write_bytes`].
    ///
    /// [`write_bytes`]: Self::write_bytes
    pub async fn read_bytes(&mut self, buf: &mut [u8]) -> Result<(), TransportError> {
        self.recv.read_exact(buf).await?;
        Ok(())
    }

    /// Signal end-of-stream to the peer.
    pub fn finish(&mut self) -> Result<(), TransportError> {
        // A closed stream is not an error worth propagating here — the peer
        // having hung up first is a normal shutdown race.
        let _ = self.send.finish();
        Ok(())
    }
}

/// Accepts exactly one certificate: the one whose DER SHA-256 matches.
#[derive(Debug)]
struct PinnedFingerprint {
    fingerprint: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for PinnedFingerprint {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        // Name and expiry are deliberately not checked: the pinned fingerprint
        // identifies exactly one certificate, which is a strictly stronger
        // statement than "some CA vouched for this name".
        if fingerprint_of(end_entity) == self.fingerprint {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::General(
                "server certificate does not match the pinned fingerprint".into(),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msg::{Request, Response, WirePositions};

    fn loopback() -> SocketAddr {
        "127.0.0.1:0".parse().unwrap()
    }

    /// Echo one request back as a `Tensor` response, mirroring any tensor.
    async fn echo_once(listener: Arc<Listener>) {
        let conn = listener.accept().await.unwrap();
        let mut ch = conn.accept_channel().await.unwrap();
        let (req, tensor): (Request, _) = ch.recv().await.unwrap();
        assert!(matches!(req, Request::Forward { .. }));
        ch.send(&Response::Tensor, tensor.as_ref()).await.unwrap();
        ch.finish().unwrap();
        // Hold the connection until the client has read the reply.
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    #[tokio::test]
    async fn round_trips_a_tensor_over_quic() {
        let identity = ServerIdentity::generate().unwrap();
        let fingerprint = identity.fingerprint();
        let listener = Arc::new(Listener::bind(loopback(), &identity).unwrap());
        let addr = listener.local_addr().unwrap();
        tokio::spawn(echo_once(listener.clone()));

        let conn = Connection::connect(addr, fingerprint).await.unwrap();
        let mut ch = conn.open_channel().await.unwrap();
        let sent = TensorData::from_f32(vec![1, 2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        ch.send(
            &Request::Forward {
                positions: WirePositions { start: 0, len: 2 },
            },
            Some(&sent),
        )
        .await
        .unwrap();
        let (resp, got): (Response, _) = ch.recv().await.unwrap();
        assert_eq!(resp, Response::Tensor);
        assert_eq!(got.unwrap(), sent);
    }

    #[test]
    fn identity_survives_a_restart() {
        let path = std::env::temp_dir().join(format!("cobble-identity-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let first = ServerIdentity::load_or_generate(&path).unwrap();
        let again = ServerIdentity::load_or_generate(&path).unwrap();
        // Peers remember a node by fingerprint; a new one on every start would
        // invalidate every stored node key.
        assert_eq!(
            first.fingerprint(),
            again.fingerprint(),
            "reloading must not mint a new certificate"
        );

        let fresh = ServerIdentity::generate().unwrap();
        assert_ne!(first.fingerprint(), fresh.fingerprint());

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn a_reloaded_identity_still_serves() {
        let path = std::env::temp_dir().join(format!("cobble-identity-rt-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let _ = ServerIdentity::load_or_generate(&path).unwrap();
        // Second load exercises the deserialized key, not the generated one.
        let identity = ServerIdentity::load_or_generate(&path).unwrap();
        let fingerprint = identity.fingerprint();

        let listener = Arc::new(Listener::bind(loopback(), &identity).unwrap());
        let addr = listener.local_addr().unwrap();
        tokio::spawn(echo_once(listener.clone()));

        let conn = Connection::connect(addr, fingerprint).await.unwrap();
        let mut ch = conn.open_channel().await.unwrap();
        let sent = TensorData::from_f32(vec![1, 1, 2], &[1., 2.]).unwrap();
        ch.send(
            &Request::Forward {
                positions: WirePositions { start: 0, len: 1 },
            },
            Some(&sent),
        )
        .await
        .unwrap();
        let (_, got): (Response, _) = ch.recv().await.unwrap();
        assert_eq!(got.unwrap(), sent);

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn wrong_fingerprint_is_rejected() {
        let identity = ServerIdentity::generate().unwrap();
        let listener = Arc::new(Listener::bind(loopback(), &identity).unwrap());
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            // The handshake fails, so this may error; that is the point.
            let _ = listener.accept().await;
        });

        // A different identity's fingerprint must not authenticate this server.
        let attacker = ServerIdentity::generate().unwrap();
        let err = Connection::connect(addr, attacker.fingerprint())
            .await
            .expect_err("pinning must reject a mismatched certificate");
        assert!(
            matches!(err, TransportError::Connection(_)),
            "unexpected error: {err}"
        );
    }
}
