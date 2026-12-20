//! Join tickets: the payload a coordinator renders as a QR code and a joining
//! node scans.
//!
//! A ticket is everything a node needs to reach the coordinator and to *trust*
//! it without any PKI: the address, the SHA-256 fingerprint of the
//! coordinator's self-signed certificate, and a single-use join token. The node
//! pins the fingerprint (see [`crate::transport`]), so an attacker on the same
//! LAN cannot impersonate the coordinator even if they learn the token.
//!
//! ```text
//! cobble://join?v=1&h=192.168.1.20&p=7777&fp=<b64url-sha256>&t=<token>&c=<cluster>
//! ```

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use rand::Rng as _;

pub const TICKET_SCHEME: &str = "cobble://join?";

#[derive(Debug, thiserror::Error)]
pub enum TicketError {
    #[error("not a cobble join ticket")]
    NotATicket,
    #[error("unsupported ticket version {0}")]
    UnsupportedVersion(u32),
    #[error("ticket is missing `{0}`")]
    MissingField(&'static str),
    #[error("ticket field `{field}` is malformed")]
    BadField { field: &'static str },
    #[error("certificate fingerprint must be 32 bytes, got {0}")]
    BadFingerprintLength(usize),
}

/// A scannable invitation to join a cluster.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinTicket {
    pub host: String,
    pub port: u16,
    /// SHA-256 of the coordinator's certificate in DER form.
    pub fingerprint: [u8; 32],
    /// Single-use join token; the coordinator invalidates it once redeemed.
    pub token: String,
    /// Human-facing cluster name, shown on the joining device before it accepts.
    pub cluster: String,
}

/// A fresh 128-bit join token, base64url-encoded.
///
/// Drawn from the OS CSPRNG: a guessable token would let anyone who can reach
/// the port join the cluster, since the token is the only thing proving the
/// holder actually saw the QR code.
pub fn new_token() -> String {
    let mut bytes = [0u8; 16];
    rand::rng().fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

/// Best-effort guess at the address other machines on the LAN should dial.
///
/// Works by asking the routing table which local address would be used to reach
/// a public IP — no packets are sent, since UDP `connect` only sets the socket's
/// default peer. Returns `None` when there is no route (offline, or loopback
/// only), in which case the caller must be told rather than shown a wrong
/// address that silently fails to work.
pub fn advertised_ip() -> Option<std::net::IpAddr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    let ip = socket.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
}

impl JoinTicket {
    pub fn to_uri(&self) -> String {
        format!(
            "{TICKET_SCHEME}v=1&h={}&p={}&fp={}&t={}&c={}",
            percent_encode(&self.host),
            self.port,
            URL_SAFE_NO_PAD.encode(self.fingerprint),
            percent_encode(&self.token),
            percent_encode(&self.cluster),
        )
    }

    pub fn parse(uri: &str) -> Result<Self, TicketError> {
        let query = uri
            .strip_prefix(TICKET_SCHEME)
            .ok_or(TicketError::NotATicket)?;
        let mut version = None;
        let (mut host, mut port, mut fp, mut token, mut cluster) = (None, None, None, None, None);
        for pair in query.split('&').filter(|s| !s.is_empty()) {
            let (key, value) = pair.split_once('=').ok_or(TicketError::NotATicket)?;
            match key {
                "v" => version = Some(value.parse::<u32>().map_err(|_| bad("v"))?),
                "h" => host = Some(percent_decode(value, "h")?),
                "p" => port = Some(value.parse::<u16>().map_err(|_| bad("p"))?),
                "fp" => fp = Some(value.to_string()),
                "t" => token = Some(percent_decode(value, "t")?),
                "c" => cluster = Some(percent_decode(value, "c")?),
                // Unknown keys are ignored so a newer coordinator can add
                // fields without breaking older scanners.
                _ => {}
            }
        }
        match version {
            Some(1) => {}
            Some(v) => return Err(TicketError::UnsupportedVersion(v)),
            None => return Err(TicketError::MissingField("v")),
        }
        // Presence of every required field is checked before any of them is
        // parsed, so a ticket that is simply missing a field says so rather
        // than complaining about whichever field happens to be validated first.
        let host = host.ok_or(TicketError::MissingField("h"))?;
        let port = port.ok_or(TicketError::MissingField("p"))?;
        let fp = fp.ok_or(TicketError::MissingField("fp"))?;
        let token = token.ok_or(TicketError::MissingField("t"))?;
        let cluster = cluster.ok_or(TicketError::MissingField("c"))?;

        let raw = URL_SAFE_NO_PAD.decode(&fp).map_err(|_| bad("fp"))?;
        let fingerprint: [u8; 32] = raw
            .as_slice()
            .try_into()
            .map_err(|_| TicketError::BadFingerprintLength(raw.len()))?;
        Ok(Self {
            host,
            port,
            fingerprint,
            token,
            cluster,
        })
    }
}

fn bad(field: &'static str) -> TicketError {
    TicketError::BadField { field }
}

/// Escape everything outside the unreserved set. QR alphanumeric mode would be
/// denser, but tickets are short enough that correctness wins over density.
fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn percent_decode(s: &str, field: &'static str) -> Result<String, TicketError> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes.get(i + 1..i + 3).ok_or(bad(field))?;
            let hex = std::str::from_utf8(hex).map_err(|_| bad(field))?;
            out.push(u8::from_str_radix(hex, 16).map_err(|_| bad(field))?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| bad(field))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> JoinTicket {
        JoinTicket {
            host: "192.168.1.20".into(),
            port: 7777,
            fingerprint: [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 255,
            ],
            token: "9f3a-oneshot".into(),
            cluster: "living room".into(),
        }
    }

    #[test]
    fn ticket_round_trip() {
        let t = sample();
        assert_eq!(JoinTicket::parse(&t.to_uri()).unwrap(), t);
    }

    #[test]
    fn ticket_escapes_spaces_and_specials() {
        let mut t = sample();
        t.cluster = "min's kitchen & den = fun".into();
        let uri = t.to_uri();
        // A raw & or = inside a value would split the query wrongly.
        assert_eq!(uri.matches('&').count(), 5);
        assert_eq!(JoinTicket::parse(&uri).unwrap(), t);
    }

    #[test]
    fn unknown_fields_ignored() {
        let uri = format!("{}&future=whatever", sample().to_uri());
        assert_eq!(JoinTicket::parse(&uri).unwrap(), sample());
    }

    #[test]
    fn tokens_are_unique_and_survive_a_ticket() {
        let a = new_token();
        let b = new_token();
        assert_ne!(a, b, "tokens must not repeat");
        assert!(
            a.len() >= 21,
            "128 bits should encode to 22 chars, got {a:?}"
        );
        let mut t = sample();
        t.token = a.clone();
        assert_eq!(JoinTicket::parse(&t.to_uri()).unwrap().token, a);
    }

    #[test]
    fn rejects_junk() {
        assert!(matches!(
            JoinTicket::parse("https://example.com"),
            Err(TicketError::NotATicket)
        ));
        assert!(matches!(
            JoinTicket::parse("cobble://join?v=2&h=a&p=1&fp=AA&t=x&c=y"),
            Err(TicketError::UnsupportedVersion(2))
        ));
        assert!(matches!(
            JoinTicket::parse("cobble://join?v=1&p=1&fp=AA&t=x&c=y"),
            Err(TicketError::MissingField("h"))
        ));
        // Right encoding, wrong length.
        assert!(matches!(
            JoinTicket::parse("cobble://join?v=1&h=a&p=1&fp=AAAA&t=x&c=y"),
            Err(TicketError::BadFingerprintLength(3))
        ));
    }
}
