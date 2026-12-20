//! Who is allowed to join.
//!
//! Two credential kinds, and the difference between them is the whole point:
//!
//! - A **join token** is minted for one QR code and dies the moment it is
//!   redeemed. Someone who photographs a screen gets, at most, one race against
//!   the intended device.
//! - A **node key** is issued in exchange for a redeemed token and is what
//!   every later connection presents. Revoking one evicts exactly one peer.
//!
//! The registry is small and append-mostly, so it is stored as a plain text
//! file rather than pulling in a serialization dependency that would also have
//! to build for Android and iOS.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use cobble_net::pair::new_token;
use cobble_net::Credential;

/// How many unredeemed join tokens to keep. Displaying a new QR code without
/// anyone scanning the last one is normal, and old tokens must not accumulate
/// as a growing set of valid secrets.
const MAX_PENDING: usize = 16;

#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("join token is not valid (already redeemed, or never issued here)")]
    UnknownToken,
    #[error("node key is not recognized; pair again from a QR code")]
    UnknownKey,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Join tokens awaiting redemption, and the node keys already handed out.
#[derive(Debug, Default)]
pub struct TokenRegistry {
    /// `None` for an in-memory registry that is never written to disk.
    path: Option<PathBuf>,
    pending: VecDeque<String>,
    keys: Vec<String>,
}

impl TokenRegistry {
    /// A registry that lives only for this process. Used by tests and by hosts
    /// that manage their own persistence.
    pub fn ephemeral() -> Self {
        Self::default()
    }

    /// Load from `path`, starting empty if it does not exist yet.
    pub fn load(path: impl Into<PathBuf>) -> Result<Self, AuthError> {
        let path = path.into();
        let mut registry = Self {
            path: Some(path.clone()),
            ..Self::default()
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(registry);
        };
        for line in text.lines() {
            match line.split_once(' ') {
                Some(("pending", token)) => registry.pending.push_back(token.to_string()),
                Some(("key", key)) => registry.keys.push(key.to_string()),
                // Unknown lines are ignored so a newer format can add records
                // without an older build refusing to start.
                _ => {}
            }
        }
        Ok(registry)
    }

    /// Mint a single-use join token to put in a QR code.
    pub fn issue_join_token(&mut self) -> Result<String, AuthError> {
        let token = new_token();
        self.pending.push_back(token.clone());
        while self.pending.len() > MAX_PENDING {
            self.pending.pop_front();
        }
        self.save()?;
        Ok(token)
    }

    /// Check a credential.
    ///
    /// Returns `Some(key)` when a join token was redeemed — the caller must send
    /// that key back so the peer can use it next time — and `None` when an
    /// already-issued key was presented.
    pub fn redeem(&mut self, credential: &Credential) -> Result<Option<String>, AuthError> {
        match credential {
            Credential::JoinToken(token) => {
                let found =
                    position_ct(self.pending.iter(), token).ok_or(AuthError::UnknownToken)?;
                // Single use: remove before issuing, so two peers racing on the
                // same photographed QR cannot both get in.
                self.pending.remove(found);
                let key = new_token();
                self.keys.push(key.clone());
                self.save()?;
                Ok(Some(key))
            }
            Credential::NodeKey(key) => {
                position_ct(self.keys.iter(), key).ok_or(AuthError::UnknownKey)?;
                Ok(None)
            }
        }
    }

    /// Forget one node key, ending that peer's access.
    pub fn revoke(&mut self, key: &str) -> Result<bool, AuthError> {
        let before = self.keys.len();
        self.keys.retain(|k| k != key);
        let removed = self.keys.len() != before;
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    fn save(&self) -> Result<(), AuthError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut text = String::new();
        for token in &self.pending {
            text.push_str("pending ");
            text.push_str(token);
            text.push('\n');
        }
        for key in &self.keys {
            text.push_str("key ");
            text.push_str(key);
            text.push('\n');
        }
        // Write-then-rename: a crash must not leave a registry that has lost
        // every node key and locked the owner out of their own cluster.
        let tmp = path.with_extension("part");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)?;
        restrict_permissions(path);
        Ok(())
    }
}

/// The coordinator's half: node keys it has been issued, by node certificate.
///
/// Keyed on the certificate fingerprint rather than the address, because a node
/// on DHCP changes address between sessions while its identity does not.
#[derive(Clone, Debug)]
pub struct KeyStore {
    path: PathBuf,
}

impl KeyStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Alongside the shard cache, so a host only configures one directory.
    pub fn beside_cache(cache: &crate::ShardCache) -> Self {
        Self::new(cache.root().join("node-keys"))
    }

    pub fn key_for(&self, fingerprint: &[u8; 32]) -> Option<String> {
        let wanted = hex(fingerprint);
        let text = std::fs::read_to_string(&self.path).ok()?;
        text.lines()
            .filter_map(|l| l.split_once(' '))
            .find(|(fp, _)| *fp == wanted)
            .map(|(_, key)| key.to_string())
    }

    /// Record the key a node issued us, replacing any earlier one for it.
    pub fn remember(&self, fingerprint: &[u8; 32], key: &str) -> Result<(), AuthError> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let wanted = hex(fingerprint);
        let mut lines: Vec<String> = std::fs::read_to_string(&self.path)
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.starts_with(&wanted))
            .map(str::to_string)
            .collect();
        lines.push(format!("{wanted} {key}"));

        let tmp = self.path.with_extension("part");
        std::fs::write(&tmp, lines.join("\n") + "\n")?;
        std::fs::rename(&tmp, &self.path)?;
        restrict_permissions(&self.path);
        Ok(())
    }

    /// Drop a remembered key, forcing a fresh pairing next time.
    pub fn forget(&self, fingerprint: &[u8; 32]) -> Result<(), AuthError> {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return Ok(());
        };
        let wanted = hex(fingerprint);
        let kept: Vec<&str> = text.lines().filter(|l| !l.starts_with(&wanted)).collect();
        std::fs::write(&self.path, kept.join("\n") + "\n")?;
        Ok(())
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The registry holds secrets; keep it out of other users' reach.
#[cfg(unix)]
fn restrict_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn restrict_permissions(_path: &Path) {}

/// Find `needle` without leaking, through timing, how far the scan got.
///
/// Every candidate is compared in full and the loop never breaks early, so the
/// work done is a function of the set size rather than of how many leading
/// characters an attacker guessed correctly.
fn position_ct<'a>(haystack: impl Iterator<Item = &'a String>, needle: &str) -> Option<usize> {
    let mut found = None;
    for (i, candidate) in haystack.enumerate() {
        if ct_eq(candidate, needle) {
            found = Some(i);
        }
    }
    found
}

fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_works_exactly_once() {
        let mut reg = TokenRegistry::ephemeral();
        let token = reg.issue_join_token().unwrap();

        let key = reg
            .redeem(&Credential::JoinToken(token.clone()))
            .unwrap()
            .expect("redeeming a token must issue a key");

        // The photographed-QR case: the same token must not work again.
        assert!(matches!(
            reg.redeem(&Credential::JoinToken(token)),
            Err(AuthError::UnknownToken)
        ));

        // The issued key keeps working, and issues nothing further.
        assert_eq!(reg.redeem(&Credential::NodeKey(key)).unwrap(), None);
    }

    #[test]
    fn unknown_credentials_are_refused() {
        let mut reg = TokenRegistry::ephemeral();
        reg.issue_join_token().unwrap();
        assert!(matches!(
            reg.redeem(&Credential::JoinToken("not-a-token".into())),
            Err(AuthError::UnknownToken)
        ));
        assert!(matches!(
            reg.redeem(&Credential::NodeKey("not-a-key".into())),
            Err(AuthError::UnknownKey)
        ));
    }

    #[test]
    fn revoking_a_key_ends_access() {
        let mut reg = TokenRegistry::ephemeral();
        let token = reg.issue_join_token().unwrap();
        let key = reg.redeem(&Credential::JoinToken(token)).unwrap().unwrap();

        assert!(reg.revoke(&key).unwrap());
        assert!(matches!(
            reg.redeem(&Credential::NodeKey(key.clone())),
            Err(AuthError::UnknownKey)
        ));
        assert!(!reg.revoke(&key).unwrap(), "revoking twice is not an error");
    }

    #[test]
    fn pending_tokens_are_capped() {
        let mut reg = TokenRegistry::ephemeral();
        let first = reg.issue_join_token().unwrap();
        for _ in 0..MAX_PENDING {
            reg.issue_join_token().unwrap();
        }
        assert_eq!(reg.pending_count(), MAX_PENDING);
        // The oldest unscanned token has aged out rather than staying valid.
        assert!(matches!(
            reg.redeem(&Credential::JoinToken(first)),
            Err(AuthError::UnknownToken)
        ));
    }

    #[test]
    fn registry_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("cobble-auth-{}", std::process::id()));
        let path = dir.join("registry");
        let _ = std::fs::remove_dir_all(&dir);

        let key = {
            let mut reg = TokenRegistry::load(&path).unwrap();
            let token = reg.issue_join_token().unwrap();
            reg.redeem(&Credential::JoinToken(token)).unwrap().unwrap()
        };

        // A node that paired before a restart must not have to pair again.
        let mut reloaded = TokenRegistry::load(&path).unwrap();
        assert_eq!(reloaded.key_count(), 1);
        assert_eq!(reloaded.redeem(&Credential::NodeKey(key)).unwrap(), None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
