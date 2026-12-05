use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};

use super::DEFAULT_REQUEST_TIMEOUT;

pub fn pingap_config(listen: &str, upstream: &str, tls: Option<(&Path, &Path)>) -> Result<String> {
    pingap_config_with_timeout(listen, upstream, tls, DEFAULT_REQUEST_TIMEOUT)
}

pub fn pingap_config_with_timeout(
    listen: &str,
    upstream: &str,
    tls: Option<(&Path, &Path)>,
    request_timeout: Duration,
) -> Result<String> {
    // JSON-quoted strings are also valid TOML basic strings for these paths and addresses.
    let quote = |value: &str| serde_json::to_string(value);
    let mut config = format!(
        r#"[servers.api]
addr = {}
locations = ["dubu"]
threads = 1
downstream_read_timeout = "15s"
downstream_write_timeout = "120s"

[locations.dubu]
path = "/"
upstream = "dubu"
max_retries = 0

[upstreams.dubu]
addrs = [{}]
connection_timeout = "5s"
read_timeout = "{}s"
write_timeout = "120s"
"#,
        quote(listen)?,
        quote(upstream)?,
        request_timeout.max(DEFAULT_REQUEST_TIMEOUT).as_secs() + 5
    );
    if let Some((cert, key)) = tls {
        config.push_str(&format!(
            r#"
[certificates.dubu]
is_default = true
tls_cert = {}
tls_key = {}
"#,
            quote(cert.to_str().context("invalid TLS certificate path")?)?,
            quote(key.to_str().context("invalid TLS key path")?)?
        ));
        config = config.replace("threads = 1\n", "threads = 1\nglobal_certificates = true\n");
    }
    Ok(config)
}
