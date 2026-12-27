//! Shared environment-variable flag parsing helpers for kernel dispatch gates.

use std::sync::OnceLock;

/// Parses an optional boolean environment variable value into `Option<bool>`.
///
/// Accepts `"1"`, `"true"`, `"yes"`, and `"on"` (case-insensitive, trimmed) as `Some(true)`,
/// and `"0"`, `"false"`, `"no"`, and `"off"` as `Some(false)`. Any missing, empty, or
/// unrecognized value returns `None`.
#[inline]
pub(crate) fn parse_env_opt_bool(raw: Option<&str>) -> Option<bool> {
    let s = raw.map(str::trim)?;
    if s.eq_ignore_ascii_case("1")
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("yes")
        || s.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("no")
        || s.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

/// Parses an optional boolean environment variable value.
///
/// Accepts `"1"`, `"true"`, `"yes"`, and `"on"` (case-insensitive, trimmed) as `true`,
/// and `"0"`, `"false"`, `"no"`, and `"off"` as `false`. Any missing, empty, or
/// unrecognized value returns `default`.
#[cfg(test)]
#[inline]
pub(crate) fn parse_env_bool(raw: Option<&str>, default: bool) -> bool {
    parse_env_opt_bool(raw).unwrap_or(default)
}

/// Reads and parses an optional boolean environment variable without caching.
#[inline]
pub(crate) fn env_opt_bool(name: &str) -> Option<bool> {
    parse_env_opt_bool(std::env::var(name).ok().as_deref())
}

/// Reads and parses a boolean environment variable without caching.
#[inline]
pub(crate) fn env_bool(name: &str, default: bool) -> bool {
    env_opt_bool(name).unwrap_or(default)
}

/// Reads, parses, and caches a boolean environment variable in `cell`.
#[inline]
pub(crate) fn cached_env_bool(cell: &OnceLock<bool>, name: &str, default: bool) -> bool {
    *cell.get_or_init(|| env_bool(name, default))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_env_bool_accepts_canonical_values() {
        for raw in ["1", " 1 ", "true", "TRUE", "yes", "Yes", "on", "ON"] {
            assert_eq!(parse_env_opt_bool(Some(raw)), Some(true), "raw={raw:?}");
            assert!(parse_env_bool(Some(raw), false), "raw={raw:?}");
            assert!(parse_env_bool(Some(raw), true), "raw={raw:?}");
        }
        for raw in ["0", " 0 ", "false", "FALSE", "no", "No", "off", "OFF"] {
            assert_eq!(parse_env_opt_bool(Some(raw)), Some(false), "raw={raw:?}");
            assert!(!parse_env_bool(Some(raw), true), "raw={raw:?}");
            assert!(!parse_env_bool(Some(raw), false), "raw={raw:?}");
        }
        for raw in [None, Some(""), Some("   "), Some("maybe")] {
            assert_eq!(parse_env_opt_bool(raw), None, "raw={raw:?}");
            assert!(!parse_env_bool(raw, false), "raw={raw:?}");
            assert!(parse_env_bool(raw, true), "raw={raw:?}");
        }
    }

    #[test]
    fn cached_env_bool_returns_default_for_unset_var() {
        let cell = OnceLock::new();
        assert!(!cached_env_bool(
            &cell,
            "DUBU_NONEXISTENT_TEST_FLAG_A",
            false
        ));
        let cell_true = OnceLock::new();
        assert!(cached_env_bool(
            &cell_true,
            "DUBU_NONEXISTENT_TEST_FLAG_B",
            true
        ));
    }
}
