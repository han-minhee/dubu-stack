pub(in crate::core::profile) fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

pub(super) fn has_token(lower: &str, tok: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|t| t == tok)
}

pub(crate) fn parse_amd_gfx(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix("gfx") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if (3..=4).contains(&digits.len())
                && let Ok(val) = digits.parse::<u32>()
            {
                return Some(val);
            }
        }
    }
    None
}

/// Parse NVIDIA numeric SM compute capability (`sm_75` -> 75, `sm_89` -> 89, `sm_120` -> 120, `sm_130` -> 130).
pub(crate) fn parse_nvidia_sm(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let rest = tok
            .strip_prefix("sm_")
            .or_else(|| tok.strip_prefix("sm").filter(|r| !r.is_empty()));
        if let Some(rest) = rest {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if (2..=3).contains(&digits.len())
                && let Ok(val) = digits.parse::<u32>()
            {
                return Some(val);
            }
        }
    }
    None
}

/// Parse Apple Silicon M-series numeric generation (`m1` -> 1, `m5` -> 5, `m6` -> 6, `m7` -> 7, ...).
pub(crate) fn parse_apple_m_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix('m')
            && (1..=2).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(val) = rest.parse::<u32>()
            && val >= 1
        {
            return Some(val);
        }
    }
    None
}

/// Parse Intel Xe numeric generation (`xe2` -> 2, `xe3` -> 3, `xe4` -> 4, `xe5` -> 5, ...).
pub(crate) fn parse_intel_xe_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix("xe")
            && (1..=2).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(val) = rest.parse::<u32>()
            && val >= 1
        {
            return Some(val);
        }
    }
    if lower.contains("druid") {
        Some(5)
    } else if contains_any(lower, &["celestial", "c770", "c580", "c570"]) {
        Some(4)
    } else if contains_any(lower, &["panther", "b390", "b0a0", "45216"]) {
        Some(3)
    } else if contains_any(
        lower,
        &[
            "battlemage",
            "lunar",
            "b770",
            "b580",
            "b570",
            "140v",
            "130v",
        ],
    ) {
        Some(2)
    } else if contains_any(
        lower,
        &["alchemist", "meteor", "arrow", "a770", "a750", "a580"],
    ) {
        Some(1)
    } else {
        None
    }
}

/// Parse Qualcomm Snapdragon X / Adreno numeric generation (`x1-85` -> 1, `x2-90` -> 2, `x3` -> 3, `x4` -> 4).
pub(crate) fn parse_adreno_x_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix('x') {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if (1..=2).contains(&digits.len())
                && (rest.len() == digits.len() || rest[digits.len()..].starts_with('e'))
                && let Ok(val) = digits.parse::<u32>()
                && val >= 1
            {
                return Some(val);
            }
        }
    }
    None
}

/// Parse ARM Mali / Immortalis G-series numeric generation (`g715` -> 715, `g925` -> 925, `g1025` -> 1025).
pub(crate) fn parse_mali_g_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix('g')
            && (3..=4).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(val) = rest.parse::<u32>()
        {
            return Some(val);
        }
    }
    None
}
