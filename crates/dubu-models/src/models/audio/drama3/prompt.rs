//! `reference-bracket-v1` multi-speaker prompt formatter, speaker tag validator
//! (`<|speaker:0|>`..`<|speaker:15|>`), edit-as-continuation (`previous_takes`),
//! and streaming text chunker for `fishaudio/drama-3`.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

pub const MAX_DRAMA3_SPEAKERS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drama3ReferenceClip {
    pub speaker_id: usize,
    pub transcript: String,
    pub audio_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drama3SpeechRequest {
    pub text: String,
    #[serde(default)]
    pub references: Vec<Drama3ReferenceClip>,
    #[serde(default)]
    pub previous_takes: Vec<String>,
}

/// Validate that any `<|speaker:N|>` markers in `text` have `0 <= N < 16`.
pub fn validate_speaker_tags(text: &str) -> Result<Vec<usize>> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("<|speaker:") {
        let after = &rest[pos + 10..];
        let Some(end) = after.find("|>") else {
            bail!("unterminated <|speaker: tag in Drama 3 prompt");
        };
        let num_str = &after[..end];
        let id: usize = num_str
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid speaker tag id {num_str:?}"))?;
        ensure!(
            id < MAX_DRAMA3_SPEAKERS,
            "Drama 3 speaker id {id} exceeds max {}",
            MAX_DRAMA3_SPEAKERS - 1
        );
        found.push(id);
        rest = &after[end + 2..];
    }
    Ok(found)
}

/// Format a `Drama3SpeechRequest` using `reference-bracket-v1` framing.
pub fn format_reference_bracket_v1(req: &Drama3SpeechRequest) -> Result<String> {
    ensure!(
        !req.text.trim().is_empty(),
        "Drama 3 text must be non-empty"
    );
    let _ = validate_speaker_tags(&req.text)?;
    let mut out = String::new();
    if !req.references.is_empty() {
        out.push_str("[references]");
        for r in &req.references {
            ensure!(
                r.speaker_id < MAX_DRAMA3_SPEAKERS,
                "reference speaker_id {} exceeds 15",
                r.speaker_id
            );
            out.push_str(&format!(
                "<|speaker:{}|>{}",
                r.speaker_id,
                r.transcript.trim()
            ));
        }
        out.push_str("[/references]\n");
    }
    for (i, prev) in req.previous_takes.iter().enumerate() {
        out.push_str(&format!("[take:{i}]{}\n", prev.trim()));
    }
    out.push_str(req.text.trim());
    Ok(out)
}

/// Split long drama scripts on sentence boundaries for per-chunk streaming synthesis.
pub fn chunk_long_text(text: &str, max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(16);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_owned()];
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for ch in trimmed.chars() {
        cur.push(ch);
        let at_punct = matches!(ch, '.' | '!' | '?' | '。' | '！' | '？' | '\n');
        if cur.chars().count() >= limit || (at_punct && cur.chars().count() >= limit / 2) {
            let s = cur.trim();
            if !s.is_empty() {
                chunks.push(s.to_owned());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        chunks.push(tail.to_owned());
    }
    chunks
}
