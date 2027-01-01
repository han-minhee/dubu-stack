//! Exact full-duplex protocol state machine (`chatml_duplex_imend_400ms5_strict_v2`) and
//! streaming `<delegation>...</delegation>` parser matching `thinker/duplex_protocol.py`.

use serde::{Deserialize, Serialize};

/// The 25 paralanguage attributes supported by `LLaDA3.0-Live` (emotion, rate, pitch, volume, dialect).
pub const DUPLEX_ATTRIBUTES: [&str; 25] = [
    "喜悦",
    "悲伤",
    "生气",
    "愤怒",
    "懊悔",
    "安慰",
    "委屈",
    "撒娇",
    "恐惧",
    "语速快",
    "语速慢",
    "语调高",
    "语调低",
    "音量大",
    "音量小",
    "四川话",
    "粤语",
    "上海话",
    "湖南话",
    "山东话",
    "东北话",
    "陕西话",
    "河北话",
    "安徽话",
    "闽南语",
];

/// Exact protocol token IDs from `thinker/config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplexIds {
    pub silence: u32,
    pub response: u32,
    pub backchannel: u32,
    pub listen: u32,
    pub turn_eos: u32,
    pub im_end: u32,
    pub delegation_open: u32,
    pub delegation_close: u32,
    pub chunk_ms: u32,
    pub max_text_tokens: usize,
}

impl Default for DuplexIds {
    fn default() -> Self {
        Self {
            silence: 157201,
            response: 157202,
            backchannel: 157203,
            listen: 157204,
            turn_eos: 157205,
            im_end: 157198,
            delegation_open: 157206,
            delegation_close: 157207,
            chunk_ms: 400,
            max_text_tokens: 5,
        }
    }
}

/// First-token state of a 400 ms duplex tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplexState {
    Silence,
    Response,
    Backchannel,
    Listen,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DelegationEvent {
    pub goal_tokens: Vec<u32>,
}

/// Parsed result of one 400 ms duplex tick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplexChunk {
    pub state: DuplexState,
    pub speech_tokens: Vec<u32>,
    pub delegations: Vec<DelegationEvent>,
    pub turn_ended: bool,
    pub errors: Vec<String>,
}

/// Stateful streaming parser keeping incomplete `<delegation>` contents private until closed.
#[derive(Debug, Clone)]
pub struct DelegationStream {
    pub ids: DuplexIds,
    pub active: bool,
    depth: usize,
    pending: Vec<u32>,
    invalid: bool,
}

impl DelegationStream {
    pub fn new(ids: DuplexIds) -> Self {
        Self {
            ids,
            active: false,
            depth: 0,
            pending: Vec::new(),
            invalid: false,
        }
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.clear_task();
    }

    fn clear_task(&mut self) {
        self.depth = 0;
        self.pending.clear();
        self.invalid = false;
    }

    /// True while inside an unclosed `<delegation>` span.
    pub fn in_delegation(&self) -> bool {
        self.depth > 0
    }

    /// Parse one duplex tick token slice into public speech tokens and closed delegation events.
    pub fn parse_tick(&mut self, tokens: &[u32]) -> DuplexChunk {
        let mut errors = Vec::new();
        let state = match tokens.first().copied() {
            Some(t) if t == self.ids.silence => DuplexState::Silence,
            Some(t) if t == self.ids.response => DuplexState::Response,
            Some(t) if t == self.ids.backchannel => DuplexState::Backchannel,
            Some(t) if t == self.ids.listen => DuplexState::Listen,
            _ => {
                errors.push("invalid_first_state".to_owned());
                DuplexState::Invalid
            }
        };
        let has_im_end = tokens.last().copied() == Some(self.ids.im_end);
        if !has_im_end {
            errors.push("missing_im_end".to_owned());
        }
        if state == DuplexState::Listen {
            self.reset();
        }
        let start = usize::from(state != DuplexState::Invalid);
        let end = if has_im_end && tokens.len() > start {
            tokens.len() - 1
        } else {
            tokens.len()
        };
        let mut speech_tokens = Vec::new();
        let mut delegations = Vec::new();
        let mut turn_ended = false;
        let ids = self.ids;
        let is_special = |t: u32| {
            t == ids.silence
                || t == ids.response
                || t == ids.backchannel
                || t == ids.listen
                || t == ids.turn_eos
                || t == ids.im_end
        };
        for &tok in &tokens[start..end] {
            if tok == ids.delegation_open {
                if self.depth > 0 {
                    self.invalid = true;
                    errors.push("nested_delegation".to_owned());
                }
                self.depth += 1;
            } else if tok == ids.delegation_close {
                if self.depth == 0 {
                    errors.push("unexpected_delegation_close".to_owned());
                    continue;
                }
                self.depth -= 1;
                if self.depth == 0 {
                    if !self.invalid {
                        if self.pending.is_empty() {
                            errors.push("empty_delegation".to_owned());
                        } else {
                            delegations.push(DelegationEvent {
                                goal_tokens: self.pending.clone(),
                            });
                        }
                    }
                    self.clear_task();
                }
            } else if tok == ids.turn_eos {
                turn_ended = true;
                if self.depth > 0 {
                    errors.push("unclosed_delegation_at_turn_end".to_owned());
                    self.clear_task();
                }
            } else if self.depth > 0 {
                if is_special(tok) {
                    self.invalid = true;
                    errors.push("protocol_token_in_delegation".to_owned());
                } else {
                    self.pending.push(tok);
                }
            } else if is_special(tok) {
                errors.push("extra_protocol_token_in_body".to_owned());
            } else {
                speech_tokens.push(tok);
            }
        }
        if matches!(state, DuplexState::Response | DuplexState::Backchannel) {
            self.active = !turn_ended;
        }
        DuplexChunk {
            state,
            speech_tokens,
            delegations,
            turn_ended,
            errors,
        }
    }
}
