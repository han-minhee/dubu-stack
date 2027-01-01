//! Vocabulary byte mask index and pure-Rust Thompson NFA prefix matcher for regex grammars.

use crate::grammar::{GrammarError, Result};
use dubu_tokenizer::tokenizer::Tokenizer;
use std::collections::{BTreeSet, HashMap};

/// Precomputed byte-bucketed vocabulary lookup for fast grammar masking and jump-forward encoding.
#[derive(Debug, Clone)]
pub struct VocabMaskIndex {
    pub token_bytes: Vec<Vec<u8>>,
    pub max_token_len: usize,
    pub bytes_to_token: HashMap<Vec<u8>, u32>,
    pub first_byte_buckets: Vec<Vec<u32>>,
}

impl VocabMaskIndex {
    pub fn from_token_bytes(token_bytes: Vec<Vec<u8>>, special_ids: &[u32]) -> Self {
        let mut first_byte_buckets = vec![Vec::new(); 256];
        let mut bytes_to_token = HashMap::with_capacity(token_bytes.len());
        let mut max_token_len = 0usize;
        for (id, bytes) in token_bytes.iter().enumerate() {
            let tok_id = id as u32;
            if special_ids.contains(&tok_id) || bytes.is_empty() {
                continue;
            }
            max_token_len = max_token_len.max(bytes.len());
            first_byte_buckets[bytes[0] as usize].push(tok_id);
            bytes_to_token.entry(bytes.clone()).or_insert(tok_id);
        }
        Self {
            token_bytes,
            max_token_len,
            bytes_to_token,
            first_byte_buckets,
        }
    }

    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let special_ids: Vec<u32> = tokenizer
            .special_tokens
            .iter()
            .map(|(_, id)| *id)
            .chain(tokenizer.bos_token_id)
            .chain(std::iter::once(tokenizer.eos_token_id))
            .chain(tokenizer.eot_token_id)
            .collect();
        let mut token_bytes = Vec::with_capacity(tokenizer.vocab_size());
        for id in 0..tokenizer.vocab_size() as u32 {
            if special_ids.contains(&id) {
                token_bytes.push(Vec::new());
            } else {
                token_bytes.push(tokenizer.decode(&[id], false).into_bytes());
            }
        }
        Self::from_token_bytes(token_bytes, &special_ids)
    }
}

#[derive(Debug, Clone)]
enum NfaState {
    Accept,
    Split(usize, usize),
    Byte(BytePred, usize),
}

#[derive(Debug, Clone)]
enum BytePred {
    Exact(u8),
    AnyNonNewline,
    Ranges(Vec<(u8, u8)>, bool /*negated*/),
}

impl BytePred {
    fn matches(&self, b: u8) -> bool {
        match self {
            Self::Exact(x) => b == *x,
            Self::AnyNonNewline => b != b'\n',
            Self::Ranges(ranges, neg) => {
                let hit = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                if *neg { !hit } else { hit }
            }
        }
    }

    fn single_byte(&self) -> Option<u8> {
        match self {
            Self::Exact(x) => Some(*x),
            _ => None,
        }
    }
}

/// Incremental byte-level Thompson NFA supporting exact prefix validation and jump-forward.
///
/// Supports literals, escapes (`\d`, `\w`, `\s`, `\n`, `\r`, `\t`, `\\`, etc.), `.`, character
/// classes `[a-z]` / `[^...]`, alternation `|`, grouping `(...)`, and quantifiers `*`, `+`, `?`,
/// `{m,n}`. Leading `^` and trailing `$` anchors are stripped (whole-output match semantics).
#[derive(Debug, Clone)]
pub struct RegexNfa {
    states: Vec<NfaState>,
    active: BTreeSet<usize>,
    accept_state: usize,
}

impl RegexNfa {
    pub fn compile(raw_pattern: &str) -> Result<Self> {
        let mut pattern = raw_pattern;
        if let Some(rest) = pattern.strip_prefix('^') {
            pattern = rest;
        }
        if let Some(rest) = pattern.strip_suffix('$')
            && !pattern.ends_with("\\$")
        {
            pattern = rest;
        }
        if pattern.is_empty() {
            return Err(GrammarError::InvalidRegex("regex must not be empty".into()));
        }
        let mut compiler = NfaCompiler {
            bytes: pattern.as_bytes(),
            pos: 0,
            states: Vec::new(),
        };
        let frag = compiler.parse_alt()?;
        if compiler.pos != compiler.bytes.len() {
            return Err(GrammarError::InvalidRegex(format!(
                "unexpected character at byte {}",
                compiler.pos
            )));
        }
        let accept = compiler.push(NfaState::Accept);
        compiler.patch(frag.outs, accept);

        let mut active = BTreeSet::new();
        epsilon_closure(&compiler.states, &[frag.start], &mut active);
        Ok(Self {
            states: compiler.states,
            active,
            accept_state: accept,
        })
    }

    pub fn is_accepting(&self) -> bool {
        self.active.contains(&self.accept_state)
    }

    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut out = [false; 256];
        for &sid in &self.active {
            if let Some(NfaState::Byte(pred, _)) = self.states.get(sid) {
                match pred {
                    BytePred::Exact(b) => out[*b as usize] = true,
                    BytePred::AnyNonNewline => {
                        for (b, slot) in out.iter_mut().enumerate() {
                            if b != b'\n' as usize {
                                *slot = true;
                            }
                        }
                    }
                    BytePred::Ranges(_, _) => {
                        for (b, slot) in out.iter_mut().enumerate() {
                            if pred.matches(b as u8) {
                                *slot = true;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        for &b in bytes {
            let mut next_seeds = Vec::new();
            for &sid in &self.active {
                if let Some(NfaState::Byte(pred, target)) = self.states.get(sid)
                    && pred.matches(b)
                {
                    next_seeds.push(*target);
                }
            }
            if next_seeds.is_empty() {
                return Err(GrammarError::InvalidRegex(format!(
                    "byte 0x{b:02x} rejected"
                )));
            }
            let mut next_active = BTreeSet::new();
            epsilon_closure(&self.states, &next_seeds, &mut next_active);
            self.active = next_active;
        }
        Ok(())
    }

    pub fn deterministic_suffix(&self, max_len: usize) -> Option<String> {
        let mut cur = self.clone();
        let mut bytes = Vec::new();
        while bytes.len() < max_len {
            if cur.is_accepting() {
                break;
            }
            let mut forced: Option<u8> = None;
            let mut ambiguous = false;
            for &sid in &cur.active {
                if let Some(NfaState::Byte(pred, _)) = cur.states.get(sid) {
                    let Some(b) = pred.single_byte() else {
                        ambiguous = true;
                        break;
                    };
                    match forced {
                        None => forced = Some(b),
                        Some(prev) if prev == b => {}
                        Some(_) => {
                            ambiguous = true;
                            break;
                        }
                    }
                }
            }
            let Some(b) = forced.filter(|_| !ambiguous) else {
                break;
            };
            if cur.feed_bytes(&[b]).is_err() {
                break;
            }
            bytes.push(b);
        }
        if bytes.is_empty() {
            None
        } else {
            String::from_utf8(bytes).ok()
        }
    }
}

struct Frag {
    start: usize,
    outs: Vec<usize>,
}

struct NfaCompiler<'a> {
    bytes: &'a [u8],
    pos: usize,
    states: Vec<NfaState>,
}

impl<'a> NfaCompiler<'a> {
    fn push(&mut self, st: NfaState) -> usize {
        let id = self.states.len();
        self.states.push(st);
        id
    }

    fn patch(&mut self, outs: Vec<usize>, target: usize) {
        for out in outs {
            match &mut self.states[out] {
                NfaState::Byte(_, t) => *t = target,
                NfaState::Split(_, b) => *b = target,
                NfaState::Accept => {}
            }
        }
    }

    fn parse_alt(&mut self) -> Result<Frag> {
        let mut left = self.parse_concat()?;
        while self.pos < self.bytes.len() && self.bytes[self.pos] == b'|' {
            self.pos += 1;
            let right = self.parse_concat()?;
            let split = self.push(NfaState::Split(left.start, right.start));
            left.start = split;
            left.outs.extend(right.outs);
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> Result<Frag> {
        let mut acc: Option<Frag> = None;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'|' || b == b')' {
                break;
            }
            let item = self.parse_quantified()?;
            acc = Some(match acc {
                None => item,
                Some(prev) => {
                    self.patch(prev.outs, item.start);
                    Frag {
                        start: prev.start,
                        outs: item.outs,
                    }
                }
            });
        }
        Ok(acc.unwrap_or_else(|| {
            let split = self.push(NfaState::Split(usize::MAX, usize::MAX));
            Frag {
                start: split,
                outs: vec![split],
            }
        }))
    }

    fn parse_quantified(&mut self) -> Result<Frag> {
        let atom_start = self.pos;
        let base = self.parse_atom()?;
        let atom_end = self.pos;
        if self.pos >= self.bytes.len() {
            return Ok(base);
        }
        match self.bytes[self.pos] {
            b'?' => {
                self.pos += 1;
                let split = self.push(NfaState::Split(base.start, usize::MAX));
                let mut outs = base.outs;
                outs.push(split);
                Ok(Frag { start: split, outs })
            }
            b'*' => {
                self.pos += 1;
                let split = self.push(NfaState::Split(base.start, usize::MAX));
                self.patch(base.outs, split);
                Ok(Frag {
                    start: split,
                    outs: vec![split],
                })
            }
            b'+' => {
                self.pos += 1;
                let split = self.push(NfaState::Split(base.start, usize::MAX));
                self.patch(base.outs, split);
                Ok(Frag {
                    start: base.start,
                    outs: vec![split],
                })
            }
            b'{' => {
                let save = self.pos;
                if let Some((min_n, max_n)) = self.try_parse_brace_quantifier()? {
                    if min_n > 32 || max_n.is_some_and(|m| m > 32 || m < min_n) {
                        return Err(GrammarError::InvalidRegex(
                            "quantifier bound out of range (max 32)".into(),
                        ));
                    }
                    let atom_slice = &self.bytes[atom_start..atom_end];
                    let mut frag: Option<Frag> = None;
                    // Reuse `base` for the first copy if needed, else discard cleanly.
                    let mut first_used = false;
                    let req = min_n;
                    for _ in 0..req {
                        let copy = if !first_used {
                            first_used = true;
                            Frag {
                                start: base.start,
                                outs: base.outs.clone(),
                            }
                        } else {
                            self.compile_slice_atom(atom_slice)?
                        };
                        frag = Some(match frag {
                            None => copy,
                            Some(prev) => {
                                self.patch(prev.outs, copy.start);
                                Frag {
                                    start: prev.start,
                                    outs: copy.outs,
                                }
                            }
                        });
                    }
                    match max_n {
                        Some(hi) => {
                            for _ in req..hi {
                                let opt_base = if !first_used {
                                    first_used = true;
                                    Frag {
                                        start: base.start,
                                        outs: base.outs.clone(),
                                    }
                                } else {
                                    self.compile_slice_atom(atom_slice)?
                                };
                                let split = self.push(NfaState::Split(opt_base.start, usize::MAX));
                                let mut outs = opt_base.outs;
                                outs.push(split);
                                let opt = Frag { start: split, outs };
                                frag = Some(match frag {
                                    None => opt,
                                    Some(prev) => {
                                        self.patch(prev.outs, opt.start);
                                        Frag {
                                            start: prev.start,
                                            outs: opt.outs,
                                        }
                                    }
                                });
                            }
                        }
                        None => {
                            let rep_base = if !first_used {
                                Frag {
                                    start: base.start,
                                    outs: base.outs.clone(),
                                }
                            } else {
                                self.compile_slice_atom(atom_slice)?
                            };
                            let split = self.push(NfaState::Split(rep_base.start, usize::MAX));
                            self.patch(rep_base.outs, split);
                            let star = Frag {
                                start: split,
                                outs: vec![split],
                            };
                            frag = Some(match frag {
                                None => star,
                                Some(prev) => {
                                    self.patch(prev.outs, star.start);
                                    Frag {
                                        start: prev.start,
                                        outs: star.outs,
                                    }
                                }
                            });
                        }
                    }
                    Ok(frag.unwrap_or_else(|| {
                        let split = self.push(NfaState::Split(usize::MAX, usize::MAX));
                        Frag {
                            start: split,
                            outs: vec![split],
                        }
                    }))
                } else {
                    self.pos = save;
                    Ok(base)
                }
            }
            _ => Ok(base),
        }
    }

    fn compile_slice_atom(&mut self, slice: &[u8]) -> Result<Frag> {
        let mut sub = NfaCompiler {
            bytes: slice,
            pos: 0,
            states: std::mem::take(&mut self.states),
        };
        let frag = sub.parse_atom()?;
        self.states = sub.states;
        Ok(frag)
    }

    fn try_parse_brace_quantifier(&mut self) -> Result<Option<(usize, Option<usize>)>> {
        let save = self.pos;
        self.pos += 1; // '{'
        let min_s = self.parse_digits();
        if min_s.is_empty() {
            self.pos = save;
            return Ok(None);
        }
        let min_n: usize = min_s
            .parse()
            .map_err(|_| GrammarError::InvalidRegex("invalid quantifier min".into()))?;
        if self.pos >= self.bytes.len() {
            self.pos = save;
            return Ok(None);
        }
        match self.bytes[self.pos] {
            b'}' => {
                self.pos += 1;
                Ok(Some((min_n, Some(min_n))))
            }
            b',' => {
                self.pos += 1;
                let max_s = self.parse_digits();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                    self.pos += 1;
                    let max_n = if max_s.is_empty() {
                        None
                    } else {
                        Some(max_s.parse().map_err(|_| {
                            GrammarError::InvalidRegex("invalid quantifier max".into())
                        })?)
                    };
                    Ok(Some((min_n, max_n)))
                } else {
                    self.pos = save;
                    Ok(None)
                }
            }
            _ => {
                self.pos = save;
                Ok(None)
            }
        }
    }

    fn parse_digits(&mut self) -> String {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned()
    }

    fn parse_atom(&mut self) -> Result<Frag> {
        if self.pos >= self.bytes.len() {
            return Err(GrammarError::InvalidRegex("unexpected end of regex".into()));
        }
        let b = self.bytes[self.pos];
        match b {
            b'(' => {
                self.pos += 1;
                // Skip non-capturing prefix `(?:`.
                if self.pos + 1 < self.bytes.len()
                    && self.bytes[self.pos] == b'?'
                    && self.bytes[self.pos + 1] == b':'
                {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.pos >= self.bytes.len() || self.bytes[self.pos] != b')' {
                    return Err(GrammarError::InvalidRegex("unclosed '('".into()));
                }
                self.pos += 1;
                Ok(inner)
            }
            b'[' => self.parse_class(),
            b'.' => {
                self.pos += 1;
                let s = self.push(NfaState::Byte(BytePred::AnyNonNewline, usize::MAX));
                Ok(Frag {
                    start: s,
                    outs: vec![s],
                })
            }
            b'\\' => {
                self.pos += 1;
                let pred = self.parse_escape()?;
                let s = self.push(NfaState::Byte(pred, usize::MAX));
                Ok(Frag {
                    start: s,
                    outs: vec![s],
                })
            }
            other => {
                self.pos += 1;
                let s = self.push(NfaState::Byte(BytePred::Exact(other), usize::MAX));
                Ok(Frag {
                    start: s,
                    outs: vec![s],
                })
            }
        }
    }

    fn parse_escape(&mut self) -> Result<BytePred> {
        if self.pos >= self.bytes.len() {
            return Err(GrammarError::InvalidRegex("dangling backslash".into()));
        }
        let c = self.bytes[self.pos];
        self.pos += 1;
        Ok(match c {
            b'd' => BytePred::Ranges(vec![(b'0', b'9')], false),
            b'D' => BytePred::Ranges(vec![(b'0', b'9')], true),
            b'w' => BytePred::Ranges(
                vec![(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')],
                false,
            ),
            b'W' => BytePred::Ranges(
                vec![(b'a', b'z'), (b'A', b'Z'), (b'0', b'9'), (b'_', b'_')],
                true,
            ),
            b's' => BytePred::Ranges(
                vec![(b' ', b' '), (b'\t', b'\t'), (b'\n', b'\n'), (b'\r', b'\r')],
                false,
            ),
            b'n' => BytePred::Exact(b'\n'),
            b'r' => BytePred::Exact(b'\r'),
            b't' => BytePred::Exact(b'\t'),
            lit => BytePred::Exact(lit),
        })
    }

    fn parse_class(&mut self) -> Result<Frag> {
        self.pos += 1; // '['
        let neg = if self.pos < self.bytes.len() && self.bytes[self.pos] == b'^' {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b']' {
            let start = self.read_class_byte()?;
            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'-'
                && self.bytes[self.pos + 1] != b']'
            {
                self.pos += 1;
                let end = self.read_class_byte()?;
                ranges.push((start.min(end), start.max(end)));
            } else {
                ranges.push((start, start));
            }
        }
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b']' {
            return Err(GrammarError::InvalidRegex("unclosed '['".into()));
        }
        self.pos += 1;
        let s = self.push(NfaState::Byte(BytePred::Ranges(ranges, neg), usize::MAX));
        Ok(Frag {
            start: s,
            outs: vec![s],
        })
    }

    fn read_class_byte(&mut self) -> Result<u8> {
        if self.pos >= self.bytes.len() {
            return Err(GrammarError::InvalidRegex(
                "unclosed character class".into(),
            ));
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        if b == b'\\' {
            if self.pos >= self.bytes.len() {
                return Err(GrammarError::InvalidRegex(
                    "dangling escape in class".into(),
                ));
            }
            let e = self.bytes[self.pos];
            self.pos += 1;
            Ok(match e {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                other => other,
            })
        } else {
            Ok(b)
        }
    }
}

fn epsilon_closure(states: &[NfaState], seeds: &[usize], out: &mut BTreeSet<usize>) {
    let mut stack = seeds.to_vec();
    while let Some(sid) = stack.pop() {
        if sid == usize::MAX || !out.insert(sid) {
            continue;
        }
        if let Some(NfaState::Split(a, b)) = states.get(sid) {
            if *a != usize::MAX {
                stack.push(*a);
            }
            if *b != usize::MAX {
                stack.push(*b);
            }
        }
    }
}
