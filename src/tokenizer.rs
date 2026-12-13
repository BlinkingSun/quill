//! Byte-level BPE tokenizer read from the GGUF (GPT-2 byte mapping, GPT-4o "o200k" pre-tokenizer,
//! merges by rank), with special/control tokens split out before BPE.

use crate::gguf::{Header, Meta};
use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::sync::Mutex;

/// GPT-4o pre-tokenizer (the regex llama.cpp uses for `tokenizer.ggml.pre = inkling2`).
const PRE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    tokens: Vec<String>,
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    /// special tokens, longest first
    special: Vec<(String, u32)>,
    is_special: Vec<bool>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    re: Regex,
    cache: Mutex<HashMap<String, Vec<u32>>>,
    pub eos: u32,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut m = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        m[*b as usize] = char::from_u32(*c).unwrap();
    }
    m
}

fn str_arr(h: &Header, key: &str) -> Result<Vec<String>> {
    match h.meta.get(key) {
        Some(Meta::Arr(v)) => v.iter().map(|m| m.as_str().map(|s| s.to_string()).context("string")).collect(),
        _ => bail!("missing {key}"),
    }
}

impl Tokenizer {
    pub fn from_header(h: &Header) -> Result<Tokenizer> {
        let tokens = str_arr(h, "tokenizer.ggml.tokens")?;
        let merges = str_arr(h, "tokenizer.ggml.merges")?;
        let types = h.arr_u64("tokenizer.ggml.token_type")?;
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), i as u32);
            }
        }
        let mut special: Vec<(String, u32)> = Vec::new();
        let mut is_special = vec![false; tokens.len()];
        for (i, &t) in types.iter().enumerate() {
            // 3 = control, 4 = user-defined: matched literally, never BPE'd
            if t == 3 || t == 4 {
                special.push((tokens[i].clone(), i as u32));
                is_special[i] = true;
            }
        }
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let b2u = bytes_to_unicode();
        let u2b = b2u.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let eos = h.u64("tokenizer.ggml.eos_token_id").unwrap_or(0) as u32;
        Ok(Tokenizer { tokens, vocab, ranks, special, is_special, b2u, u2b, re: Regex::new(PRE)?, cache: Mutex::new(HashMap::new()), eos })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        if let Some(ids) = self.cache.lock().unwrap().get(piece) {
            out.extend_from_slice(ids);
            return;
        }
        let mapped: String = piece.bytes().map(|b| self.b2u[b as usize]).collect();
        let mut syms: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
        let mut ids = Vec::with_capacity(syms.len());
        for s in &syms {
            match self.vocab.get(s) {
                Some(&id) => ids.push(id),
                None => {
                    // fall back to single bytes (every byte symbol is in a byte-level vocab)
                    for c in s.chars() {
                        if let Some(&id) = self.vocab.get(&c.to_string()) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
        self.cache.lock().unwrap().insert(piece.to_string(), ids.clone());
        out.extend_from_slice(&ids);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.re.find_iter(text) {
            if let Ok(m) = m {
                self.bpe(m.as_str(), out);
            }
        }
    }

    /// Tokenize; with `parse_special`, literal special-token strings become their ids.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !parse_special {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // earliest special token occurrence (longest wins at the same position)
            let mut hit: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.special {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.map_or(true, |(hp, hs, _)| p < hp || (p == hp && s.len() > hs.len())) {
                        hit = Some((p, s.as_str(), *id));
                    }
                }
            }
            match hit {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break 'outer;
                }
            }
        }
        out
    }

    /// Raw bytes of a token (special tokens render as their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.is_special[id as usize] {
            return t.as_bytes().to_vec();
        }
        t.chars().filter_map(|c| self.u2b.get(&c).copied()).collect()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            b.extend(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}
