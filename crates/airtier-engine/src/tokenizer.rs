//! GGUF-native tokenizer: byte-level BPE (GPT-2 / Llama-3 style), SentencePiece BPE /
//! Unigram with `<0xXX>` byte fallback, and a greedy longest-match fallback for synthetic or
//! legacy vocabularies that carry neither `model` nor `merges` metadata.
//!
//! Decoding is incremental through [`DecodeState`]: tokens decode to raw bytes first and only
//! complete UTF-8 sequences are returned as text, so a multi-byte character split across several
//! tokens (common for CJK/emoji under byte-level BPE and byte fallback) is emitted intact.

use crate::ModelConfig;
use airtier_format::{GgufFile, MetadataValue};
use std::collections::{HashMap, HashSet};

/// Which encoding algorithm the GGUF vocabulary declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModel {
    /// GPT-2 / Llama-3 byte-level BPE: vocabulary pieces are strings over the GPT-2
    /// byte→printable-unicode alphabet and `tokenizer.ggml.merges` lists merge ranks.
    Gpt2,
    /// SentencePiece (`llama` / `spm`): `▁` word marker; BPE when merges are present, Unigram
    /// Viterbi when scores are present without merges, greedy otherwise. Byte fallback uses
    /// `<0xXX>` vocabulary pieces.
    SentencePiece,
    /// Greedy longest-match over the raw vocabulary strings (synthetic/legacy vocabularies).
    Greedy,
}

/// Which pre-tokenization split to apply before byte-level BPE (selected by
/// `tokenizer.ggml.pre`). GPT-2 and GPT-4o (`o200k`) differ substantially: the o200k splitter
/// keeps punctuation attached to neighbouring letters (`-tool`) and trailing newlines attached
/// to punctuation (`.\n\n`), and splits digits into groups of at most three.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizer {
    Gpt2,
    Gpt4o,
}

impl PreTokenizer {
    fn from_name(name: Option<&str>) -> Self {
        match name {
            Some("gpt-4o" | "llama4" | "kanana2" | "talkie" | "inkling2") => Self::Gpt4o,
            _ => Self::Gpt2,
        }
    }
}

/// Byte→printable-unicode alphabet used by GPT-2-style byte-level BPE.
///
/// Printable byte values map to themselves; every other byte is assigned a distinct code point
/// starting at U+0100 so a vocabulary piece over this alphabet is losslessly convertible back
/// to raw bytes.
fn gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        table[b as usize] = char::from_u32(b as u32).unwrap();
        mapped[b as usize] = true;
    }
    let mut next = 0u32;
    for b in 0..256usize {
        if !mapped[b] {
            table[b] = char::from_u32(256 + next).unwrap();
            next += 1;
        }
    }
    table
}

/// Parse a SentencePiece byte-fallback piece such as `<0x0A>` into its byte value.
fn parse_byte_token(tok: &str) -> Option<u8> {
    let bytes = tok.as_bytes();
    if bytes.len() == 6 && &bytes[..3] == b"<0x" && bytes[5] == b'>' {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

#[derive(Debug, Clone)]
enum DecodedToken {
    /// Already-complete text (greedy mode's string-level decoding).
    Text(String),
    /// Raw bytes that may be part of a multi-byte UTF-8 sequence.
    Bytes(Vec<u8>),
    /// Special/control token: not rendered as text.
    Skip,
}

/// Incremental UTF-8 decoder state for token-by-token generation.
///
/// Feed token ids with [`DecodeState::push_token`]; only text whose UTF-8 encoding is complete is
/// returned. Incomplete trailing bytes are buffered until subsequent tokens complete them.
#[derive(Debug, Default)]
pub struct DecodeState {
    pending: Vec<u8>,
    at_start: bool,
    strip_leading_space: bool,
}

impl DecodeState {
    /// Streaming decoder for token continuations (generated tokens after a prompt): `▁` renders
    /// as a space, including at the start of the continuation, and partial UTF-8 is buffered.
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
            at_start: true,
            strip_leading_space: false,
        }
    }

    /// Decoder for a complete sequence from its first token: like [`DecodeState::new`], but
    /// removes the dummy leading space SentencePiece adds via `add_space_prefix`, so
    /// `decode(encode(text)) == text`.
    pub fn for_sequence() -> Self {
        Self {
            pending: Vec::new(),
            at_start: true,
            strip_leading_space: true,
        }
    }

    /// Push one token id and return the newly completed text (possibly empty).
    pub fn push_token(&mut self, tokenizer: &GgufTokenizer, id: u32) -> String {
        match tokenizer.decode_piece(id) {
            DecodedToken::Text(s) => {
                self.at_start = false;
                s
            }
            DecodedToken::Skip => String::new(),
            DecodedToken::Bytes(mut bytes) => {
                if self.at_start {
                    self.at_start = false;
                    if self.strip_leading_space
                        && tokenizer.model == TokenizerModel::SentencePiece
                        && tokenizer.add_space_prefix
                        && bytes.first() == Some(&b' ')
                    {
                        bytes.remove(0);
                    }
                }
                self.pending.extend_from_slice(&bytes);
                self.take_complete()
            }
        }
    }

    /// Flush any buffered bytes at the end of a stream, replacing incomplete sequences with
    /// U+FFFD so truncated output is still visible.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    /// True when no bytes are waiting for the rest of a UTF-8 sequence.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn take_complete(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        // `valid_up_to` guarantees this prefix is valid UTF-8.
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid]).expect("valid prefix"),
                        );
                        self.pending.drain(..valid);
                        continue;
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..invalid_len);
                        }
                        // Incomplete multi-byte sequence: wait for more tokens.
                        None => break,
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
enum UnigramChoice {
    None,
    Piece(u32),
    ByteFallback(Vec<u32>),
    /// Unencodable character with no byte pieces or unknown token: drop it and keep going.
    Skip,
}

/// Vocabulary loaded from GGUF metadata (`tokenizer.ggml.*`) with no C++ tokenizer dependency.
pub struct GgufTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    model: TokenizerModel,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    /// End-of-turn token (`tokenizer.ggml.eot_token_id`), when declared. Chat models with an
    /// explicit end-of-turn marker stop generating on it even though it differs from EOS.
    pub eot_token_id: Option<u32>,
    unk_token_id: Option<u32>,
    /// Special tokens (control / user-defined) sorted longest-first for literal matching.
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    /// BPE merge ranks keyed by `(left_id, right_id)`; includes the resulting merged id.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// GPT-2 byte↔unicode alphabet.
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// `<0xXX>` byte-fallback pieces (only `Some` where the vocabulary provides one).
    byte_tokens: [Option<u32>; 256],
    byte_fallback: bool,
    /// Unigram scores indexed by token id (empty when absent).
    scores: Vec<f32>,
    /// SentencePiece dummy-prefix handling (`▁` prepended to non-empty input).
    add_space_prefix: bool,
    /// Pre-tokenization split used by byte-level BPE (`tokenizer.ggml.pre`).
    pretokenizer: PreTokenizer,
    /// Space marker used by the greedy fallback.
    greedy_space_marker: char,
}

impl GgufTokenizer {
    pub fn from_gguf(gguf: &GgufFile, config: &ModelConfig) -> Self {
        let mut tokens = Vec::new();
        let mut token_to_id = HashMap::new();
        if let Some(MetadataValue::Array(items)) = gguf.metadata.get("tokenizer.ggml.tokens") {
            tokens.reserve(items.len());
            for (idx, item) in items.iter().enumerate() {
                if let MetadataValue::String(s) = item {
                    token_to_id.entry(s.clone()).or_insert(idx as u32);
                    tokens.push(s.clone());
                } else {
                    tokens.push(String::new());
                }
            }
        }

        let model = match gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
        {
            Some("gpt2") => TokenizerModel::Gpt2,
            Some("llama") | Some("spm") | Some("sentencepiece") => TokenizerModel::SentencePiece,
            _ => TokenizerModel::Greedy,
        };

        // Token types: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE.
        let mut token_types: Vec<i64> = vec![1; tokens.len()];
        if let Some(MetadataValue::Array(items)) = gguf.metadata.get("tokenizer.ggml.token_type") {
            for (i, v) in items.iter().enumerate().take(token_types.len()) {
                if let Some(t) = int_value(v) {
                    token_types[i] = t;
                }
            }
        }
        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        for (i, &ty) in token_types.iter().enumerate() {
            if ty == 3 || ty == 4 {
                if let Some(tok) = tokens.get(i) {
                    if !tok.is_empty() {
                        special_tokens.push((tok.clone(), i as u32));
                        special_ids.insert(i as u32);
                    }
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut byte_tokens = [None; 256];
        for (i, tok) in tokens.iter().enumerate() {
            if let Some(b) = parse_byte_token(tok) {
                byte_tokens[b as usize] = Some(i as u32);
            }
        }
        let byte_fallback = byte_tokens.iter().any(Option::is_some);

        let mut unk_token_id = gguf
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        if unk_token_id.is_none() {
            unk_token_id = token_types.iter().position(|&t| t == 2).map(|i| i as u32);
        }

        // Merge ranks: each entry is "left_piece right_piece"; the merged piece is their
        // concatenation. Skip entries whose pieces are not all in the vocabulary.
        let mut merges = HashMap::new();
        if let Some(MetadataValue::Array(items)) = gguf.metadata.get("tokenizer.ggml.merges") {
            for (rank, item) in items.iter().enumerate() {
                let MetadataValue::String(merge) = item else {
                    continue;
                };
                let Some((left, right)) = merge.split_once(' ') else {
                    continue;
                };
                let (Some(&left_id), Some(&right_id)) =
                    (token_to_id.get(left), token_to_id.get(right))
                else {
                    continue;
                };
                let merged = format!("{left}{right}");
                let Some(&merged_id) = token_to_id.get(&merged) else {
                    continue;
                };
                merges.insert((left_id, right_id), (rank as u32, merged_id));
            }
        }

        // Unigram scores (length = vocab size when present).
        let mut scores = Vec::new();
        if let Some(MetadataValue::Array(items)) = gguf.metadata.get("tokenizer.ggml.scores") {
            scores.reserve(items.len());
            for item in items {
                scores.push(float_value(item).unwrap_or(0.0));
            }
        }

        let add_space_prefix = match gguf.metadata.get("tokenizer.ggml.add_space_prefix") {
            Some(MetadataValue::Bool(v)) => *v,
            _ => model == TokenizerModel::SentencePiece,
        };

        let byte_to_char = gpt2_byte_to_char();
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &ch) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(ch, b as u8);
        }

        let greedy_space_marker =
            if token_to_id.contains_key("Ġthe") || token_to_id.contains_key("Ġis") {
                'Ġ'
            } else {
                '▁'
            };
        let eot_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eot_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let pretokenizer = PreTokenizer::from_name(
            gguf.metadata
                .get("tokenizer.ggml.pre")
                .and_then(|v| v.as_str()),
        );

        Self {
            tokens,
            token_to_id,
            model,
            bos_token_id: config.bos_token_id,
            eos_token_id: config.eos_token_id,
            eot_token_id,
            unk_token_id,
            special_tokens,
            special_ids,
            merges,
            byte_to_char,
            char_to_byte,
            byte_tokens,
            byte_fallback,
            scores,
            add_space_prefix,
            pretokenizer,
            greedy_space_marker,
        }
    }

    /// Which algorithm this vocabulary uses.
    pub fn model(&self) -> TokenizerModel {
        self.model
    }

    /// Number of vocabulary entries.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Raw vocabulary spelling of a token id, including special-token markers (useful for
    /// protocol parsing where `<|...|>` markers carry structure).
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Token id of an exact vocabulary entry (special or regular).
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    /// Encode `text` to token ids. `add_bos` prepends the configured BOS token (for the greedy
    /// fallback this only happens for `▁`-style vocabularies, matching the historical behavior).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            match self.model {
                TokenizerModel::Greedy => {
                    if self.greedy_space_marker == '▁' {
                        ids.push(self.bos_token_id);
                    }
                }
                _ => ids.push(self.bos_token_id),
            }
        }
        self.encode_into(text, &mut ids);
        ids
    }

    /// Decode a single token to its best-effort text. Multi-byte characters split across tokens
    /// may appear as U+FFFD here; use [`DecodeState`] for streaming text.
    pub fn decode_token(&self, id: u32) -> String {
        match self.decode_piece(id) {
            DecodedToken::Text(s) => s,
            DecodedToken::Bytes(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            DecodedToken::Skip => String::new(),
        }
    }

    /// Decode a full token sequence to text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut state = DecodeState::for_sequence();
        let mut out = String::new();
        for &id in ids {
            out.push_str(&state.push_token(self, id));
        }
        out.push_str(&state.finish());
        out
    }

    fn decode_piece(&self, id: u32) -> DecodedToken {
        let Some(tok) = self.tokens.get(id as usize) else {
            return DecodedToken::Skip;
        };
        match self.model {
            TokenizerModel::Greedy => {
                if self.special_ids.contains(&id) {
                    return DecodedToken::Skip;
                }
                DecodedToken::Text(tok.replace('▁', " ").replace('Ġ', " ").replace('Ċ', "\n"))
            }
            TokenizerModel::Gpt2 => {
                if self.special_ids.contains(&id) {
                    return DecodedToken::Skip;
                }
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                DecodedToken::Bytes(bytes)
            }
            TokenizerModel::SentencePiece => {
                if self.special_ids.contains(&id) {
                    return DecodedToken::Skip;
                }
                if let Some(b) = parse_byte_token(tok) {
                    return DecodedToken::Bytes(vec![b]);
                }
                // Strip a single SentencePiece word marker to a space. (Legacy vocabularies may
                // still contain GPT-2-style `Ġ`/`Ċ` markers, which we translate as before.)
                let s = tok.replace('▁', " ").replace('Ġ', " ").replace('Ċ', "\n");
                DecodedToken::Bytes(s.into_bytes())
            }
        }
    }

    // --- encoding -----------------------------------------------------------------

    fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        if self.special_tokens.is_empty() {
            self.encode_plain(text, out, true);
            return;
        }
        let mut start = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            let rest = &text[i..];
            let mut matched = None;
            for (tok, id) in &self.special_tokens {
                if rest.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if start < i {
                    self.encode_plain(&text[start..i], out, start == 0);
                }
                out.push(id);
                i += len;
                start = i;
            } else {
                i += rest.chars().next().map(char::len_utf8).unwrap_or(1);
            }
        }
        if start < text.len() {
            self.encode_plain(&text[start..], out, start == 0);
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>, add_dummy_prefix: bool) {
        if text.is_empty() {
            return;
        }
        match self.model {
            TokenizerModel::Greedy => self.encode_greedy(text, out),
            TokenizerModel::Gpt2 => self.encode_gpt2(text, out),
            TokenizerModel::SentencePiece => self.encode_sentencepiece(text, out, add_dummy_prefix),
        }
    }

    /// Legacy greedy longest-match encoding (kept bit-for-bit compatible with earlier releases
    /// for vocabularies that do not declare a tokenizer model).
    fn encode_greedy(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = text
            .replace(' ', &self.greedy_space_marker.to_string())
            .replace('\n', "Ċ");
        let bytes = normalized.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut best: Option<(u32, usize)> = None;
            let max_end = (i + 32).min(bytes.len());
            for end in (i + 1..=max_end).rev() {
                if let Ok(slice) = std::str::from_utf8(&bytes[i..end]) {
                    if let Some(&id) = self.token_to_id.get(slice) {
                        best = Some((id, end - i));
                        break;
                    }
                }
            }
            if let Some((id, len)) = best {
                out.push(id);
                i += len;
            } else {
                let ch_len = normalized[i..]
                    .chars()
                    .next()
                    .map(char::len_utf8)
                    .unwrap_or(1);
                i += ch_len;
            }
        }
    }

    fn encode_gpt2(&self, text: &str, out: &mut Vec<u32>) {
        let chunks = match self.pretokenizer {
            PreTokenizer::Gpt2 => pretokenize_gpt2(text),
            PreTokenizer::Gpt4o => pretokenize_gpt4o(text),
        };
        for chunk in chunks {
            let mut syms = Vec::with_capacity(chunk.len());
            for &b in chunk.as_bytes() {
                let ch = self.byte_to_char[b as usize];
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    syms.push(id);
                } else if let Some(id) = self.byte_tokens[b as usize] {
                    syms.push(id);
                } else if let Some(unk) = self.unk_token_id {
                    syms.push(unk);
                }
            }
            out.extend(self.apply_bpe(syms));
        }
    }

    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<u32>, add_dummy_prefix: bool) {
        let normalized = self.normalize_sp(text, add_dummy_prefix);
        if normalized.is_empty() {
            return;
        }
        if !self.merges.is_empty() {
            let mut syms = Vec::new();
            for ch in normalized.chars() {
                let mut buf = [0u8; 4];
                let piece = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(piece) {
                    if !self.special_ids.contains(&id) {
                        syms.push(id);
                        continue;
                    }
                }
                self.push_fallback(piece.as_bytes(), &mut syms);
            }
            out.extend(self.apply_bpe(syms));
        } else if !self.scores.is_empty() {
            self.encode_unigram(&normalized, out);
        } else {
            self.encode_sp_greedy(&normalized, out);
        }
    }

    fn normalize_sp(&self, text: &str, add_dummy_prefix: bool) -> String {
        let mut s = String::with_capacity(text.len() + 3);
        if add_dummy_prefix && self.add_space_prefix && !text.is_empty() {
            s.push('▁');
        }
        for ch in text.chars() {
            if ch == ' ' {
                s.push('▁');
            } else {
                s.push(ch);
            }
        }
        s
    }

    /// SentencePiece without merges or scores: greedy longest-match over vocabulary pieces,
    /// with `<0xXX>` byte fallback for characters absent from the vocabulary.
    fn encode_sp_greedy(&self, norm: &str, out: &mut Vec<u32>) {
        let mut i = 0usize;
        while i < norm.len() {
            let ch = norm[i..].chars().next().unwrap();
            let ch_len = ch.len_utf8();
            let max_end = (i + 64).min(norm.len());
            let mut matched = None;
            for end in (i + ch_len..=max_end).rev() {
                if !norm.is_char_boundary(end) {
                    continue;
                }
                if let Some(&id) = self.token_to_id.get(&norm[i..end]) {
                    if !self.special_ids.contains(&id) {
                        matched = Some((id, end));
                        break;
                    }
                }
            }
            if let Some((id, end)) = matched {
                out.push(id);
                i = end;
            } else {
                self.push_fallback(&norm.as_bytes()[i..i + ch_len], out);
                i += ch_len;
            }
        }
    }

    /// Unigram Viterbi segmentation over the normalized string using `tokenizer.ggml.scores`.
    /// Characters that cannot be covered by a vocabulary piece fall back to `<0xXX>` byte
    /// pieces (or the unknown token) with a penalty so real pieces are preferred.
    fn encode_unigram(&self, norm: &str, out: &mut Vec<u32>) {
        const MAX_PIECE_CHARS: usize = 32;
        const BYTE_PENALTY: f32 = 10.0;
        const UNK_PENALTY: f32 = 1000.0;

        let mut bounds: Vec<usize> = norm.char_indices().map(|(i, _)| i).collect();
        bounds.push(norm.len());
        let n = bounds.len() - 1;
        let mut best = vec![f32::NEG_INFINITY; n + 1];
        let mut back = vec![(0usize, UnigramChoice::None); n + 1];
        best[0] = 0.0;

        for end in 1..=n {
            // Vocabulary pieces ending at char boundary `end`.
            let min_start = end.saturating_sub(MAX_PIECE_CHARS);
            for start in (min_start..end).rev() {
                if !best[start].is_finite() {
                    continue;
                }
                let piece = &norm[bounds[start]..bounds[end]];
                if let Some(&id) = self.token_to_id.get(piece) {
                    if self.special_ids.contains(&id) {
                        continue;
                    }
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    let cand = best[start] + score;
                    if cand > best[end] {
                        best[end] = cand;
                        back[end] = (start, UnigramChoice::Piece(id));
                    }
                }
            }

            // Fallback for a single character: byte tokens when available, else unknown token.
            let start = end - 1;
            if best[start].is_finite() {
                let ch = &norm[bounds[start]..bounds[end]];
                let mut byte_ids = Vec::new();
                let mut all_bytes = true;
                for &b in ch.as_bytes() {
                    match self.byte_tokens[b as usize] {
                        Some(id) => byte_ids.push(id),
                        None => {
                            all_bytes = false;
                            break;
                        }
                    }
                }
                if all_bytes && !byte_ids.is_empty() {
                    let cand = best[start] - BYTE_PENALTY * byte_ids.len() as f32;
                    if cand > best[end] {
                        best[end] = cand;
                        back[end] = (start, UnigramChoice::ByteFallback(byte_ids));
                    }
                } else if let Some(unk) = self.unk_token_id {
                    let cand = best[start] - UNK_PENALTY;
                    if cand > best[end] {
                        best[end] = cand;
                        back[end] = (start, UnigramChoice::Piece(unk));
                    }
                } else {
                    // No byte pieces and no unknown token: skip the character so the rest of
                    // the input still encodes.
                    let cand = best[start] - UNK_PENALTY;
                    if cand > best[end] {
                        best[end] = cand;
                        back[end] = (start, UnigramChoice::Skip);
                    }
                }
            }
        }

        // Backtrack from the last reachable position (every position is reachable while `best[0]`
        // is finite, so this only guards the degenerate empty/zero-step case).
        let mut rev: Vec<Vec<u32>> = Vec::new();
        let mut pos = (0..=n).rev().find(|&i| best[i].is_finite()).unwrap_or(0);
        while pos > 0 {
            let (start, choice) = back[pos].clone();
            match choice {
                UnigramChoice::Piece(id) => {
                    rev.push(vec![id]);
                    pos = start;
                }
                UnigramChoice::ByteFallback(ids) => {
                    rev.push(ids);
                    pos = start;
                }
                UnigramChoice::Skip => pos = start,
                UnigramChoice::None => break,
            }
        }
        for group in rev.into_iter().rev() {
            out.extend(group);
        }
    }

    /// Append `<0xXX>` byte tokens for each byte of `bytes`; falls back to the unknown token if
    /// the vocabulary lacks a byte piece.
    fn push_fallback(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if self.byte_fallback {
            let mut tmp = Vec::with_capacity(bytes.len());
            let mut ok = true;
            for &b in bytes {
                match self.byte_tokens[b as usize] {
                    Some(id) => tmp.push(id),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                out.extend(tmp);
                return;
            }
        }
        if let Some(unk) = self.unk_token_id {
            out.push(unk);
        }
    }

    /// Standard BPE: repeatedly apply the lowest-rank merge available among adjacent symbols.
    fn apply_bpe(&self, mut syms: Vec<u32>) -> Vec<u32> {
        while syms.len() >= 2 {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.is_none_or(|(best_rank, _, _)| rank < best_rank) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            match best {
                Some((_, pos, merged)) => {
                    syms[pos] = merged;
                    syms.remove(pos + 1);
                }
                None => break,
            }
        }
        syms
    }
}

fn int_value(v: &MetadataValue) -> Option<i64> {
    match v {
        MetadataValue::Uint8(x) => Some(*x as i64),
        MetadataValue::Int8(x) => Some(*x as i64),
        MetadataValue::Uint16(x) => Some(*x as i64),
        MetadataValue::Int16(x) => Some(*x as i64),
        MetadataValue::Uint32(x) => Some(*x as i64),
        MetadataValue::Int32(x) => Some(*x as i64),
        MetadataValue::Uint64(x) => i64::try_from(*x).ok(),
        MetadataValue::Int64(x) => Some(*x),
        _ => None,
    }
}

fn float_value(v: &MetadataValue) -> Option<f32> {
    match v {
        MetadataValue::Float32(x) => Some(*x),
        MetadataValue::Float64(x) => Some(*x as f32),
        _ => None,
    }
}

/// GPT-2 pre-tokenization: split text into chunks (contractions, optional leading space +
/// letters / digits / punctuation run, or a whitespace run) before byte-level BPE. This is a
/// hand-written equivalent of GPT-2's split regex using `char::is_alphabetic`/`is_numeric`
/// instead of Unicode `\p{L}`/`\p{N}` classes (no regex dependency).
fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = chars[i].0;
        let c = chars[i].1;

        // Contractions: 's 't 're 've 'm 'll 'd (ASCII, case-insensitive suffix).
        if c == '\'' && i + 1 < n {
            let rest: String = chars[i + 1..]
                .iter()
                .take(2)
                .map(|(_, ch)| ch.to_ascii_lowercase())
                .collect();
            let take = if rest.starts_with("ll") || rest.starts_with("re") || rest.starts_with("ve")
            {
                3
            } else if rest.starts_with('s')
                || rest.starts_with('t')
                || rest.starts_with('m')
                || rest.starts_with('d')
            {
                2
            } else {
                0
            };
            if take > 0 {
                let end = chars.get(i + take).map(|(b, _)| *b).unwrap_or(text.len());
                chunks.push(&text[start..end]);
                i += take;
                continue;
            }
        }

        // Optional single space attaches to a following non-whitespace run.
        let mut j = i;
        if c == ' ' && i + 1 < n && !chars[i + 1].1.is_whitespace() {
            j = i + 1;
        }
        let cj = chars[j].1;
        let end_idx;
        if !cj.is_whitespace() {
            let pred: fn(char) -> bool = if cj.is_alphabetic() {
                char::is_alphabetic
            } else if cj.is_numeric() {
                char::is_numeric
            } else {
                |ch: char| !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric()
            };
            let mut k = j + 1;
            while k < n && pred(chars[k].1) {
                k += 1;
            }
            end_idx = k;
        } else {
            let mut k = i + 1;
            while k < n && chars[k].1.is_whitespace() {
                k += 1;
            }
            end_idx = k;
        }
        let end = chars.get(end_idx).map(|(b, _)| *b).unwrap_or(text.len());
        chunks.push(&text[start..end]);
        i = end_idx;
    }
    chunks
}

/// Character class for `\p{L}` (letters) in the GPT-4o pre-tokenizer, approximated with
/// `char::is_alphabetic` (which also covers Unicode `Other_Alphabetic` marks).
fn gpt4o_is_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// Character class for `[^\s\p{L}\p{N}]` in the GPT-4o pre-tokenizer: punctuation/symbols.
fn gpt4o_is_punct(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

/// GPT-4o (`o200k_base`) pre-tokenization split, matching tokenizer.json's regex:
///
/// ```text
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// |\p{N}{1,3}
/// | ?[^\s\p{L}\p{N}]+[\r\n/]*
/// |\s*[\r\n]+
/// |\s+(?!\S)
/// |\s+
/// ```
///
/// The two letter alternatives together accept any maximal letter run (with an optional single
/// preceding non-letter/non-digit/non-newline character and an optional ASCII contraction suffix).
fn pretokenize_gpt4o(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;
    let byte_at = |idx: usize| -> usize { chars.get(idx).map(|(b, _)| *b).unwrap_or(text.len()) };
    while i < n {
        let c = chars[i].1;
        let mut end_idx: Option<usize> = None;

        // Alternatives 1 & 2: `[^\r\n\p{L}\p{N}]?` + letter run + optional contraction suffix.
        let letter_start = if gpt4o_is_letter(c) {
            Some(i)
        } else if c != '\r'
            && c != '\n'
            && !c.is_numeric()
            && i + 1 < n
            && gpt4o_is_letter(chars[i + 1].1)
        {
            Some(i + 1)
        } else {
            None
        };
        if let Some(start) = letter_start {
            let mut k = start;
            while k < n && gpt4o_is_letter(chars[k].1) {
                k += 1;
            }
            if k > start {
                if k < n && chars[k].1 == '\'' {
                    let rest: String = chars[k + 1..]
                        .iter()
                        .take(2)
                        .map(|(_, ch)| ch.to_ascii_lowercase())
                        .collect();
                    let take = if rest.starts_with("re")
                        || rest.starts_with("ve")
                        || rest.starts_with("ll")
                    {
                        2
                    } else if rest.starts_with('s')
                        || rest.starts_with('t')
                        || rest.starts_with('m')
                        || rest.starts_with('d')
                    {
                        1
                    } else {
                        0
                    };
                    if take > 0 {
                        k += 1 + take;
                    }
                }
                end_idx = Some(k);
            }
        }

        // Alternative 3: `\p{N}{1,3}`.
        if end_idx.is_none() && c.is_numeric() {
            let mut k = i;
            while k < n && k - i < 3 && chars[k].1.is_numeric() {
                k += 1;
            }
            end_idx = Some(k);
        }

        // Alternative 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`.
        if end_idx.is_none() {
            let mut j = i;
            if chars[j].1 == ' ' && j + 1 < n && gpt4o_is_punct(chars[j + 1].1) {
                j += 1;
            }
            if gpt4o_is_punct(chars[j].1) {
                let mut k = j;
                while k < n && gpt4o_is_punct(chars[k].1) {
                    k += 1;
                }
                while k < n && matches!(chars[k].1, '\r' | '\n' | '/') {
                    k += 1;
                }
                end_idx = Some(k);
            }
        }

        // Alternative 5: `\s*[\r\n]+` (greedy backtracking up to the final newline of the
        // whitespace run; trailing spaces after that newline stay for the next chunk).
        if end_idx.is_none() && c.is_whitespace() {
            let mut run_end = i;
            while run_end < n && chars[run_end].1.is_whitespace() {
                run_end += 1;
            }
            if let Some(last_nl) = (i..run_end)
                .rev()
                .find(|&k| matches!(chars[k].1, '\r' | '\n'))
            {
                end_idx = Some(last_nl + 1);
            }
        }

        // Alternative 6: `\s+(?!\S)` — a greedy whitespace run that is not directly followed
        // by a non-whitespace character; PCRE backtracking gives up its final character when
        // the run is followed by non-whitespace, provided at least two characters were matched.
        if end_idx.is_none() && c.is_whitespace() {
            let mut run_end = i;
            while run_end < n && chars[run_end].1.is_whitespace() {
                run_end += 1;
            }
            let take = if run_end == n {
                run_end - i
            } else if run_end - i >= 2 {
                run_end - i - 1
            } else {
                0
            };
            if take > 0 {
                end_idx = Some(i + take);
            }
        }

        // Alternative 7: `\s+` (maximal whitespace run).
        if end_idx.is_none() && c.is_whitespace() {
            let mut k = i;
            while k < n && chars[k].1.is_whitespace() {
                k += 1;
            }
            end_idx = Some(k);
        }

        let k = end_idx.unwrap_or(i + 1).max(i + 1);
        let start_byte = chars[i].0;
        let end_byte = byte_at(k);
        chunks.push(&text[start_byte..end_byte]);
        i = k;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct VocabSpec {
        model: Option<&'static str>,
        tokens: Vec<String>,
        types: Vec<u32>,
        merges: Vec<String>,
        scores: Option<Vec<f32>>,
        add_space_prefix: Option<bool>,
        bos: u32,
        eos: u32,
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
        push_str(buf, key);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(val));
    }

    fn kv_str_array(buf: &mut Vec<u8>, key: &str, items: &[String]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // of string
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            push_str(buf, it);
        }
    }

    fn kv_u32_array(buf: &mut Vec<u8>, key: &str, items: &[u32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &it in items {
            buf.extend_from_slice(&it.to_le_bytes());
        }
    }

    fn kv_f32_array(buf: &mut Vec<u8>, key: &str, items: &[f32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &it in items {
            buf.extend_from_slice(&it.to_le_bytes());
        }
    }

    /// Write `spec` as a metadata-only GGUF v3 file, load a tokenizer from it through the same
    /// path real models use (`ModelConfig::from_gguf` + `GgufTokenizer::from_gguf`), then delete
    /// the temp file once the mmap is dropped.
    fn make_tokenizer(spec: VocabSpec) -> GgufTokenizer {
        let mut kv_count = 9u64; // base config + tokens + bos/eos
        if spec.model.is_some() {
            kv_count += 1;
        }
        if !spec.types.is_empty() {
            kv_count += 1;
        }
        if !spec.merges.is_empty() {
            kv_count += 1;
        }
        if spec.scores.is_some() {
            kv_count += 1;
        }
        if spec.add_space_prefix.is_some() {
            kv_count += 1;
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&kv_count.to_le_bytes());

        kv_str(&mut buf, "general.architecture", "llama");
        kv_u32(&mut buf, "llama.block_count", 1);
        kv_u32(&mut buf, "llama.embedding_length", 8);
        kv_u32(&mut buf, "llama.feed_forward_length", 16);
        kv_u32(&mut buf, "llama.attention.head_count", 2);
        kv_u32(&mut buf, "llama.context_length", 64);
        kv_str_array(&mut buf, "tokenizer.ggml.tokens", &spec.tokens);
        kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", spec.bos);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", spec.eos);
        if let Some(model) = spec.model {
            kv_str(&mut buf, "tokenizer.ggml.model", model);
        }
        if !spec.types.is_empty() {
            kv_u32_array(&mut buf, "tokenizer.ggml.token_type", &spec.types);
        }
        if !spec.merges.is_empty() {
            kv_str_array(&mut buf, "tokenizer.ggml.merges", &spec.merges);
        }
        if let Some(scores) = &spec.scores {
            kv_f32_array(&mut buf, "tokenizer.ggml.scores", scores);
        }
        if let Some(flag) = spec.add_space_prefix {
            kv_bool(&mut buf, "tokenizer.ggml.add_space_prefix", flag);
        }

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "airtier_tokenizer_test_{}_{}.gguf",
            std::process::id(),
            n
        ));
        std::fs::write(&path, &buf).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelConfig::from_gguf(&gguf).unwrap();
        let tokenizer = GgufTokenizer::from_gguf(&gguf, &config);
        drop(gguf);
        let _ = std::fs::remove_file(&path);
        tokenizer
    }

    fn id_of(tokens: &[String], piece: &str) -> u32 {
        tokens
            .iter()
            .position(|t| t == piece)
            .unwrap_or_else(|| panic!("missing token {piece:?}")) as u32
    }

    // --- GPT-2 byte-level BPE ------------------------------------------------------

    /// 256 single-byte pieces over the GPT-2 byte alphabet, ids 1..=256, plus control id 0.
    fn gpt2_tokens() -> Vec<String> {
        let table = gpt2_byte_to_char();
        let mut tokens = vec!["<|endoftext|>".to_string()];
        for &ch in table.iter() {
            tokens.push(ch.to_string());
        }
        tokens
    }

    fn gpt2_spec(merges: Vec<String>, extra: &[&str]) -> VocabSpec {
        let mut tokens = gpt2_tokens();
        for piece in extra {
            tokens.push((*piece).to_string());
        }
        let mut types = vec![1u32; tokens.len()];
        types[0] = 3; // control
        VocabSpec {
            model: Some("gpt2"),
            tokens,
            types,
            merges,
            scores: None,
            add_space_prefix: None,
            bos: 0,
            eos: 0,
        }
    }

    #[test]
    fn gpt2_bpe_applies_lowest_rank_merge_first() {
        // "b c" (rank 0) must win over "a b" (rank 1) even though it is further right; the
        // intermediate "bc" then merges with "a" via "a bc" (rank 2) into "abc". A leftmost-first
        // or wrong-rank implementation would get stuck at [ab, c] / [a, bc] instead of "abc".
        let tok = make_tokenizer(gpt2_spec(
            vec!["b c".into(), "a b".into(), "a bc".into()],
            &["ab", "bc", "abc"],
        ));
        assert_eq!(tok.model(), TokenizerModel::Gpt2);
        let base = gpt2_tokens().len() as u32;
        let ab = base;
        let bc = base + 1;
        let abc = base + 2;

        assert_eq!(tok.encode("abc", false), vec![abc]);
        assert_eq!(tok.encode("ab", false), vec![ab]);
        assert_eq!(tok.encode("bc", false), vec![bc]);
        assert_eq!(tok.decode(&[abc]), "abc");
        assert_eq!(tok.decode(&[ab, bc]), "abbc");
    }

    #[test]
    fn gpt2_merges_do_not_cross_pretokenizer_boundaries() {
        // "hi there" pretokenizes into ["hi", " there"]. The cross-boundary merge "i Ġ" must
        // never fire; within-chunk merging still works (" all" -> "Ġall").
        let tok = make_tokenizer(gpt2_spec(
            vec!["Ġ a".into(), "Ġa l".into(), "Ġal l".into(), "i Ġ".into()],
            &["Ġa", "Ġal", "Ġall", "iĠ"],
        ));
        let ids = tok.encode("hi there", false);
        let base = gpt2_tokens().len() as u32;
        assert!(
            !ids.contains(&(base + 3)),
            "cross-chunk merge iĠ must not fire: {ids:?}"
        );
        assert_eq!(tok.decode(&ids), "hi there");

        let ids = tok.encode(" all", false);
        assert_eq!(ids, vec![base + 2], "within-chunk merges still apply");
        assert_eq!(tok.decode(&ids), " all");
    }

    #[test]
    fn gpt2_splits_multibyte_utf8_across_tokens_and_decodes_incrementally() {
        let tok = make_tokenizer(gpt2_spec(vec![], &[]));
        // Emoji U+1F642 is F0 9F 99 82: four byte tokens, none valid UTF-8 alone.
        let ids = tok.encode("🙂", false);
        assert_eq!(ids.len(), 4);
        let mut st = DecodeState::new();
        assert_eq!(st.push_token(&tok, ids[0]), "");
        assert_eq!(st.push_token(&tok, ids[1]), "");
        assert_eq!(st.push_token(&tok, ids[2]), "");
        assert!(
            !st.is_empty(),
            "three bytes of a 4-byte sequence are pending"
        );
        assert_eq!(st.push_token(&tok, ids[3]), "🙂");
        assert!(st.is_empty());
        assert_eq!(tok.decode(&ids), "🙂");

        // CJK + emoji surrounded by text round-trips exactly through the incremental decoder.
        let text = "hi 你好 🙂 ok";
        let ids = tok.encode(text, false);
        assert_eq!(tok.decode(&ids), text);
        let mut st = DecodeState::new();
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&st.push_token(&tok, id));
        }
        out.push_str(&st.finish());
        assert_eq!(out, text);

        // A lone invalid byte token (0xFF, id 1 + 255) becomes U+FFFD instead of being dropped
        // or panicking, and truncating a stream mid-character flushes U+FFFD via finish().
        assert_eq!(tok.decode(&[1 + 0xFF]), "\u{FFFD}");
        let emoji_ids = tok.encode("🙂", false);
        let mut st = DecodeState::new();
        assert_eq!(st.push_token(&tok, emoji_ids[0]), "");
        assert_eq!(st.finish(), "\u{FFFD}");
        assert!(st.is_empty());
    }

    #[test]
    fn gpt2_special_tokens_are_atomic_and_not_rendered() {
        let tok = make_tokenizer(gpt2_spec(vec![], &[]));
        let ids = tok.encode("hello<|endoftext|>world", false);
        assert_eq!(ids.len(), 5 + 1 + 5);
        assert_eq!(ids[5], 0);
        assert!(tok.is_special(0));
        // Control tokens are skipped by the decoder.
        assert_eq!(tok.decode(&ids), "helloworld");
        // add_bos prepends the configured BOS id, which decoding skips again.
        let with_bos = tok.encode("hi", true);
        assert_eq!(with_bos[0], 0);
        assert_eq!(tok.decode(&with_bos), "hi");
    }

    // --- SentencePiece BPE with byte fallback --------------------------------------

    fn sp_bpe_tokens() -> Vec<String> {
        let mut tokens: Vec<String> = vec![
            "<unk>".into(),
            "<s>".into(),
            "</s>".into(),
            "<|im_start|>".into(),
            "▁".into(),
            "h".into(),
            "e".into(),
            "l".into(),
            "o".into(),
            "w".into(),
            "r".into(),
            "d".into(),
            "▁h".into(),
            "▁he".into(),
            "▁hel".into(),
            "▁hell".into(),
            "▁hello".into(),
            "▁w".into(),
            "▁wo".into(),
            "▁wor".into(),
            "▁worl".into(),
            "▁world".into(),
        ];
        for b in 0..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
        }
        tokens
    }

    fn sp_bpe_spec(add_space_prefix: Option<bool>) -> VocabSpec {
        let tokens = sp_bpe_tokens();
        let mut types = vec![1u32; tokens.len()];
        types[0] = 2; // unknown
        types[1] = 3; // control
        types[2] = 3; // control
        types[3] = 4; // user-defined
        for t in types.iter_mut().skip(22) {
            *t = 6; // BYTE
        }
        VocabSpec {
            model: Some("llama"),
            tokens,
            types,
            merges: vec![
                "▁ h".into(),
                "▁h e".into(),
                "▁he l".into(),
                "▁hel l".into(),
                "▁hell o".into(),
                "▁ w".into(),
                "▁w o".into(),
                "▁wo r".into(),
                "▁wor l".into(),
                "▁worl d".into(),
            ],
            scores: None,
            add_space_prefix,
            bos: 1,
            eos: 2,
        }
    }

    #[test]
    fn sentencepiece_bpe_merges_spaces_and_strips_dummy_prefix() {
        let tokens = sp_bpe_tokens();
        let tok = make_tokenizer(sp_bpe_spec(None));
        assert_eq!(tok.model(), TokenizerModel::SentencePiece);

        let ids = tok.encode("hello world", false);
        assert_eq!(
            ids,
            vec![id_of(&tokens, "▁hello"), id_of(&tokens, "▁world")]
        );
        assert_eq!(tok.decode(&ids), "hello world");

        // Sequence decoding strips the dummy prefix on the first piece only.
        let mut st = DecodeState::for_sequence();
        let a = st.push_token(&tok, ids[0]);
        let b = st.push_token(&tok, ids[1]);
        assert_eq!((a.as_str(), b.as_str()), ("hello", " world"));

        // Generation continuations keep the leading space: a first sampled `▁world` after the
        // prompt must stream as " world", not "world".
        let mut cont = DecodeState::new();
        assert_eq!(cont.push_token(&tok, id_of(&tokens, "▁world")), " world");
        let mut cont2 = DecodeState::new();
        assert_eq!(cont2.push_token(&tok, ids[0]), " hello");

        // A genuine leading space survives as an extra `▁`, so round-trip is exact.
        assert_eq!(tok.decode(&tok.encode("  hi", false)), "  hi");

        // add_bos prepends <s> and decoding skips control tokens.
        let ids = tok.encode("hello", true);
        assert_eq!(ids[0], 1);
        assert_eq!(tok.decode(&ids), "hello");

        // add_space_prefix=false disables the dummy `▁`: "hello" no longer starts with ▁.
        let no_prefix = make_tokenizer(sp_bpe_spec(Some(false)));
        let ids = no_prefix.encode("hello", false);
        assert_ne!(ids.first(), Some(&id_of(&tokens, "▁hello")));
        assert_eq!(no_prefix.decode(&ids), "hello");
    }

    #[test]
    fn sentencepiece_byte_fallback_handles_cjk_and_emoji() {
        let tokens = sp_bpe_tokens();
        let tok = make_tokenizer(sp_bpe_spec(None));
        let ids = tok.encode("你好", false);
        // Leading dummy ▁ piece, then 3 byte-fallback tokens per CJK character.
        assert_eq!(ids[0], id_of(&tokens, "▁"));
        assert_eq!(ids.len(), 1 + 6);
        assert_eq!(ids[1], id_of(&tokens, "<0xE4>"));
        assert_eq!(ids[2], id_of(&tokens, "<0xBD>"));
        assert_eq!(ids[3], id_of(&tokens, "<0xA0>"));

        // Byte fallback emits individual bytes; the incremental decoder holds partial UTF-8.
        let mut st = DecodeState::for_sequence();
        assert_eq!(st.push_token(&tok, ids[0]), ""); // dummy prefix stripped
        assert_eq!(st.push_token(&tok, ids[1]), "");
        assert_eq!(st.push_token(&tok, ids[2]), "");
        assert_eq!(st.push_token(&tok, ids[3]), "你");
        assert_eq!(st.push_token(&tok, ids[4]), "");
        assert_eq!(st.push_token(&tok, ids[5]), "");
        assert_eq!(st.push_token(&tok, ids[6]), "好");
        assert_eq!(tok.decode(&ids), "你好");

        let text = "hello 你好 🙂";
        let ids = tok.encode(text, false);
        assert_eq!(tok.decode(&ids), text);
        let emoji_ids = tok.encode("🙂", false);
        assert_eq!(emoji_ids.len(), 1 + 4);
        assert_eq!(tok.decode(&emoji_ids), "🙂");
    }

    #[test]
    fn sentencepiece_special_tokens_split_and_are_not_rendered() {
        let tokens = sp_bpe_tokens();
        let tok = make_tokenizer(sp_bpe_spec(None));
        let special = id_of(&tokens, "<|im_start|>");
        let ids = tok.encode("hello <|im_start|> world", false);
        assert!(ids.contains(&special));
        assert_eq!(ids.iter().filter(|&&id| id == special).count(), 1);
        // The special splits encoding without injecting a spurious space or marker.
        assert_eq!(tok.decode(&ids), "hello  world");
        // Control ids decode to nothing.
        assert_eq!(tok.decode(&[tok.eos_token_id]), "");
        // Mid-word special stays glued to the surrounding text.
        let ids = tok.encode("hi<|im_start|>there", false);
        assert!(ids.contains(&special));
        assert_eq!(tok.decode(&ids), "hithere");
    }

    // --- SentencePiece Unigram -----------------------------------------------------

    fn sp_unigram_tokens() -> Vec<String> {
        let mut tokens: Vec<String> = vec![
            "<unk>".into(),
            "<s>".into(),
            "</s>".into(),
            "▁".into(),
            "▁h".into(),
            "▁he".into(),
            "▁hel".into(),
            "▁hello".into(),
            "h".into(),
            "e".into(),
            "l".into(),
            "o".into(),
            "he".into(),
            "ll".into(),
            "lo".into(),
            "hel".into(),
            "hello".into(),
        ];
        for b in 0..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
        }
        tokens
    }

    fn sp_unigram_spec() -> VocabSpec {
        let tokens = sp_unigram_tokens();
        let mut scores: Vec<f32> = vec![
            0.0, 0.0, 0.0,  // specials
            -1.0, // ▁
            -2.0, // ▁h
            -1.0, // ▁he
            -2.5, // ▁hel
            -4.0, // ▁hello
            -3.0, -3.0, -3.0, -3.0, // h e l o
            -5.0, // he
            -4.0, // ll
            -4.0, // lo
            -4.5, // hel
            -6.0, // hello
        ];
        scores.resize(tokens.len(), 0.0);
        let mut types = vec![1u32; tokens.len()];
        types[0] = 2;
        types[1] = 3;
        types[2] = 3;
        for t in types.iter_mut().skip(17) {
            *t = 6;
        }
        VocabSpec {
            model: Some("llama"),
            tokens,
            types,
            merges: vec![],
            scores: Some(scores),
            add_space_prefix: None,
            bos: 1,
            eos: 2,
        }
    }

    #[test]
    fn sentencepiece_unigram_viterbi_picks_the_best_scoring_segmentation() {
        let tokens = sp_unigram_tokens();
        let tok = make_tokenizer(sp_unigram_spec());
        // "▁hello" alone scores -4.0; "▁he"+"ll"+"lo" = -9.0, so the single piece wins.
        assert_eq!(tok.encode("hello", false), vec![id_of(&tokens, "▁hello")]);
        // "▁hello"+"hello" = -10.0 beats every other segmentation.
        assert_eq!(
            tok.encode("hellohello", false),
            vec![id_of(&tokens, "▁hello"), id_of(&tokens, "hello")]
        );
        // Unseen emoji fall back to `<0xXX>` byte pieces and decode intact.
        let ids = tok.encode("🙂", false);
        assert_eq!(ids.len(), 1 + 4);
        assert_eq!(tok.decode(&ids), "🙂");
        let mut st = DecodeState::for_sequence();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&st.push_token(&tok, id));
        }
        assert_eq!(streamed, "🙂");
        assert_eq!(tok.decode(&tok.encode("你好", false)), "你好");
        // Control tokens stay skipped in Unigram mode too.
        assert_eq!(tok.decode(&[1]), "");
        assert_eq!(tok.decode(&tok.encode("hello", true)), "hello");
    }

    // --- legacy greedy fallback ----------------------------------------------------

    #[test]
    fn greedy_fallback_preserves_legacy_encoding() {
        let tokens: Vec<String> = ["<unk>", "<s>", "</s>", "▁", "a", "b", "ab"]
            .into_iter()
            .map(String::from)
            .collect();
        let types = vec![2, 3, 3, 1, 1, 1, 1];
        let spec = VocabSpec {
            model: None,
            tokens: tokens.clone(),
            types,
            merges: vec![],
            scores: None,
            add_space_prefix: None,
            bos: 1,
            eos: 2,
        };
        let tok = make_tokenizer(spec);
        assert_eq!(tok.model(), TokenizerModel::Greedy);
        // No `tokenizer.ggml.model`: greedy longest-match with ▁ space marker and BOS.
        let ids = tok.encode("ab a", true);
        assert_eq!(
            ids,
            vec![
                1,
                id_of(&tokens, "ab"),
                id_of(&tokens, "▁"),
                id_of(&tokens, "a")
            ]
        );
        assert_eq!(tok.decode(&ids), "ab a");
        // Decoding a control token yields nothing.
        assert_eq!(tok.decode(&[1]), "");
    }

    #[test]
    fn sentencepiece_unigram_skips_unencodable_chars_without_unk_or_byte_pieces() {
        let tokens: Vec<String> = ["▁", "a", "b"].into_iter().map(String::from).collect();
        let spec = VocabSpec {
            model: Some("llama"),
            tokens: tokens.clone(),
            types: vec![],
            merges: vec![],
            scores: Some(vec![-1.0, -1.0, -1.0]),
            add_space_prefix: None,
            bos: 0,
            eos: 0,
        };
        let tok = make_tokenizer(spec);
        // '?' has no piece, no byte token and no <unk>: it is skipped, not fatal to the rest.
        let ids = tok.encode("a?b", false);
        assert_eq!(ids, vec![0, 1, 2]);
        assert_eq!(tok.decode(&ids), "ab");
    }
}
