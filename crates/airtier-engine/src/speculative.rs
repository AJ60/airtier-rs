use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Zero-VRAM **Prompt-Lookup / N-gram Speculative Drafter**.
///
/// Ideal for long coding & agentic loops where variable names, file paths, JSON keys, and tool
/// outputs frequently repeat earlier context. Matches the trailing `n`-gram of the current token
/// sequence against previous occurrences and proposes up to `max_draft` continuation tokens.
#[derive(Debug, Clone)]
pub struct NgramDrafter {
    pub ngram_size: usize,
    pub max_draft: usize,
    /// Maps hash of `ngram_size` tokens -> most recent ending index in history.
    table: HashMap<u64, usize>,
}

impl NgramDrafter {
    pub fn new(ngram_size: usize, max_draft: usize) -> Self {
        Self {
            ngram_size: ngram_size.max(2),
            max_draft: max_draft.max(1),
            table: HashMap::new(),
        }
    }

    fn hash_slice(slice: &[u32]) -> u64 {
        let mut h = DefaultHasher::new();
        slice.hash(&mut h);
        h.finish()
    }

    /// Rebuild index over `history` (excluding the trailing query window).
    pub fn index(&mut self, history: &[u32]) {
        self.table.clear();
        if history.len() <= self.ngram_size {
            return;
        }
        let limit = history.len() - self.ngram_size;
        for i in 0..limit {
            let h = Self::hash_slice(&history[i..i + self.ngram_size]);
            self.table.insert(h, i + self.ngram_size);
        }
    }

    /// Propose up to `max_draft` tokens following the most recent matching n-gram suffix.
    pub fn propose(&self, history: &[u32]) -> Vec<u32> {
        if history.len() < self.ngram_size {
            return Vec::new();
        }
        let tail = &history[history.len() - self.ngram_size..];
        let h = Self::hash_slice(tail);
        let Some(&next_idx) = self.table.get(&h) else {
            return Vec::new();
        };
        let end = (next_idx + self.max_draft).min(history.len().saturating_sub(1));
        if next_idx >= end {
            return Vec::new();
        }
        history[next_idx..end].to_vec()
    }
}

/// Statistics tracked across a speculative decoding run.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeStats {
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub rounds: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.drafted_tokens as f64
        }
    }
}

/// Verify drafted tokens greedily against target predictions (exact greedy equivalence).
///
/// `target_preds[i]` is the target model's argmax token **after** consuming `draft[..i]`.
/// Returns `(emitted_tokens, accepted_count)`.
pub fn verify_draft_greedy(draft: &[u32], target_preds: &[u32]) -> (Vec<u32>, usize) {
    let mut emitted = Vec::with_capacity(draft.len() + 1);
    let mut accepted = 0usize;
    for (i, &d_tok) in draft.iter().enumerate() {
        let Some(&t_tok) = target_preds.get(i) else {
            break;
        };
        if d_tok == t_tok {
            emitted.push(d_tok);
            accepted += 1;
        } else {
            // Exact correction token from target model on first mismatch.
            emitted.push(t_tok);
            return (emitted, accepted);
        }
    }
    // All draft tokens matched! Append bonus token from target model if provided.
    if let Some(&bonus) = target_preds.get(draft.len()) {
        emitted.push(bonus);
    }
    (emitted, accepted)
}

/// Deterministic multi-head hash index for **PLE n-gram embedding tables** (Qwen4Exp / Flash-Next).
#[inline]
pub fn ple_ngram_hash(tokens: &[u32], head_seed: u64, head_vocab_size: u64) -> u64 {
    let mut h = head_seed;
    for &t in tokens {
        h = h
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((t as u64).wrapping_add(1));
        h ^= h >> 27;
    }
    if head_vocab_size == 0 {
        0
    } else {
        h % head_vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_drafter_proposes_repeated_pattern() {
        let mut drafter = NgramDrafter::new(3, 4);
        // Pattern: [10, 20, 30] -> [40, 50, 60, 70]
        let history = vec![1, 2, 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30];
        drafter.index(&history);
        let draft = drafter.propose(&history);
        assert_eq!(draft, vec![40, 50, 60, 70]);
    }

    #[test]
    fn verify_draft_greedy_accepts_prefix_and_corrects_mismatch() {
        let draft = [10u32, 20, 30, 40];
        let target = [10u32, 20, 99, 40];
        let (emitted, accepted) = verify_draft_greedy(&draft, &target);
        assert_eq!(accepted, 2);
        assert_eq!(emitted, vec![10, 20, 99]);
    }

    #[test]
    fn verify_draft_greedy_appends_bonus_when_all_match() {
        let draft = [10u32, 20, 30];
        let target = [10u32, 20, 30, 40];
        let (emitted, accepted) = verify_draft_greedy(&draft, &target);
        assert_eq!(accepted, 3);
        assert_eq!(emitted, vec![10, 20, 30, 40]);
    }

    #[test]
    fn ple_ngram_hash_is_bounded_and_deterministic() {
        let h1 = ple_ngram_hash(&[100, 200, 300], 0x1234, 1_000_003);
        let h2 = ple_ngram_hash(&[100, 200, 300], 0x1234, 1_000_003);
        let h3 = ple_ngram_hash(&[100, 200, 301], 0x1234, 1_000_003);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert!(h1 < 1_000_003);
    }
}
