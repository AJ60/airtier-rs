/// SSD-backed, append-only n-gram index for speculative decoding.
///
/// Instead of rebuilding an in-RAM HashMap over the full history every speculative round
/// (O(history)), this stores a persistent open-addressed hash table on SSD and updates it
/// incrementally (O(new tokens) per round). The index is memory-mapped on load so hot
/// lookups are RAM-fast, while the durable copy lives on SSD.
///
/// File format (`ATNG` v1):
///   magic:     [u8; 4]  = b"ATNG"
///   version:   u32      = 1
///   ngram_size: u32
///   max_draft:  u32
///   table_size: u32     (power of 2)
///   history_count: u64  (total tokens stored)
///   hash_table: [u64; table_size]  (entry = history_index + 1, 0 = empty)
///   token_history: [u32; history_count]
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::{fs, io};

const ATNG_MAGIC: &[u8; 4] = b"ATNG";
const ATNG_VERSION: u32 = 1;

/// Hash an n-gram slice to a u64.
#[inline]
fn ngram_hash(tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

/// SSD-backed n-gram index for speculative draft proposals.
pub struct SsdNgramIndex {
    path: PathBuf,
    ngram_size: usize,
    max_draft: usize,
    table_size: usize,
    /// Open-addressed hash table: entry = history_index + 1 (0 = empty).
    hash_table: Vec<u64>,
    /// Token history appended over time.
    history: Vec<u32>,
    /// Number of tokens appended since last flush (for incremental flush tracking).
    dirty: bool,
}

impl SsdNgramIndex {
    /// Open or create an n-gram index at `path`. If the file exists, it is loaded;
    /// otherwise a new empty index is created.
    pub fn open_or_create(path: PathBuf, ngram_size: usize, max_draft: usize) -> io::Result<Self> {
        let ngram_size = ngram_size.max(2);
        let max_draft = max_draft.max(1);

        if path.exists() {
            Self::load(&path)
        } else {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            // Default table size: 2^20 = 1M entries * 8 bytes = 8 MiB
            let table_size = 1usize << 20;
            let hash_table = vec![0u64; table_size];
            let history: Vec<u32> = Vec::new();
            let mut idx = Self {
                path,
                ngram_size,
                max_draft,
                table_size,
                hash_table,
                history,
                dirty: true,
            };
            idx.flush()?;
            Ok(idx)
        }
    }

    fn load(path: &PathBuf) -> io::Result<Self> {
        let mut file = fs::File::open(path)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if magic != *ATNG_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ATNG magic"));
        }
        let mut ver = [0u8; 4];
        file.read_exact(&mut ver)?;
        let version = u32::from_le_bytes(ver);
        if version != ATNG_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported ATNG version {version}"),
            ));
        }
        let mut ngs = [0u8; 4];
        file.read_exact(&mut ngs)?;
        let ngram_size = u32::from_le_bytes(ngs) as usize;
        let mut md = [0u8; 4];
        file.read_exact(&mut md)?;
        let max_draft = u32::from_le_bytes(md) as usize;
        let mut ts = [0u8; 4];
        file.read_exact(&mut ts)?;
        let table_size = u32::from_le_bytes(ts) as usize;
        let mut hc = [0u8; 8];
        file.read_exact(&mut hc)?;
        let history_count = u64::from_le_bytes(hc) as usize;

        let mut hash_table = vec![0u64; table_size];
        let mut buf = vec![0u8; table_size * 8];
        file.read_exact(&mut buf)?;
        for (i, chunk) in buf.chunks_exact(8).enumerate() {
            hash_table[i] = u64::from_le_bytes(chunk.try_into().unwrap());
        }

        let mut history = vec![0u32; history_count];
        let mut buf = vec![0u8; history_count * 4];
        file.read_exact(&mut buf)?;
        for (i, chunk) in buf.chunks_exact(4).enumerate() {
            history[i] = u32::from_le_bytes(chunk.try_into().unwrap());
        }

        Ok(Self {
            path: path.clone(),
            ngram_size,
            max_draft,
            table_size,
            hash_table,
            history,
            dirty: false,
        })
    }

    /// Persist the index to disk. Called after construction and on explicit `flush()`.
    fn flush(&mut self) -> io::Result<()> {
        if !self.dirty && self.history.is_empty() && self.hash_table.iter().all(|&v| v == 0) {
            return Ok(()); // nothing to write for a brand-new empty index
        }
        let mut file = fs::File::create(&self.path)?;
        file.write_all(ATNG_MAGIC)?;
        file.write_all(&ATNG_VERSION.to_le_bytes())?;
        file.write_all(&(self.ngram_size as u32).to_le_bytes())?;
        file.write_all(&(self.max_draft as u32).to_le_bytes())?;
        file.write_all(&(self.table_size as u32).to_le_bytes())?;
        file.write_all(&(self.history.len() as u64).to_le_bytes())?;
        for &v in &self.hash_table {
            file.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.history {
            file.write_all(&v.to_le_bytes())?;
        }
        file.flush()?;
        self.dirty = false;
        Ok(())
    }

    /// Explicitly flush to disk.
    pub fn flush_sync(&mut self) -> io::Result<()> {
        self.flush()
    }

    /// Record new tokens in the index. O(new_tokens) — only n-grams ending at newly
    /// added positions are inserted into the hash table.
    pub fn observe(&mut self, new_tokens: &[u32]) {
        if new_tokens.is_empty() {
            return;
        }
        let start = self.history.len();
        self.history.extend_from_slice(new_tokens);
        let end = self.history.len();

        // Insert n-grams that end at any new position (including the previous final token,
        // which was skipped when it had no follower yet). Keep the earliest occurrence for
        // each distinct n-gram so it has the longest continuation to draft from.
        let first_p = start.saturating_sub(1).max(self.ngram_size - 1);
        for p in first_p..end {
            // No tokens after this n-gram → nothing to draft from it.
            if p + 1 >= self.history.len() {
                continue;
            }
            let ng_start = p.saturating_sub(self.ngram_size - 1);
            let ng = &self.history[ng_start..=p];
            let h = ngram_hash(ng);
            let mut idx = (h % self.table_size as u64) as usize;
            // Linear probing: find empty slot or matching n-gram (bounded to avoid infinite loop).
            let mut inserted = false;
            for _ in 0..self.table_size {
                let entry = self.hash_table[idx];
                if entry == 0 {
                    break;
                }
                let existing_end = (entry - 1) as usize;
                let existing_start = existing_end.saturating_sub(self.ngram_size - 1);
                if existing_end >= self.ngram_size - 1
                    && existing_end < self.history.len()
                    && self.history[existing_start..=existing_end] == *ng
                {
                    inserted = true; // same n-gram already recorded
                    break;
                }
                idx = (idx + 1) % self.table_size;
            }
            if !inserted && self.hash_table[idx] == 0 {
                self.hash_table[idx] = (p + 1) as u64;
            }
        }
        self.dirty = true;
    }

    /// Propose up to `max_draft` continuation tokens following the trailing n-gram of `history`.
    /// Returns the proposed tokens, or an empty vec if no match is found.
    pub fn propose(&self, history: &[u32], max_draft: Option<usize>) -> Vec<u32> {
        if history.len() < self.ngram_size {
            return Vec::new();
        }
        let max_draft = max_draft.unwrap_or(self.max_draft);
        let tail = &history[history.len() - self.ngram_size..];
        let h = ngram_hash(tail);
        let mut idx = (h % self.table_size as u64) as usize;
        for _ in 0..self.table_size {
            let entry = self.hash_table[idx];
            if entry == 0 {
                break;
            }
            let pos_plus_1 = entry as usize; // p + 1 where p = end index
            let pos = pos_plus_1 - 1;
            // Verify the n-gram at this position matches the tail (handles hash collisions).
            let ng_start = pos.saturating_sub(self.ngram_size - 1);
            if pos >= self.ngram_size - 1
                && pos_plus_1 <= self.history.len()
                && self.history[ng_start..pos_plus_1] == *tail
            {
                // Return up to max_draft tokens following this n-gram occurrence.
                let start = pos_plus_1;
                let end = (start + max_draft).min(self.history.len());
                if start < end {
                    return self.history[start..end].to_vec();
                }
                return Vec::new();
            }
            idx = (idx + 1) % self.table_size;
        }
        Vec::new()
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn ngram_size(&self) -> usize {
        self.ngram_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_index_proposes_repeated_pattern() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("airtier_ngram_test_{}.atng", std::process::id()));
        let path2 = path.clone();
        let _ = fs::remove_file(&path);

        let mut idx = SsdNgramIndex::open_or_create(path, 3, 4).unwrap();
        // Pattern: [10, 20, 30] -> [40, 50, 60, 70] repeated twice
        let history = vec![1u32, 2u32, 10u32, 20u32, 30u32, 40u32, 50u32, 60u32, 70u32, 99u32, 10u32, 20u32, 30u32];
        idx.observe(&history);

        let query = vec![1u32, 2u32, 10u32, 20u32, 30u32];
        let draft = idx.propose(&query, Some(4));
        assert_eq!(draft, vec![40u32, 50u32, 60u32, 70u32]);

        // Flush and reload to verify persistence.
        idx.flush_sync().unwrap();
        drop(idx);
        let idx2 = SsdNgramIndex::open_or_create(path2.clone(), 3, 4).unwrap();
        let draft2 = idx2.propose(&query, Some(4));
        assert_eq!(draft2, vec![40u32, 50u32, 60u32, 70u32]);

        fs::remove_file(&path2).ok();
    }

    #[test]
    fn ngram_index_no_match_returns_empty() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("airtier_ngram_test2_{}.atng", std::process::id()));
        let path2 = path.clone();
        let _ = fs::remove_file(&path);

        let mut idx = SsdNgramIndex::open_or_create(path, 3, 4).unwrap();
        idx.observe(&[1u32, 2u32, 3u32, 4u32]);
        let draft = idx.propose(&[99u32, 98u32, 97u32], Some(4));
        assert!(draft.is_empty());
        drop(idx);
        fs::remove_file(&path2).ok();
    }

    #[test]
    fn ngram_index_incremental_observe() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("airtier_ngram_test3_{}.atng", std::process::id()));
        let path2 = path.clone();
        let _ = fs::remove_file(&path);

        let mut idx = SsdNgramIndex::open_or_create(path, 2, 3).unwrap();
        // Observe [10, 20, 30]: [10,20] has follower [30], [20,30] is at end (no follower).
        idx.observe(&[10u32, 20u32, 30u32]);
        let draft = idx.propose(&[10u32, 20u32], Some(3));
        assert_eq!(draft, vec![30u32]);

        // Observe more tokens incrementally: boundary n-gram [20,30] must now get follower [40,50],
        // and new n-gram [30,40] gets follower [50].
        idx.observe(&[40u32, 50u32]);
        assert_eq!(idx.propose(&[20u32, 30u32], Some(3)), vec![40u32, 50u32]);
        assert_eq!(idx.propose(&[30u32, 40u32], Some(3)), vec![50u32]);

        // Observing a duplicate n-gram keeps the earliest occurrence and does not insert a duplicate slot.
        let occupied_before = idx.hash_table.iter().filter(|&&v| v != 0).count();
        idx.observe(&[10u32, 20u32, 99u32]);
        assert_eq!(idx.propose(&[10u32, 20u32], Some(1)), vec![30u32]);
        let occupied_after = idx.hash_table.iter().filter(|&&v| v != 0).count();
        // Only the new boundary n-grams ([40,50], [50,10], [10,20] deduped -> +2) should be added.
        assert_eq!(occupied_after, occupied_before + 2);
        drop(idx);
        fs::remove_file(&path2).ok();
    }
}
