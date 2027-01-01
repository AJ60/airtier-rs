//! Lazy-loaded, SSD-streamed n-gram index for speculative decoding.
//!
//! Instead of loading an 8 MiB hash table + full token history into RAM on startup
//! (or rebuilding an in-RAM `HashMap` every round), `SsdNgramIndex`:
//! - Reads only the **28-byte header** on open (zero bulk heap allocation).
//! - Streams probed hash buckets and draft continuation tokens lazily on demand
//!   directly from SSD via `File::seek` + `read` (OS page cache handles hot pages).
//! - Buffers only newly observed tokens in a tiny in-memory delta overlay
//!   (`pending_table` + `pending_history`) and persists atomically on `flush_sync()`.
//!
//! File format (`ATNG` v1):
//!   magic:         [u8; 4] = b"ATNG"
//!   version:       u32     = 1
//!   ngram_size:    u32
//!   max_draft:     u32
//!   table_size:    u32     (power of 2)
//!   history_count: u64     (total tokens stored)
//!   hash_table:    [u64; table_size]  (entry = history_index + 1, 0 = empty)
//!   token_history: [u32; history_count]

use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::{fs, io};

const ATNG_MAGIC: &[u8; 4] = b"ATNG";
const ATNG_VERSION: u32 = 1;
const HEADER_BYTES: u64 = 4 + 4 + 4 + 4 + 4 + 8; // 28 bytes

/// Hash an n-gram slice to a u64.
#[inline]
fn ngram_hash(tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

/// Lazy-loaded, SSD-backed n-gram index for speculative draft proposals.
pub struct SsdNgramIndex {
    path: PathBuf,
    ngram_size: usize,
    max_draft: usize,
    table_size: usize,
    disk_history_len: usize,
    /// Open SSD file handle for demand-paged lazy bucket & token reads (no heap table copy!).
    disk_file: Option<RefCell<fs::File>>,
    /// Tiny delta overlay for tokens/entries added during the current session.
    pending_table: HashMap<usize, u64>,
    pending_history: Vec<u32>,
    dirty: bool,
}

impl SsdNgramIndex {
    /// Open an existing index lazily (reads only the 28-byte header) or create an empty one.
    pub fn open_or_create(path: PathBuf, ngram_size: usize, max_draft: usize) -> io::Result<Self> {
        let ngram_size = ngram_size.max(2);
        let max_draft = max_draft.max(1);

        if path.exists() {
            Self::load_lazy(&path)
        } else {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            // Default table size: 2^20 = 1M entries * 8 bytes = 8 MiB on SSD (0 bytes in RAM).
            let table_size = 1usize << 20;
            let mut idx = Self {
                path,
                ngram_size,
                max_draft,
                table_size,
                disk_history_len: 0,
                disk_file: None,
                pending_table: HashMap::new(),
                pending_history: Vec::new(),
                dirty: true,
            };
            idx.flush()?;
            Ok(idx)
        }
    }

    /// Open an existing ATNG file reading **only** its 28-byte header — zero bulk RAM copy.
    fn load_lazy(path: &PathBuf) -> io::Result<Self> {
        let mut file = fs::File::open(path)?;
        let mut hdr = [0u8; HEADER_BYTES as usize];
        file.read_exact(&mut hdr)?;
        if &hdr[0..4] != ATNG_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ATNG magic"));
        }
        let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        if version != ATNG_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported ATNG version {version}"),
            ));
        }
        let ngram_size = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let max_draft = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let table_size = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let disk_history_len = u64::from_le_bytes(hdr[20..28].try_into().unwrap()) as usize;

        Ok(Self {
            path: path.clone(),
            ngram_size,
            max_draft,
            table_size,
            disk_history_len,
            disk_file: Some(RefCell::new(file)),
            pending_table: HashMap::new(),
            pending_history: Vec::new(),
            dirty: false,
        })
    }

    #[inline]
    fn table_byte_offset(&self, idx: usize) -> u64 {
        HEADER_BYTES + (idx as u64) * 8
    }

    #[inline]
    fn history_byte_offset(&self, pos: usize) -> u64 {
        HEADER_BYTES + (self.table_size as u64) * 8 + (pos as u64) * 4
    }

    /// Read one hash-table slot (checks tiny delta overlay first, then streams 8 bytes from SSD).
    #[inline]
    fn read_table_entry(&self, idx: usize) -> u64 {
        if let Some(&v) = self.pending_table.get(&idx) {
            return v;
        }
        let Some(ref cell) = self.disk_file else {
            return 0;
        };
        let mut f = cell.borrow_mut();
        let mut b = [0u8; 8];
        if f.seek(SeekFrom::Start(self.table_byte_offset(idx))).is_ok()
            && f.read_exact(&mut b).is_ok()
        {
            u64::from_le_bytes(b)
        } else {
            0
        }
    }

    /// Read a contiguous slice of tokens `[start..end)` (from SSD and/or delta overlay).
    fn read_history_slice(&self, start: usize, end: usize, out: &mut Vec<u32>) -> bool {
        out.clear();
        let total = self.history_len();
        if start > end || end > total {
            return false;
        }
        out.reserve(end - start);
        if start < self.disk_history_len {
            let disk_end = end.min(self.disk_history_len);
            let n = disk_end - start;
            let Some(ref cell) = self.disk_file else {
                return false;
            };
            let mut f = cell.borrow_mut();
            let mut buf = vec![0u8; n * 4];
            if f.seek(SeekFrom::Start(self.history_byte_offset(start))).is_err()
                || f.read_exact(&mut buf).is_err()
            {
                return false;
            }
            for c in buf.chunks_exact(4) {
                out.push(u32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        if end > self.disk_history_len {
            let p_start = start.saturating_sub(self.disk_history_len);
            let p_end = end - self.disk_history_len;
            out.extend_from_slice(&self.pending_history[p_start..p_end]);
        }
        true
    }

    /// Read a single token at `pos`.
    #[inline]
    fn read_token(&self, pos: usize) -> Option<u32> {
        if pos >= self.disk_history_len {
            return self.pending_history.get(pos - self.disk_history_len).copied();
        }
        let cell = self.disk_file.as_ref()?;
        let mut f = cell.borrow_mut();
        let mut b = [0u8; 4];
        if f.seek(SeekFrom::Start(self.history_byte_offset(pos))).is_ok()
            && f.read_exact(&mut b).is_ok()
        {
            Some(u32::from_le_bytes(b))
        } else {
            None
        }
    }

    /// Atomically persist any delta overlay changes to SSD and reopen lazily.
    fn flush(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let tmp_path = self.path.with_extension("atng.tmp");
        let new_history_len = self.disk_history_len + self.pending_history.len();
        {
            let mut out = io::BufWriter::new(fs::File::create(&tmp_path)?);
            out.write_all(ATNG_MAGIC)?;
            out.write_all(&ATNG_VERSION.to_le_bytes())?;
            out.write_all(&(self.ngram_size as u32).to_le_bytes())?;
            out.write_all(&(self.max_draft as u32).to_le_bytes())?;
            out.write_all(&(self.table_size as u32).to_le_bytes())?;
            out.write_all(&(new_history_len as u64).to_le_bytes())?;

            // Stream existing table from disk in chunks, applying delta overlay entries.
            const CHUNK_ENTRIES: usize = 8192;
            let mut chunk_buf = vec![0u8; CHUNK_ENTRIES * 8];
            let mut base = 0usize;
            while base < self.table_size {
                let n = CHUNK_ENTRIES.min(self.table_size - base);
                let byte_len = n * 8;
                if let Some(ref cell) = self.disk_file {
                    let mut f = cell.borrow_mut();
                    f.seek(SeekFrom::Start(self.table_byte_offset(base)))?;
                    f.read_exact(&mut chunk_buf[..byte_len])?;
                } else {
                    chunk_buf[..byte_len].fill(0);
                }
                for i in 0..n {
                    if let Some(&val) = self.pending_table.get(&(base + i)) {
                        chunk_buf[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
                    }
                }
                out.write_all(&chunk_buf[..byte_len])?;
                base += n;
            }

            // Copy existing disk history + append pending history.
            if let Some(ref cell) = self.disk_file {
                if self.disk_history_len > 0 {
                    let mut f = cell.borrow_mut();
                    f.seek(SeekFrom::Start(self.history_byte_offset(0)))?;
                    let mut remaining = self.disk_history_len * 4;
                    let mut buf = vec![0u8; remaining.min(64 * 1024)];
                    while remaining > 0 {
                        let take = buf.len().min(remaining);
                        f.read_exact(&mut buf[..take])?;
                        out.write_all(&buf[..take])?;
                        remaining -= take;
                    }
                }
            }
            for &tok in &self.pending_history {
                out.write_all(&tok.to_le_bytes())?;
            }
            out.flush()?;
        }
        // Drop old handle before rename (required on Windows).
        self.disk_file = None;
        fs::rename(&tmp_path, &self.path)?;
        self.disk_history_len = new_history_len;
        self.pending_table.clear();
        self.pending_history.clear();
        self.disk_file = Some(RefCell::new(fs::File::open(&self.path)?));
        self.dirty = false;
        Ok(())
    }

    /// Explicitly flush pending delta tokens & hash entries atomically to SSD.
    pub fn flush_sync(&mut self) -> io::Result<()> {
        self.flush()
    }

    /// Record new tokens incrementally into the delta overlay (`O(new_tokens)`).
    pub fn observe(&mut self, new_tokens: &[u32]) {
        if new_tokens.is_empty() {
            return;
        }
        let start = self.history_len();
        self.pending_history.extend_from_slice(new_tokens);
        let end = self.history_len();

        let first_p = start.saturating_sub(1).max(self.ngram_size - 1);
        let mut ng = Vec::with_capacity(self.ngram_size);
        let mut existing = Vec::with_capacity(self.ngram_size);
        for p in first_p..end {
            if p + 1 >= end {
                continue;
            }
            let ng_start = p.saturating_sub(self.ngram_size - 1);
            if !self.read_history_slice(ng_start, p + 1, &mut ng) {
                continue;
            }
            let h = ngram_hash(&ng);
            let mut idx = (h % self.table_size as u64) as usize;
            let mut inserted = false;
            for _ in 0..self.table_size {
                let entry = self.read_table_entry(idx);
                if entry == 0 {
                    break;
                }
                let existing_end = (entry - 1) as usize;
                let existing_start = existing_end.saturating_sub(self.ngram_size - 1);
                if existing_end >= self.ngram_size - 1
                    && existing_end < end
                    && self.read_history_slice(existing_start, existing_end + 1, &mut existing)
                    && existing == ng
                {
                    inserted = true;
                    break;
                }
                idx = (idx + 1) % self.table_size;
            }
            if !inserted && self.read_table_entry(idx) == 0 {
                self.pending_table.insert(idx, (p + 1) as u64);
                self.dirty = true;
            }
        }
        self.dirty = true;
    }

    /// Lazily stream up to `max_draft` continuation tokens matching the trailing n-gram.
    pub fn propose(&self, history: &[u32], max_draft: Option<usize>) -> Vec<u32> {
        if history.len() < self.ngram_size {
            return Vec::new();
        }
        let max_draft = max_draft.unwrap_or(self.max_draft);
        let total = self.history_len();
        let tail = &history[history.len() - self.ngram_size..];
        let h = ngram_hash(tail);
        let mut idx = (h % self.table_size as u64) as usize;
        let mut cand = Vec::with_capacity(self.ngram_size);
        for _ in 0..self.table_size {
            let entry = self.read_table_entry(idx);
            if entry == 0 {
                break;
            }
            let pos_plus_1 = entry as usize;
            let pos = pos_plus_1 - 1;
            let ng_start = pos.saturating_sub(self.ngram_size - 1);
            if pos >= self.ngram_size - 1
                && pos_plus_1 <= total
                && self.read_history_slice(ng_start, pos_plus_1, &mut cand)
                && cand.as_slice() == tail
            {
                let start = pos_plus_1;
                let end = (start + max_draft).min(total);
                if start < end {
                    let mut draft = Vec::with_capacity(end - start);
                    for p in start..end {
                        if let Some(t) = self.read_token(p) {
                            draft.push(t);
                        } else {
                            break;
                        }
                    }
                    return draft;
                }
                return Vec::new();
            }
            idx = (idx + 1) % self.table_size;
        }
        Vec::new()
    }

    pub fn history_len(&self) -> usize {
        self.disk_history_len + self.pending_history.len()
    }

    pub fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    /// Count of pending (unflushed) hash-table insertions in the RAM delta overlay.
    pub fn pending_entries(&self) -> usize {
        self.pending_table.len()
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
        let history = vec![
            1u32, 2u32, 10u32, 20u32, 30u32, 40u32, 50u32, 60u32, 70u32, 99u32, 10u32, 20u32, 30u32,
        ];
        idx.observe(&history);

        let query = vec![1u32, 2u32, 10u32, 20u32, 30u32];
        let draft = idx.propose(&query, Some(4));
        assert_eq!(draft, vec![40u32, 50u32, 60u32, 70u32]);

        // Flush and reload lazily from SSD to verify persistence with 0 pending RAM entries.
        idx.flush_sync().unwrap();
        drop(idx);
        let idx2 = SsdNgramIndex::open_or_create(path2.clone(), 3, 4).unwrap();
        assert_eq!(idx2.pending_entries(), 0);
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
        idx.observe(&[10u32, 20u32, 30u32]);
        assert_eq!(idx.propose(&[10u32, 20u32], Some(3)), vec![30u32]);

        idx.observe(&[40u32, 50u32]);
        assert_eq!(idx.propose(&[20u32, 30u32], Some(3)), vec![40u32, 50u32]);
        assert_eq!(idx.propose(&[30u32, 40u32], Some(3)), vec![50u32]);

        let occupied_before = idx.pending_entries();
        idx.observe(&[10u32, 20u32, 99u32]);
        assert_eq!(idx.propose(&[10u32, 20u32], Some(1)), vec![30u32]);
        let occupied_after = idx.pending_entries();
        assert_eq!(occupied_after, occupied_before + 2);
        drop(idx);
        fs::remove_file(&path2).ok();
    }
}
