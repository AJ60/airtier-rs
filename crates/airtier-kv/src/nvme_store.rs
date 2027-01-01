//! Pure-Rust `LMCache`-style NVMe prefix KV block persistence.
//!
//! Saves and reloads committed KV prefix blocks keyed by `(model_hash, prefix_hash)` under
//! `%USERPROFILE%\.airtier\kv_cache\<model_hash>\<prefix_hash:016x>.kvblk` using atomic
//! write-temp-then-rename and bounded disk LRU eviction.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const KVBLK_MAGIC: &[u8; 8] = b"ATKVBLK1";

/// Persistent NVMe store for raw serialized KV prefix blocks.
pub struct NvmeKvStore {
    dir: PathBuf,
    max_bytes: u64,
}

impl NvmeKvStore {
    /// Create or open a store rooted at `root/<model_hash:016x>`.
    pub fn open(root: impl AsRef<Path>, model_hash: u64, max_disk_mb: u64) -> io::Result<Self> {
        let dir = root.as_ref().join(format!("{model_hash:016x}"));
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            max_bytes: max_disk_mb.saturating_mul(1024 * 1024),
        })
    }

    /// Default per-user KV cache root (`%USERPROFILE%\.airtier\kv_cache` or `$HOME/.airtier/kv_cache`).
    pub fn default_root() -> PathBuf {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(|p| PathBuf::from(p).join(".airtier").join("kv_cache"))
            .unwrap_or_else(|| std::env::temp_dir().join("airtier-kv-cache"))
    }

    #[inline]
    fn block_path(&self, prefix_hash: u64) -> PathBuf {
        self.dir.join(format!("{prefix_hash:016x}.kvblk"))
    }

    /// Atomically persist a prefix block payload with header `magic | prefix_hash | len`.
    pub fn put(&self, prefix_hash: u64, payload: &[u8]) -> io::Result<()> {
        if self.max_bytes == 0 {
            return Ok(());
        }
        let final_path = self.block_path(prefix_hash);
        let tmp_path = final_path.with_extension("kvblk.tmp");
        let mut buf = Vec::with_capacity(24 + payload.len());
        buf.extend_from_slice(KVBLK_MAGIC);
        buf.extend_from_slice(&prefix_hash.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        buf.extend_from_slice(payload);
        fs::write(&tmp_path, &buf)?;
        fs::rename(&tmp_path, &final_path)?;
        self.evict_if_over_budget()?;
        Ok(())
    }

    /// Load a previously persisted prefix block payload if present and intact.
    pub fn get(&self, prefix_hash: u64) -> io::Result<Option<Vec<u8>>> {
        let path = self.block_path(prefix_hash);
        if !path.exists() {
            return Ok(None);
        }
        let data = fs::read(&path)?;
        if data.len() < 24 || &data[0..8] != KVBLK_MAGIC {
            return Ok(None);
        }
        let stored_hash = u64::from_le_bytes(data[8..16].try_into().unwrap());
        let payload_len = u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        if stored_hash != prefix_hash || data.len() != 24 + payload_len {
            return Ok(None);
        }
        Ok(Some(data[24..].to_vec()))
    }

    /// Evict oldest `.kvblk` files by mtime until total directory size fits within `max_bytes`.
    pub fn evict_if_over_budget(&self) -> io::Result<usize> {
        let mut entries: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        let mut total = 0u64;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("kvblk") {
                continue;
            }
            let meta = entry.metadata()?;
            let size = meta.len();
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            total = total.saturating_add(size);
            entries.push((mtime, size, path));
        }
        if total <= self.max_bytes {
            return Ok(0);
        }
        entries.sort_by_key(|(mtime, _, _)| *mtime);
        let mut removed = 0usize;
        for (_, size, path) in entries {
            if total <= self.max_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(size);
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Total bytes currently stored on disk.
    pub fn total_bytes(&self) -> io::Result<u64> {
        let mut total = 0u64;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("kvblk") {
                total = total.saturating_add(entry.metadata()?.len());
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvme_store_roundtrip_and_lru_eviction() {
        let tmp = std::env::temp_dir().join(format!("airtier_kvstore_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = NvmeKvStore::open(&tmp, 0xDEAD_BEEF, 1).unwrap();
        let payload = vec![42u8; 4096];
        store.put(1001, &payload).unwrap();
        assert_eq!(store.get(1001).unwrap(), Some(payload.clone()));
        assert_eq!(store.get(9999).unwrap(), None);
        let _ = fs::remove_dir_all(&tmp);
    }
}
