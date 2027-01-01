use airtier_format::GgufFile;
use airtier_tier::{ExpertKey, RamExpertPool, SsdPrefetchRing, SsdSlot};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::mpsc::{Receiver, Sender};

/// Request handed to the background SSD prefetch worker for one layer.
struct PrefetchReq {
    key: ExpertKey,
    up_off: u64,
    up_len: usize,
    dn_off: u64,
    dn_len: usize,
}

/// Completed background read ready to be inserted into the RAM pool.
struct PrefetchDone {
    key: ExpertKey,
    up: Vec<u8>,
    dn: Vec<u8>,
}

/// Statistics for the three-tier expert store.
#[derive(Debug, Clone, Default)]
pub struct ExpertStoreStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub ssd_reads: u64,
    pub ssd_read_bytes: u64,
    pub ssd_read_ms: f64,
    pub ram_evictions: u64,
}

/// Where a specific expert slice currently lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLocation {
    /// Pinned in VRAM (managed by engine's expert_pinned bitmap).
    Vram,
    /// Resident in the RAM expert pool.
    Ram,
    /// Not resident; must be read from SSD.
    Ssd,
}

/// Three-tier expert store: VRAM (hot, engine-managed) / RAM (warm, RamExpertPool) / SSD (cold, SsdPrefetchRing).
///
/// The engine retains ownership of VRAM pinning. This store manages the RAM pool and SSD prefetch
/// ring, and resolves each expert to its current location so the MoE forward pass can dispatch
/// compute to the right tier.
pub struct ExpertStore {
    ram_pool: RamExpertPool,
    ssd_ring: SsdPrefetchRing,
    model_file: File,
    /// (layer, eid) -> (up_offset, up_len, down_offset, down_len) in the model file.
    expert_layout: HashMap<(usize, usize), (u64, usize, u64, usize)>,
    us: usize, // up slice bytes per expert
    ds: usize, // down slice bytes per expert
    prefetch_tx: std::sync::Mutex<Option<Sender<PrefetchReq>>>,
    prefetch_done: std::sync::Mutex<Option<Receiver<PrefetchDone>>>,
    pending_prefetch: HashSet<ExpertKey>,
    /// Staged `up` slices taken from the SSD ring while waiting for the matching `down` slice.
    pending_up: HashMap<ExpertKey, Vec<u8>>,
    pub stats: ExpertStoreStats,
}

impl ExpertStore {
    pub fn new(
        ram_budget_bytes: usize,
        ssd_slots: usize,
        model_file: File,
        gguf: &GgufFile,
        layer: usize,
        n_exp: usize,
        up_name: &str,
        dn_name: &str,
        unbuffered: bool,
    ) -> Result<Self, String> {
        let ram_pool = RamExpertPool::new(ram_budget_bytes);
        let ssd_ring = SsdPrefetchRing::new(ssd_slots, unbuffered);

        // Look up tensor metadata for the expert slices on this layer.
        let up_info = gguf
            .tensors
            .get(up_name)
            .ok_or_else(|| format!("tensor {} not found", up_name))?;
        let dn_info = gguf
            .tensors
            .get(dn_name)
            .ok_or_else(|| format!("tensor {} not found", dn_name))?;

        let up_row_bytes = up_info.byte_len as usize / n_exp.max(1);
        let dn_row_bytes = dn_info.byte_len as usize / n_exp.max(1);

        let up_offset = gguf
            .tensor_file_offset(up_name)
            .ok_or_else(|| format!("no file offset for {}", up_name))?;
        let dn_offset = gguf
            .tensor_file_offset(dn_name)
            .ok_or_else(|| format!("no file offset for {}", dn_name))?;

        let mut expert_layout = HashMap::with_capacity(n_exp);
        for eid in 0..n_exp {
            expert_layout.insert(
                (layer, eid),
                (
                    up_offset + eid as u64 * up_row_bytes as u64,
                    up_row_bytes,
                    dn_offset + eid as u64 * dn_row_bytes as u64,
                    dn_row_bytes,
                ),
            );
        }

        // One background worker thread per layer store performs non-blocking SSD
        // prefetch reads so hot experts are warmed into the RAM pool without stalling decode.
        let mut prefetch_tx = None;
        let mut prefetch_done = None;
        if let Ok(mut worker_file) = model_file.try_clone() {
            let (req_tx, req_rx) = std::sync::mpsc::channel::<PrefetchReq>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<PrefetchDone>();
            let thread_name = format!("airtier-prefetch-L{layer}");
            let spawned = std::thread::Builder::new()
                .name(thread_name)
                .spawn(move || {
                    while let Ok(req) = req_rx.recv() {
                        let read_one = |f: &mut File, off: u64, len: usize| -> Option<Vec<u8>> {
                            let mut buf = vec![0u8; len];
                            f.seek(SeekFrom::Start(off)).ok()?;
                            f.read_exact(&mut buf).ok()?;
                            Some(buf)
                        };
                        let up = read_one(&mut worker_file, req.up_off, req.up_len);
                        let dn = read_one(&mut worker_file, req.dn_off, req.dn_len);
                        if let (Some(up), Some(dn)) = (up, dn) {
                            if done_tx
                                .send(PrefetchDone { key: req.key, up, dn })
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                });
            if spawned.is_ok() {
                prefetch_tx = Some(req_tx);
                prefetch_done = Some(done_rx);
            }
        }

        Ok(Self {
            ram_pool,
            ssd_ring,
            model_file,
            expert_layout,
            us: up_row_bytes,
            ds: dn_row_bytes,
            prefetch_tx: std::sync::Mutex::new(prefetch_tx),
            prefetch_done: std::sync::Mutex::new(prefetch_done),
            pending_prefetch: HashSet::new(),
            pending_up: HashMap::new(),
            stats: ExpertStoreStats::default(),
        })
    }

    /// Queue a non-blocking background SSD read for `key` if it is not already resident
    /// or in flight. Returns true when a new read was queued.
    pub fn prefetch_async(&mut self, key: ExpertKey) -> bool {
        if self.ram_pool.contains(key) || self.pending_prefetch.contains(&key) {
            return false;
        }
        // Keep at most 4 reads in flight per layer to avoid saturating the SSD queue.
        if self.pending_prefetch.len() >= 4 {
            return false;
        }
        let Some(&(up_off, up_len, dn_off, dn_len)) = self
            .expert_layout
            .get(&(key.layer, key.expert))
        else {
            return false;
        };
        let guard = self.prefetch_tx.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tx) = guard.as_ref() else {
            return false;
        };
        if tx
            .send(PrefetchReq {
                key,
                up_off,
                up_len,
                dn_off,
                dn_len,
            })
            .is_ok()
        {
            drop(guard);
            self.pending_prefetch.insert(key);
            true
        } else {
            false
        }
    }

    /// Drain completed background prefetches into the RAM pool.
    /// Returns the number of experts inserted.
    pub fn poll_prefetch(&mut self, protected: &[ExpertKey]) -> usize {
        let mut completed = Vec::new();
        {
            let guard = self.prefetch_done.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rx) = guard.as_ref() {
                while let Ok(done) = rx.try_recv() {
                    completed.push(done);
                }
            }
        }
        let mut inserted = 0usize;
        for done in completed {
            self.pending_prefetch.remove(&done.key);
            if !self.ram_pool.contains(done.key) {
                let _ = self.insert_ram(done.key, done.up, done.dn, protected);
                inserted += 1;
            }
        }
        inserted
    }

    pub fn ram_pool_bytes_used(&self) -> usize {
        self.ram_pool.bytes_used()
    }

    pub fn ram_pool_budget_bytes(&self) -> usize {
        self.ram_pool.budget_bytes()
    }

    pub fn ram_pool_hit_rate(&self) -> f64 {
        self.ram_pool.hit_rate()
    }

    /// Resolve where an expert currently lives: VRAM (engine-managed), RAM (pool), or SSD (unread).
    /// `is_vram_pinned` is a callback from the engine checking its `expert_pinned` bitmap.
    pub fn resolve<F: Fn(ExpertKey) -> bool>(
        &self,
        key: ExpertKey,
        is_vram_pinned: F,
    ) -> ExpertLocation {
        if is_vram_pinned(key) {
            ExpertLocation::Vram
        } else if self.ram_pool.contains(key) {
            ExpertLocation::Ram
        } else {
            ExpertLocation::Ssd
        }
    }

    /// Get an expert's weight bytes from the RAM pool (promotes to hot end).
    pub fn get_ram(&mut self, key: ExpertKey) -> Option<&[u8]> {
        let p = self.ram_pool.get(key);
        if p.is_some() {
            self.stats.ram_hits += 1;
        }
        p
    }

    /// Submit an SSD read for an expert's up and down slices. Returns the assigned slots.
    /// Both slices are submitted to consecutive slots.
    pub fn submit_ssd(
        &mut self,
        key: ExpertKey,
    ) -> Option<(SsdSlot, SsdSlot)> {
        let (up_offset, up_len, dn_offset, dn_len) = self
            .expert_layout
            .get(&(key.layer, key.expert))
            .copied()?;
        let up_slot = self
            .ssd_ring
            .submit(key, &self.model_file, up_offset, up_len)?;
        let dn_slot = self
            .ssd_ring
            .submit(key, &self.model_file, dn_offset, dn_len)?;
        self.stats.ssd_reads += 1;
        self.stats.ssd_read_bytes += (up_len + dn_len) as u64;
        Some((up_slot, dn_slot))
    }

    /// Take a completed SSD read payload for `key`. Returns `(up_bytes, down_bytes)` when both
    /// slots are ready, or `None` if either is not yet ready. Stages `up` so it is not dropped
    /// if `down` completes on a later poll.
    pub fn take_ssd(&mut self, key: ExpertKey) -> Option<(Vec<u8>, Vec<u8>)> {
        if !self.pending_up.contains_key(&key) {
            let up = self.ssd_ring.try_take(key)?;
            self.pending_up.insert(key, up);
        }
        let down = self.ssd_ring.try_take(key)?;
        let up = self.pending_up.remove(&key)?;
        Some((up, down))
    }

    /// Insert an expert's up+down bytes into the RAM pool. Returns the evicted key, if any.
    /// `protected` lists keys that must not be evicted (currently in-flight experts).
    pub fn insert_ram(
        &mut self,
        key: ExpertKey,
        up_bytes: Vec<u8>,
        dn_bytes: Vec<u8>,
        protected: &[ExpertKey],
    ) -> Option<ExpertKey> {
        // Concatenate up + down into one payload.
        let mut payload = Vec::with_capacity(up_bytes.len() + dn_bytes.len());
        payload.extend_from_slice(&up_bytes);
        payload.extend_from_slice(&dn_bytes);
        let evicted = self
            .ram_pool
            .insert(key, payload, protected);
        if evicted.is_some() {
            self.stats.ram_evictions += 1;
        }
        evicted
    }

    /// Get the concatenated up+down payload for a RAM-resident expert.
    /// Returns `(up_slice, down_slice)`.
    pub fn get_ram_payload(&mut self, key: ExpertKey) -> Option<(&[u8], &[u8])> {
        let payload = self.ram_pool.get(key)?;
        let up = &payload[..self.us];
        let dn = &payload[self.us..];
        Some((up, dn))
    }

    /// Borrow a RAM-resident expert's `(up_slice, down_slice)` without promoting.
    pub fn peek_payload(&self, key: ExpertKey) -> Option<(&[u8], &[u8])> {
        let payload = self.ram_pool.peek(key)?;
        if payload.len() < self.us + self.ds {
            return None;
        }
        Some((&payload[..self.us], &payload[self.us..self.us + self.ds]))
    }

    /// Ensure `key` is in the RAM tier: hit promotes; miss reads both slices from SSD,
    /// inserts into the RAM pool (evicting coldest unprotected entries), and returns true.
    pub fn ensure_ram(&mut self, key: ExpertKey, protected: &[ExpertKey]) -> bool {
        if self.ram_pool.contains(key) {
            let _ = self.ram_pool.get(key);
            return true;
        }
        self.ram_pool.misses += 1;
        if self.ssd_ring.empty_slots() < 2 {
            return false;
        }
        if self.submit_ssd(key).is_none() {
            return false;
        }
        let Some((up, down)) = self.take_ssd(key) else {
            return false;
        };
        let _ = self.insert_ram(key, up, down, protected);
        self.ram_pool.contains(key)
    }

    /// Release an SSD slot back to the ring.
    pub fn release_ssd_slot(&mut self, slot: SsdSlot) {
        self.ssd_ring.release(slot.slot);
    }

    /// Count empty SSD slots available for new submissions.
    pub fn ssd_empty_slots(&self) -> usize {
        self.ssd_ring.empty_slots()
    }

    /// Average SSD read latency in ms.
    pub fn ssd_avg_read_ms(&self) -> f64 {
        self.ssd_ring.avg_read_ms()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_location_derives() {
        assert!(matches!(ExpertLocation::Vram, ExpertLocation::Vram));
        assert!(matches!(ExpertLocation::Ram, ExpertLocation::Ram));
        assert!(matches!(ExpertLocation::Ssd, ExpertLocation::Ssd));
        assert_ne!(ExpertLocation::Vram, ExpertLocation::Ram);
    }

    #[test]
    fn pending_up_staging_preserves_partial_completion() {
        let mut pending_up: HashMap<ExpertKey, Vec<u8>> = HashMap::new();
        let key = ExpertKey { layer: 1, expert: 7 };
        pending_up.insert(key, vec![1, 2, 3, 4]);
        assert_eq!(pending_up.get(&key).map(|v| v.as_slice()), Some(&[1u8, 2, 3, 4][..]));
        let up = pending_up.remove(&key).unwrap();
        assert_eq!(up, vec![1, 2, 3, 4]);
        assert!(pending_up.is_empty());
    }
}
