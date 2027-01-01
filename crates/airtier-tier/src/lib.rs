use airtier_core::MemoryTier;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};

/// Unique identifier for a single MoE expert slice inside a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    Probationary,
    Protected,
}

/// Segmented LRU (SLRU) cache for hot MoE experts in VRAM.
///
/// New experts enter the **probationary** segment; only experts accessed at least twice
/// are promoted to the **protected** segment. This prevents one-off outlier tokens from
/// evicting frequently reused coding/reasoning experts during long agentic loops.
pub struct SlruExpertCache {
    prob_cap: usize,
    prot_cap: usize,
    probationary: VecDeque<ExpertKey>,
    protected: VecDeque<ExpertKey>,
    index: HashMap<ExpertKey, Segment>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl SlruExpertCache {
    pub fn new(total_capacity: usize) -> Self {
        let prot_cap = total_capacity / 2;
        let prob_cap = total_capacity.saturating_sub(prot_cap);
        Self {
            prob_cap,
            prot_cap,
            probationary: VecDeque::with_capacity(prob_cap),
            protected: VecDeque::with_capacity(prot_cap),
            index: HashMap::with_capacity(total_capacity),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        self.index.contains_key(&key)
    }

    /// Record an access to `key`. Returns `Some(evicted)` if a resident expert had to be evicted.
    pub fn access(&mut self, key: ExpertKey) -> (bool, Option<ExpertKey>) {
        if self.prob_cap == 0 && self.prot_cap == 0 {
            self.misses += 1;
            return (false, None);
        }

        if let Some(&seg) = self.index.get(&key) {
            self.hits += 1;
            match seg {
                Segment::Probationary => {
                    remove_key(&mut self.probationary, key);
                    if self.prot_cap > 0 {
                        if self.protected.len() >= self.prot_cap {
                            if let Some(demoted) = self.protected.pop_front() {
                                self.index.insert(demoted, Segment::Probationary);
                                self.probationary.push_back(demoted);
                            }
                        }
                        self.protected.push_back(key);
                        self.index.insert(key, Segment::Protected);
                    } else {
                        self.probationary.push_back(key);
                    }
                }
                Segment::Protected => {
                    remove_key(&mut self.protected, key);
                    self.protected.push_back(key);
                }
            }
            return (true, None);
        }

        self.misses += 1;
        let mut evicted = None;
        if self.prob_cap > 0 {
            if self.probationary.len() >= self.prob_cap {
                evicted = self.probationary.pop_front();
                if let Some(old) = evicted {
                    self.index.remove(&old);
                    self.evictions += 1;
                }
            }
            self.probationary.push_back(key);
            self.index.insert(key, Segment::Probationary);
        } else if self.prot_cap > 0 {
            if self.protected.len() >= self.prot_cap {
                evicted = self.protected.pop_front();
                if let Some(old) = evicted {
                    self.index.remove(&old);
                    self.evictions += 1;
                }
            }
            self.protected.push_back(key);
            self.index.insert(key, Segment::Protected);
        }
        (false, evicted)
    }
}

fn remove_key(deque: &mut VecDeque<ExpertKey>, key: ExpertKey) {
    if let Some(pos) = deque.iter().position(|&k| k == key) {
        deque.remove(pos);
    }
}

/// Double-buffered staging slot state for overlapping SSD/RAM loads with GPU compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SlotState {
    Empty,
    Prefetching { layer: usize },
    Ready { layer: usize },
    Computing { layer: usize },
}

/// Tracks a 2-slot pinned host/GPU staging ring so layer `i+1` transfers during layer `i` compute.
#[derive(Debug, Clone, Serialize)]
pub struct DoubleBufferRing {
    pub slots: [SlotState; 2],
    pub active_slot: usize,
    pub total_prefetches: u64,
}

impl Default for DoubleBufferRing {
    fn default() -> Self {
        Self::new()
    }
}

impl DoubleBufferRing {
    pub fn new() -> Self {
        Self {
            slots: [SlotState::Empty, SlotState::Empty],
            active_slot: 0,
            total_prefetches: 0,
        }
    }

    /// Begin prefetching `layer` into the idle slot while `active_slot` runs compute.
    pub fn start_prefetch(&mut self, layer: usize) -> usize {
        let idle = 1 - self.active_slot;
        self.slots[idle] = SlotState::Prefetching { layer };
        self.total_prefetches += 1;
        idle
    }

    pub fn mark_ready(&mut self, slot: usize, layer: usize) {
        self.slots[slot] = SlotState::Ready { layer };
    }

    /// Swap the active compute slot to the prefetched buffer and free the previous one.
    pub fn advance(&mut self) -> Option<usize> {
        let next = 1 - self.active_slot;
        match self.slots[next] {
            SlotState::Ready { layer } => {
                self.slots[self.active_slot] = SlotState::Empty;
                self.slots[next] = SlotState::Computing { layer };
                self.active_slot = next;
                Some(layer)
            }
            _ => None,
        }
    }
}

/// Fixed-budget SLRU pool of warm MoE experts resident in System RAM.
///
/// Each entry holds the raw weight bytes (up + down slices concatenated) for one
/// `ExpertKey`. On insertion, if the pool would exceed `budget_bytes`, the coldest
/// resident expert not in `protected_keys` is evicted. Active (in-flight) experts are
/// protected from eviction.
pub struct RamExpertPool {
    budget_bytes: usize,
    bytes_used: usize,
    /// Slots ordered from coldest to hottest (SLRU eviction order).
    order: VecDeque<ExpertKey>,
    /// Bytes per resident expert.
    bytes: HashMap<ExpertKey, usize>,
    /// Weight payload per resident expert.
    payload: HashMap<ExpertKey, Vec<u8>>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl RamExpertPool {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            bytes_used: 0,
            order: VecDeque::new(),
            bytes: HashMap::new(),
            payload: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        self.payload.contains_key(&key)
    }

    /// Borrow a resident payload without promoting or updating hit stats.
    pub fn peek(&self, key: ExpertKey) -> Option<&[u8]> {
        self.payload.get(&key).map(|v| v.as_slice())
    }

    /// Look up a resident expert. Returns `Some(&[u8])` if present (promotes to hot end).
    pub fn get(&mut self, key: ExpertKey) -> Option<&[u8]> {
        if self.payload.contains_key(&key) {
            self.hits += 1;
            self.promote(key);
            self.payload.get(&key).map(|p| p.as_slice())
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert `key` with `payload` bytes. Evicts coldest unprotected residents as needed.
    /// Returns the evicted key, if any.
    pub fn insert(&mut self, key: ExpertKey, payload: Vec<u8>, protected: &[ExpertKey]) -> Option<ExpertKey> {
        let n = payload.len();
        if self.payload.contains_key(&key) {
            let old = self.bytes.get(&key).copied().unwrap_or(0);
            self.bytes_used = self.bytes_used.saturating_sub(old);
            let pos = self.order.iter().position(|&k| k == key);
            if let Some(pos) = pos { self.order.remove(pos); }
            self.bytes.insert(key, n);
            self.payload.insert(key, payload);
            self.order.push_back(key);
            self.bytes_used += n;
            self.evict_budget(protected);
            None
        } else {
            let mut evicted: Option<ExpertKey> = None;
            // Evict coldest unprotected residents until there is room.
            while self.bytes_used + n > self.budget_bytes {
                if let Some(k) = self.evict_coldest(protected) {
                    evicted = Some(k);
                } else {
                    // All remaining residents are protected; cannot make room.
                    return None;
                }
            }
            self.bytes.insert(key, n);
            self.payload.insert(key, payload);
            self.order.push_back(key);
            self.bytes_used += n;
            evicted
        }
    }

    /// Remove `key` from the pool if resident.
    pub fn remove(&mut self, key: ExpertKey) -> bool {
        if self.payload.remove(&key).is_some() {
            let n = self.bytes.remove(&key).unwrap_or(0);
            self.bytes_used = self.bytes_used.saturating_sub(n);
            let pos = self.order.iter().position(|&k| k == key);
            if let Some(pos) = pos { self.order.remove(pos); }
            true
        } else {
            false
        }
    }

    fn promote(&mut self, key: ExpertKey) {
        let pos = self.order.iter().position(|&k| k == key);
        if let Some(pos) = pos {
            self.order.remove(pos);
            self.order.push_back(key);
        }
    }

    fn evict_coldest(&mut self, protected: &[ExpertKey]) -> Option<ExpertKey> {
        // Find the coldest unprotected resident without rotating protected entries
        // (rotating forever when every resident is protected previously hung).
        let pos = self.order.iter().position(|k| !protected.contains(k))?;
        let key = self.order.remove(pos)?;
        let n = self.bytes.remove(&key).unwrap_or(0);
        self.bytes_used = self.bytes_used.saturating_sub(n);
        self.payload.remove(&key);
        self.evictions += 1;
        Some(key)
    }

    fn evict_budget(&mut self, protected: &[ExpertKey]) {
        while self.bytes_used > self.budget_bytes {
            if self.evict_coldest(protected).is_none() {
                break;
            }
        }
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.bytes.clear();
        self.payload.clear();
        self.bytes_used = 0;
    }
}

/// Result of an SSD read submission: the slot the read was assigned to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsdSlot {
    pub slot: usize,
}

/// State of one SSD prefetch slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsdSlotState {
    Empty,
    Ready { key: ExpertKey, payload: Vec<u8> },
    Consumed,
}

/// N-slot SSD prefetch ring for cold expert slices read from the model file on SSD.
///
/// Call `submit()` to issue a read into a slot, then `try_take()` to collect
/// the payload. Reads are 4 KiB aligned so unbuffered I/O can be used when
/// `AIRTIER_SSD_UNBUFFERED=1`.
pub struct SsdPrefetchRing {
    slots: Vec<SsdSlotState>,
    next_slot: usize,
    pub submissions: u64,
    pub completions: u64,
    pub read_bytes: u64,
    read_ms: f64,
    unbuffered: bool,
}

impl SsdPrefetchRing {
    pub fn new(num_slots: usize, unbuffered: bool) -> Self {
        Self {
            slots: vec![SsdSlotState::Empty; num_slots],
            next_slot: 0,
            submissions: 0,
            completions: 0,
            read_bytes: 0,
            read_ms: 0.0,
            unbuffered,
        }
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn empty_slots(&self) -> usize {
        self.slots.iter().filter(|s| matches!(s, SsdSlotState::Empty)).count()
    }

    /// Submit an SSD read for `key` from `file` at `offset` for `len` bytes.
    /// Returns the assigned slot index, or `None` if no slot is free.
    pub fn submit(&mut self, key: ExpertKey, file: &std::fs::File, offset: u64, len: usize) -> Option<SsdSlot> {
        let n = self.slots.len();
        for i in 0..n {
            let idx = (self.next_slot + i) % n;
            if matches!(self.slots[idx], SsdSlotState::Empty) {
                self.next_slot = (idx + 1) % n;
                let aligned_offset = offset & !(4096u64 - 1);
                let aligned_len = ((offset - aligned_offset) as usize + len + 4095) & !(4096 - 1);
                let mut buf = vec![0u8; aligned_len];
                let start = std::time::Instant::now();
                let _ = self.unbuffered;
                #[cfg(windows)]
                {
                    use std::os::windows::fs::FileExt;
                    if file.seek_read(&mut buf, aligned_offset).is_err() {
                        return None;
                    }
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    let mut done = 0usize;
                    while done < aligned_len {
                        match file.read_at(&mut buf[done..], aligned_offset + done as u64) {
                            Ok(0) | Err(_) => return None,
                            Ok(n) => done += n,
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                self.read_ms += elapsed;
                self.read_bytes += len as u64;
                let skip = (offset - aligned_offset) as usize;
                let payload = buf[skip..skip + len].to_vec();
                self.slots[idx] = SsdSlotState::Ready { key, payload };
                self.submissions += 1;
                self.completions += 1;
                return Some(SsdSlot { slot: idx });
            }
        }
        None
    }

    /// Try to take the payload for `key` if it is ready in a slot.
    pub fn try_take(&mut self, key: ExpertKey) -> Option<Vec<u8>> {
        let slot_idx = self.slots.iter().position(|s| {
            if let SsdSlotState::Ready { key: k, .. } = s {
                *k == key
            } else {
                false
            }
        })?;
        if let SsdSlotState::Ready { payload, .. } = std::mem::replace(&mut self.slots[slot_idx], SsdSlotState::Consumed) {
            self.slots[slot_idx] = SsdSlotState::Empty;
            Some(payload)
        } else {
            None
        }
    }

    /// Mark slot `idx` as empty again after its payload has been consumed.
    pub fn release(&mut self, idx: usize) {
        if let SsdSlotState::Consumed = self.slots[idx] {
            self.slots[idx] = SsdSlotState::Empty;
        }
    }

    pub fn avg_read_ms(&self) -> f64 {
        if self.completions == 0 { 0.0 } else { self.read_ms / self.completions as f64 }
    }
}

/// Assigns a layer's default resting tier given remaining VRAM and RAM byte budgets.
pub fn assign_layer_tier(
    layer_bytes: u64,
    vram_remaining: &mut u64,
    ram_remaining: &mut u64,
) -> MemoryTier {
    if *vram_remaining >= layer_bytes {
        *vram_remaining -= layer_bytes;
        MemoryTier::Vram
    } else if *ram_remaining >= layer_bytes {
        *ram_remaining -= layer_bytes;
        MemoryTier::Ram
    } else {
        MemoryTier::Ssd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slru_protects_hot_experts_from_one_off_scans() {
        let mut cache = SlruExpertCache::new(4); // 2 probationary, 2 protected
        let hot0 = ExpertKey { layer: 0, expert: 1 };
        let hot1 = ExpertKey { layer: 0, expert: 2 };

        // Touch hot0 and hot1 twice so both enter the protected segment.
        assert!(!cache.access(hot0).0);
        assert!(!cache.access(hot1).0);
        assert!(cache.access(hot0).0);
        assert!(cache.access(hot1).0);

        // Scan 10 cold one-off experts through the cache.
        for e in 10..20 {
            let _ = cache.access(ExpertKey { layer: 0, expert: e });
        }

        // Hot experts must still be resident!
        assert!(cache.contains(hot0));
        assert!(cache.contains(hot1));
        assert!(cache.evictions >= 8);
    }

    #[test]
    fn double_buffer_ring_overlaps_and_advances() {
        let mut ring = DoubleBufferRing::new();
        let s = ring.start_prefetch(0);
        assert_eq!(s, 1);
        ring.mark_ready(s, 0);
        assert_eq!(ring.advance(), Some(0));

        let s2 = ring.start_prefetch(1);
        assert_eq!(s2, 0);
        ring.mark_ready(s2, 1);
        assert_eq!(ring.advance(), Some(1));
        assert_eq!(ring.total_prefetches, 2);
    }

    #[test]
    fn assign_layer_tier_spills_vram_then_ram_then_ssd() {
        let mut vram = 100;
        let mut ram = 150;
        assert_eq!(assign_layer_tier(80, &mut vram, &mut ram), MemoryTier::Vram);
        assert_eq!(assign_layer_tier(80, &mut vram, &mut ram), MemoryTier::Ram);
        assert_eq!(assign_layer_tier(80, &mut vram, &mut ram), MemoryTier::Ssd);
    }

    #[test]
    fn ram_expert_pool_insert_get_and_evict() {
        let mut pool = RamExpertPool::new(300); // 3 experts * 100 bytes each
        let k0 = ExpertKey { layer: 0, expert: 0 };
        let k1 = ExpertKey { layer: 0, expert: 1 };
        let k2 = ExpertKey { layer: 0, expert: 2 };
        let k3 = ExpertKey { layer: 0, expert: 3 };

        // Insert 3 experts (exactly fills 300-byte budget).
        assert!(pool.insert(k0, vec![0u8; 100], &[]).is_none());
        assert!(pool.insert(k1, vec![1u8; 100], &[]).is_none());
        assert!(pool.insert(k2, vec![2u8; 100], &[]).is_none());
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.bytes_used(), 300);

        // Inserting a 4th should evict the coldest (k0).
        let evicted = pool.insert(k3, vec![3u8; 100], &[]);
        assert_eq!(evicted, Some(k0));
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.evictions, 1);

        // k0 is gone, k3 is present.
        assert!(!pool.contains(k0));
        assert!(pool.contains(k3));
        assert_eq!(pool.get(k3), Some(&vec![3u8; 100][..]));

        // Hits/misses tracked correctly: get(k3) is a hit, get(k0) is a miss.
        assert_eq!(pool.hits, 1);
        assert_eq!(pool.get(k0), None);
        assert_eq!(pool.misses, 1); // k0 miss
    }

    #[test]
    fn ram_expert_pool_all_protected_does_not_hang() {
        let mut pool = RamExpertPool::new(16);
        let a = ExpertKey { layer: 0, expert: 1 };
        let b = ExpertKey { layer: 0, expert: 2 };
        let c = ExpertKey { layer: 0, expert: 3 };
        assert!(pool.insert(a, vec![0u8; 8], &[]).is_none());
        assert!(pool.insert(b, vec![0u8; 8], &[]).is_none());
        // Both residents are protected: inserting a third byte cannot evict and must return None
        // (not spin forever).
        assert!(pool.insert(c, vec![0u8; 8], &[a, b]).is_none());
        assert!(pool.contains(a));
        assert!(pool.contains(b));
        assert!(!pool.contains(c));
        assert_eq!(pool.bytes_used(), 16);
    }

    #[test]
    fn ram_expert_pool_protects_active_experts() {
        let mut pool = RamExpertPool::new(200); // 2 experts * 100 bytes
        let k0 = ExpertKey { layer: 0, expert: 0 };
        let k1 = ExpertKey { layer: 0, expert: 1 };
        let k2 = ExpertKey { layer: 0, expert: 2 };

        assert!(pool.insert(k0, vec![0u8; 100], &[]).is_none());
        assert!(pool.insert(k1, vec![1u8; 100], &[]).is_none());

        // k0 is protected, so inserting k2 should evict k1 instead.
        let evicted = pool.insert(k2, vec![2u8; 100], &[k0]);
        assert_eq!(evicted, Some(k1));
        assert!(pool.contains(k0));
        assert!(pool.contains(k2));
    }

    #[test]
    fn ssd_prefetch_ring_submit_and_take() {
        use std::io::Write;
        let dir = std::env::temp_dir();
        let path = dir.join(format!("airtier_test_{}.bin", std::process::id()));
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"AAAAAAAAAAAAAAAA").unwrap();
        file.flush().unwrap();
        drop(file);
        let file = std::fs::File::open(&path).unwrap();

        let mut ring = SsdPrefetchRing::new(4, false);
        let k0 = ExpertKey { layer: 0, expert: 0 };
        let slot = ring.submit(k0, &file, 0, 8).unwrap();
        assert_eq!(ring.completions, 1);
        assert_eq!(ring.read_bytes, 8);

        let payload = ring.try_take(k0).unwrap();
        assert_eq!(payload, b"AAAAAAAA");
        ring.release(slot.slot);
        assert_eq!(ring.empty_slots(), 4);

        std::fs::remove_file(&path).ok();
    }
}
