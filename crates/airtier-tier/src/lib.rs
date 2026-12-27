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
}
