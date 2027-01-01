pub mod kivi;
pub mod nvme_store;
pub mod quest;
pub mod turboquant;

use half::f16;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use thiserror::Error;

/// Fixed token count per paged KV cache block.
pub const DEFAULT_BLOCK_SIZE: usize = 16;

#[derive(Debug, Error)]
pub enum KvError {
    #[error("out of KV cache blocks (capacity: {capacity})")]
    OutOfBlocks { capacity: usize },
    #[error("invalid KV vector length: expected {expected}, got {got}")]
    LengthMismatch { expected: usize, got: usize },
    #[error("position {pos} out of range for sequence length {len}")]
    PositionOutOfRange { pos: usize, len: usize },
    #[error("layer {layer} out of range for model with {n_layers} layers")]
    InvalidLayer { layer: usize, n_layers: usize },
}

/// Storage precision for cached keys & values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPrecision {
    F16,
    Q8_0,
    Q4_0,
    /// Asymmetric 4-bit: `K` per-channel across full page, `V` per-token (`group=128`).
    Kivi4,
    /// FWHT orthogonal rotation + 3-bit Lloyd-Max Gaussian quant (`group=128`, ~5.1x vs `F16`).
    TurboQuant3,
}

impl KvPrecision {
    /// Bytes required per element (approximate for quantized formats including scales).
    pub fn bytes_per_element(self, dim: usize) -> usize {
        match self {
            Self::F16 => dim * 2,
            Self::Q8_0 => {
                let blocks = (dim + 31) / 32;
                blocks * 34
            }
            Self::Q4_0 => {
                let blocks = (dim + 31) / 32;
                blocks * 18
            }
            Self::Kivi4 => kivi::kivi4_bytes_per_vec(dim),
            Self::TurboQuant3 => turboquant::turbo3_bytes_per_vec(dim),
        }
    }
}

#[derive(Debug, Clone)]
enum KvSlab {
    F16(Vec<f16>),
    Q8_0 { scales: Vec<f16>, quants: Vec<i8> },
    Q4_0 { scales: Vec<f16>, packed: Vec<u8> },
    Kivi4V { mins: Vec<f16>, scales: Vec<f16>, packed: Vec<u8> },
    Kivi4K {
        block_size: usize,
        tail_f16: Vec<f16>,
        mins: Vec<f16>,
        scales: Vec<f16>,
        packed: Vec<u8>,
        quantized: Vec<bool>,
    },
    TurboQuant3 { scales: Vec<f16>, packed: Vec<u8> },
}

impl KvSlab {
    fn new(n_layers: usize, block_size: usize, kv_dim: usize, precision: KvPrecision) -> Self {
        let slots = n_layers * block_size;
        let num_blocks = (kv_dim + 31) / 32;
        match precision {
            KvPrecision::F16 => Self::F16(vec![f16::ZERO; slots * kv_dim]),
            KvPrecision::Q8_0 => Self::Q8_0 {
                scales: vec![f16::ZERO; slots * num_blocks],
                quants: vec![0i8; slots * kv_dim],
            },
            KvPrecision::Q4_0 => Self::Q4_0 {
                scales: vec![f16::ZERO; slots * num_blocks],
                packed: vec![0u8; slots * num_blocks * 16],
            },
            KvPrecision::Kivi4 => Self::Kivi4V {
                mins: vec![f16::ZERO; slots * kivi::kivi_v_num_groups(kv_dim)],
                scales: vec![f16::ZERO; slots * kivi::kivi_v_num_groups(kv_dim)],
                packed: vec![0u8; slots * kivi::kivi_packed_bytes(kv_dim)],
            },
            KvPrecision::TurboQuant3 => Self::TurboQuant3 {
                scales: vec![f16::ZERO; slots * turboquant::turbo3_num_scales(kv_dim)],
                packed: vec![0u8; slots * turboquant::turbo3_packed_bytes(kv_dim)],
            },
        }
    }

    fn new_key(n_layers: usize, block_size: usize, kv_dim: usize, precision: KvPrecision) -> Self {
        match precision {
            KvPrecision::Kivi4 => Self::Kivi4K {
                block_size,
                tail_f16: vec![f16::ZERO; n_layers * block_size * kv_dim],
                mins: vec![f16::ZERO; n_layers * kv_dim],
                scales: vec![f16::ZERO; n_layers * kv_dim],
                packed: vec![0u8; n_layers * block_size * kivi::kivi_packed_bytes(kv_dim)],
                quantized: vec![false; n_layers],
            },
            _ => Self::new(n_layers, block_size, kv_dim, precision),
        }
    }

    fn reset(&mut self) {
        if let Self::Kivi4K { quantized, .. } = self {
            quantized.fill(false);
        }
    }

    fn encode_bytes(&self, out: &mut Vec<u8>) {
        let push_f16_slice = |out: &mut Vec<u8>, s: &[f16]| {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            for &v in s {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        let push_u8_slice = |out: &mut Vec<u8>, s: &[u8]| {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s);
        };
        match self {
            Self::F16(vals) => {
                out.push(0);
                push_f16_slice(out, vals);
            }
            Self::Q8_0 { scales, quants } => {
                out.push(1);
                push_f16_slice(out, scales);
                out.extend_from_slice(&(quants.len() as u32).to_le_bytes());
                for &q in quants {
                    out.push(q as u8);
                }
            }
            Self::Q4_0 { scales, packed } => {
                out.push(2);
                push_f16_slice(out, scales);
                push_u8_slice(out, packed);
            }
            Self::Kivi4V { mins, scales, packed } => {
                out.push(3);
                push_f16_slice(out, mins);
                push_f16_slice(out, scales);
                push_u8_slice(out, packed);
            }
            Self::Kivi4K {
                block_size,
                tail_f16,
                mins,
                scales,
                packed,
                quantized,
            } => {
                out.push(4);
                out.extend_from_slice(&(*block_size as u32).to_le_bytes());
                push_f16_slice(out, tail_f16);
                push_f16_slice(out, mins);
                push_f16_slice(out, scales);
                push_u8_slice(out, packed);
                out.extend_from_slice(&(quantized.len() as u32).to_le_bytes());
                for &q in quantized {
                    out.push(q as u8);
                }
            }
            Self::TurboQuant3 { scales, packed } => {
                out.push(5);
                push_f16_slice(out, scales);
                push_u8_slice(out, packed);
            }
        }
    }

    fn decode_bytes(data: &[u8], off: &mut usize) -> Option<Self> {
        let take_u8 = |off: &mut usize| -> Option<u8> {
            let b = *data.get(*off)?;
            *off += 1;
            Some(b)
        };
        let take_u32 = |off: &mut usize| -> Option<u32> {
            let s = data.get(*off..*off + 4)?;
            *off += 4;
            Some(u32::from_le_bytes(s.try_into().ok()?))
        };
        let take_f16s = |off: &mut usize| -> Option<Vec<f16>> {
            let n = take_u32(off)? as usize;
            let bytes = data.get(*off..*off + n * 2)?;
            *off += n * 2;
            Some(
                bytes
                    .chunks_exact(2)
                    .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
            )
        };
        let take_u8s = |off: &mut usize| -> Option<Vec<u8>> {
            let n = take_u32(off)? as usize;
            let bytes = data.get(*off..*off + n)?;
            *off += n;
            Some(bytes.to_vec())
        };
        let tag = take_u8(off)?;
        match tag {
            0 => Some(Self::F16(take_f16s(off)?)),
            1 => {
                let scales = take_f16s(off)?;
                let quants = take_u8s(off)?.into_iter().map(|b| b as i8).collect();
                Some(Self::Q8_0 { scales, quants })
            }
            2 => Some(Self::Q4_0 {
                scales: take_f16s(off)?,
                packed: take_u8s(off)?,
            }),
            3 => Some(Self::Kivi4V {
                mins: take_f16s(off)?,
                scales: take_f16s(off)?,
                packed: take_u8s(off)?,
            }),
            4 => {
                let block_size = take_u32(off)? as usize;
                let tail_f16 = take_f16s(off)?;
                let mins = take_f16s(off)?;
                let scales = take_f16s(off)?;
                let packed = take_u8s(off)?;
                let quantized = take_u8s(off)?.into_iter().map(|b| b != 0).collect();
                Some(Self::Kivi4K {
                    block_size,
                    tail_f16,
                    mins,
                    scales,
                    packed,
                    quantized,
                })
            }
            5 => Some(Self::TurboQuant3 {
                scales: take_f16s(off)?,
                packed: take_u8s(off)?,
            }),
            _ => None,
        }
    }

    #[inline]
    fn write_slot(&mut self, layer: usize, slot_idx: usize, kv_dim: usize, src: &[f32]) {
        let num_blocks = (kv_dim + 31) / 32;
        match self {
            Self::F16(vals) => {
                let base = slot_idx * kv_dim;
                for (o, &v) in vals[base..base + kv_dim].iter_mut().zip(src.iter()) {
                    *o = f16::from_f32(v);
                }
            }
            Self::Q8_0 { scales, quants } => {
                let s_base = slot_idx * num_blocks;
                let q_base = slot_idx * kv_dim;
                for (b, chunk) in src.chunks(32).enumerate() {
                    let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    scales[s_base + b] = f16::from_f32(d);
                    let dst = &mut quants[q_base + b * 32..q_base + b * 32 + chunk.len()];
                    for (o, &v) in dst.iter_mut().zip(chunk.iter()) {
                        *o = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            Self::Q4_0 { scales, packed } => {
                let s_base = slot_idx * num_blocks;
                let p_base = slot_idx * num_blocks * 16;
                for (b, chunk) in src.chunks(32).enumerate() {
                    let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    scales[s_base + b] = f16::from_f32(d);
                    let dst = &mut packed[p_base + b * 16..p_base + (b + 1) * 16];
                    for (i, o) in dst.iter_mut().enumerate() {
                        let q0 = chunk
                            .get(i)
                            .map(|&v| ((v * inv_d).round().clamp(-8.0, 7.0) as i8 + 8) as u8)
                            .unwrap_or(8);
                        let q1 = chunk
                            .get(i + 16)
                            .map(|&v| ((v * inv_d).round().clamp(-8.0, 7.0) as i8 + 8) as u8)
                            .unwrap_or(8);
                        *o = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    }
                }
            }
            Self::Kivi4V { mins, scales, packed } => {
                let ng = kivi::kivi_v_num_groups(kv_dim);
                let pb = kivi::kivi_packed_bytes(kv_dim);
                kivi::encode_kivi4_v_slot(
                    src,
                    &mut mins[slot_idx * ng..(slot_idx + 1) * ng],
                    &mut scales[slot_idx * ng..(slot_idx + 1) * ng],
                    &mut packed[slot_idx * pb..(slot_idx + 1) * pb],
                );
            }
            Self::Kivi4K {
                block_size,
                tail_f16,
                mins,
                scales,
                packed,
                quantized,
            } => {
                let bs = *block_size;
                let base = slot_idx * kv_dim;
                for (o, &v) in tail_f16[base..base + kv_dim].iter_mut().zip(src.iter()) {
                    *o = f16::from_f32(v);
                }
                let local_slot = slot_idx - layer * bs;
                if local_slot + 1 == bs {
                    let l_tail = &tail_f16[layer * bs * kv_dim..(layer + 1) * bs * kv_dim];
                    let l_mins = &mut mins[layer * kv_dim..(layer + 1) * kv_dim];
                    let l_scales = &mut scales[layer * kv_dim..(layer + 1) * kv_dim];
                    let pb = kivi::kivi_packed_bytes(kv_dim);
                    let l_packed = &mut packed[layer * bs * pb..(layer + 1) * bs * pb];
                    kivi::encode_kivi4_k_page_per_channel(
                        kv_dim, bs, l_tail, l_mins, l_scales, l_packed,
                    );
                    quantized[layer] = true;
                } else {
                    quantized[layer] = false;
                }
            }
            Self::TurboQuant3 { scales, packed } => {
                let ns = turboquant::turbo3_num_scales(kv_dim);
                let pb = turboquant::turbo3_packed_bytes(kv_dim);
                turboquant::encode_turbo3_slot(
                    layer,
                    src,
                    &mut scales[slot_idx * ns..(slot_idx + 1) * ns],
                    &mut packed[slot_idx * pb..(slot_idx + 1) * pb],
                );
            }
        }
    }

    #[inline]
    fn read_slot(&self, layer: usize, slot_idx: usize, kv_dim: usize, dst: &mut [f32]) {
        let num_blocks = (kv_dim + 31) / 32;
        match self {
            Self::F16(vals) => {
                let base = slot_idx * kv_dim;
                for (o, &v) in dst.iter_mut().zip(vals[base..base + kv_dim].iter()) {
                    *o = v.to_f32();
                }
            }
            Self::Q8_0 { scales, quants } => {
                let s_base = slot_idx * num_blocks;
                let q_base = slot_idx * kv_dim;
                for (b, (q_chunk, dst_chunk)) in quants[q_base..q_base + kv_dim]
                    .chunks(32)
                    .zip(dst.chunks_mut(32))
                    .enumerate()
                {
                    let d = scales[s_base + b].to_f32();
                    for (o, &q) in dst_chunk.iter_mut().zip(q_chunk.iter()) {
                        *o = (q as f32) * d;
                    }
                }
            }
            Self::Q4_0 { scales, packed } => {
                let s_base = slot_idx * num_blocks;
                let p_base = slot_idx * num_blocks * 16;
                for (b, (p_chunk, dst_chunk)) in packed[p_base..p_base + num_blocks * 16]
                    .chunks(16)
                    .zip(dst.chunks_mut(32))
                    .enumerate()
                {
                    let d = scales[s_base + b].to_f32();
                    for (i, &byte) in p_chunk.iter().enumerate() {
                        if let Some(o) = dst_chunk.get_mut(i) {
                            *o = ((byte & 0x0F) as i32 - 8) as f32 * d;
                        }
                        if let Some(o) = dst_chunk.get_mut(i + 16) {
                            *o = ((byte >> 4) as i32 - 8) as f32 * d;
                        }
                    }
                }
            }
            Self::Kivi4V { mins, scales, packed } => {
                let ng = kivi::kivi_v_num_groups(kv_dim);
                let pb = kivi::kivi_packed_bytes(kv_dim);
                kivi::decode_kivi4_v_slot(
                    kv_dim,
                    &mins[slot_idx * ng..(slot_idx + 1) * ng],
                    &scales[slot_idx * ng..(slot_idx + 1) * ng],
                    &packed[slot_idx * pb..(slot_idx + 1) * pb],
                    dst,
                );
            }
            Self::Kivi4K {
                block_size: _,
                tail_f16,
                mins,
                scales,
                packed,
                quantized,
            } => {
                if quantized[layer] {
                    let pb = kivi::kivi_packed_bytes(kv_dim);
                    kivi::decode_kivi4_k_slot(
                        kv_dim,
                        &mins[layer * kv_dim..(layer + 1) * kv_dim],
                        &scales[layer * kv_dim..(layer + 1) * kv_dim],
                        &packed[slot_idx * pb..(slot_idx + 1) * pb],
                        dst,
                    );
                } else {
                    let base = slot_idx * kv_dim;
                    for (o, &v) in dst.iter_mut().zip(tail_f16[base..base + kv_dim].iter()) {
                        *o = v.to_f32();
                    }
                }
            }
            Self::TurboQuant3 { scales, packed } => {
                let ns = turboquant::turbo3_num_scales(kv_dim);
                let pb = turboquant::turbo3_packed_bytes(kv_dim);
                turboquant::decode_turbo3_slot(
                    layer,
                    kv_dim,
                    &scales[slot_idx * ns..(slot_idx + 1) * ns],
                    &packed[slot_idx * pb..(slot_idx + 1) * pb],
                    dst,
                );
            }
        }
    }
}

/// One physical page holding up to `block_size` tokens of K and V across all layers.
///
/// Ownership model (fixes the previous `ref_count` conflation):
/// * `lease_count` counts the sequences *currently referencing* this block. A freshly allocated
///   block starts with one lease held by its allocating sequence; `match_prefix` adds a lease per
///   matching sequence; `release_block` drops one.
/// * `cached` marks the block as pinned by the prefix cache. A cached block is **kept allocated**
///   (and remains in `prefix_table`) even when `lease_count` drops to 0, so a committed prefix
///   survives the request that created it and can be reused by later turns. Previously the cache
///   took no reference of its own, so the first `release_block` evicted every committed block and
///   the prefix cache never actually hit across requests.
/// * `evict_seq` is a monotonically increasing last-used stamp used to choose an LRU victim when
///   the pool is full and a new block is needed. Only blocks with `cached && lease_count == 0`
///   are eligible for eviction, so an in-use or freshly matched block is never recycled.
struct KvBlock {
    /// Flat slab storage indexed by `layer * block_size + slot` (zero per-token heap allocs).
    keys: KvSlab,
    values: KvSlab,
    present: Vec<bool>,
    quest: Option<quest::QuestPageBounds>,
    prefix_hash: Option<u64>,
    lease_count: usize,
    cached: bool,
    evict_seq: u64,
}

impl KvBlock {
    fn new(
        n_layers: usize,
        block_size: usize,
        kv_dim: usize,
        precision: KvPrecision,
        use_quest: bool,
    ) -> Self {
        Self {
            keys: KvSlab::new_key(n_layers, block_size, kv_dim, precision),
            values: KvSlab::new(n_layers, block_size, kv_dim, precision),
            present: vec![false; n_layers * block_size],
            quest: use_quest.then(|| quest::QuestPageBounds::new(n_layers, kv_dim)),
            prefix_hash: None,
            lease_count: 1,
            cached: false,
            evict_seq: 0,
        }
    }

    fn reset(&mut self) {
        self.keys.reset();
        self.values.reset();
        self.present.fill(false);
        if let Some(q) = &mut self.quest {
            q.reset();
        }
        self.prefix_hash = None;
        self.lease_count = 1;
        self.cached = false;
        self.evict_seq = 0;
    }
}

/// Paged block KV cache with `F16`/`Q8_0` quantization and prefix-hash reuse for agentic turns.
///
/// Global placement policy: KV blocks always reside in **Tier 2 System RAM** across all supported
/// models so 100% of fast GPU VRAM stays dedicated to hot model weights and hot MoE experts.
pub struct PagedKvCache {
    n_layers: usize,
    kv_dim: usize,
    block_size: usize,
    max_blocks: usize,
    precision: KvPrecision,
    pool: Vec<KvBlock>,
    free_list: Vec<usize>,
    /// Maps cumulative block prefix hash -> physical block id.
    prefix_table: HashMap<u64, usize>,
    /// Monotonic counter backing `evict_seq` LRU stamps.
    evict_counter: u64,
    use_quest: bool,
    nvme_store: Option<nvme_store::NvmeKvStore>,
    pub prefix_hits: usize,
    pub prefix_misses: usize,
}

impl PagedKvCache {
    pub fn new(
        n_layers: usize,
        kv_dim: usize,
        max_tokens: usize,
        block_size: usize,
        precision: KvPrecision,
    ) -> Self {
        let block_size = block_size.max(1);
        let max_blocks = (max_tokens + block_size - 1) / block_size;
        Self {
            n_layers,
            kv_dim,
            block_size,
            max_blocks,
            precision,
            pool: Vec::new(),
            free_list: Vec::new(),
            prefix_table: HashMap::new(),
            evict_counter: 1,
            use_quest: false,
            nvme_store: None,
            prefix_hits: 0,
            prefix_misses: 0,
        }
    }

    /// Attach an optional `LMCache`-style NVMe store for cross-session prefix persistence.
    pub fn with_nvme_store(mut self, store: nvme_store::NvmeKvStore) -> Self {
        self.nvme_store = Some(store);
        self
    }

    /// Enable opt-in `Quest` pre-FWHT min/max page bounds for non-QSA sparse attention.
    pub fn with_quest(mut self, enabled: bool) -> Self {
        self.use_quest = enabled;
        self
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn precision(&self) -> KvPrecision {
        self.precision
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn allocated_blocks(&self) -> usize {
        self.pool.len()
    }

    /// Total outstanding sequence leases across the pool. Once every in-flight request has
    /// released its block table this returns to zero; tests and `/health` use it to detect
    /// lease leaks on error or abort paths.
    pub fn active_leases(&self) -> usize {
        self.pool.iter().map(|b| b.lease_count).sum()
    }

    /// Approximate KV memory budget in bytes if all blocks are filled.
    pub fn max_bytes(&self) -> usize {
        let per_vec = self.precision.bytes_per_element(self.kv_dim);
        // 2 for K and V
        self.max_blocks * self.block_size * self.n_layers * 2 * per_vec
    }

    /// Compute prefix hashes for every complete block in `tokens` and return matched block IDs.
    ///
    /// Each matched block gains one lease for the caller, which **must** be balanced by a matching
    /// `release_block` (the server releases the whole block table when the request ends). Matched
    /// blocks are cache-pinned, so releasing them keeps the data alive for future turns.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<usize>, usize) {
        let mut matched = Vec::new();
        let mut prev_hash = 0u64;
        for chunk in tokens.chunks_exact(self.block_size) {
            let h = hash_block(prev_hash, chunk);
            let block_id = match self.prefix_table.get(&h).copied() {
                Some(id) => id,
                None => {
                    // Transparently reload persisted prefix block from NVMe if configured.
                    let payload = self
                        .nvme_store
                        .as_ref()
                        .and_then(|s| s.get(h).ok().flatten());
                    let Some(bytes) = payload else {
                        self.prefix_misses += 1;
                        break;
                    };
                    let mut off = 0usize;
                    let (Some(keys), Some(values)) = (
                        KvSlab::decode_bytes(&bytes, &mut off),
                        KvSlab::decode_bytes(&bytes, &mut off),
                    ) else {
                        self.prefix_misses += 1;
                        break;
                    };
                    let Some(plen_bytes) = bytes.get(off..off + 4) else {
                        self.prefix_misses += 1;
                        break;
                    };
                    off += 4;
                    let plen = u32::from_le_bytes(plen_bytes.try_into().unwrap()) as usize;
                    let Some(p_bytes) = bytes.get(off..off + plen) else {
                        self.prefix_misses += 1;
                        break;
                    };
                    let Ok(id) = self.allocate_block() else {
                        self.prefix_misses += 1;
                        break;
                    };
                    let block = &mut self.pool[id];
                    block.keys = keys;
                    block.values = values;
                    block.present = p_bytes.iter().map(|&b| b != 0).collect();
                    block.prefix_hash = Some(h);
                    block.cached = true;
                    block.lease_count = 0; // incremented below
                    self.prefix_table.insert(h, id);
                    id
                }
            };
            let seq = self.evict_counter;
            self.evict_counter += 1;
            let block = &mut self.pool[block_id];
            block.lease_count += 1;
            block.evict_seq = seq;
            matched.push(block_id);
            self.prefix_hits += 1;
            prev_hash = h;
        }
        let matched_tokens = matched.len() * self.block_size;
        (matched, matched_tokens)
    }

    /// Chain hash across every *complete* block in `tokens`.
    ///
    /// The server uses this to seed the commit hash chain after a prefix match: newly committed
    /// blocks must chain onto the matched prefix (`chain_hash(matched_tokens)`) rather than
    /// restart from 0, otherwise `match_prefix` would never reproduce their hashes and the prefix
    /// cache would silently stop working beyond the first request.
    pub fn chain_hash(&self, tokens: &[u32]) -> u64 {
        let mut prev = 0u64;
        for chunk in tokens.chunks_exact(self.block_size) {
            prev = hash_block(prev, chunk);
        }
        prev
    }

    /// Register a completed full block's token chunk in the prefix cache.
    ///
    /// Idempotent: re-committing identical content to an already-cached block is a no-op. The
    /// `prefix_table` mapping is *owned* by whichever block first claimed a hash: a block never
    /// hijacks another block's entry, and a stale mapping is dropped only when this block still
    /// owns it. Without this, two blocks holding the same content would clobber each other's
    /// table entry and a later eviction could delete the wrong (still-living) block's mapping.
    pub fn commit_prefix_block(&mut self, block_id: usize, prev_hash: u64, tokens: &[u32]) -> u64 {
        let h = hash_block(prev_hash, tokens);
        if block_id >= self.pool.len() {
            // Out-of-range ids are ignored rather than panicking: the server must stay alive even
            // on a buggy caller. The COW / match paths only ever hand back valid ids.
            return h;
        }
        {
            let block = &mut self.pool[block_id];
            if block.cached && block.prefix_hash == Some(h) {
                return h;
            }
            if let Some(old_h) = block.prefix_hash {
                if old_h != h && self.prefix_table.get(&old_h) == Some(&block_id) {
                    self.prefix_table.remove(&old_h);
                }
            }
            block.prefix_hash = Some(h);
            block.cached = true;
            let seq = self.evict_counter;
            self.evict_counter += 1;
            block.evict_seq = seq;
        }
        // Only claim the table slot when the hash is unclaimed or already ours.
        if !matches!(self.prefix_table.get(&h), Some(&owner) if owner != block_id) {
            self.prefix_table.insert(h, block_id);
        }
        h
    }

    pub fn allocate_block(&mut self) -> Result<usize, KvError> {
        if let Some(id) = self.free_list.pop() {
            self.pool[id].reset();
            return Ok(id);
        }
        if self.pool.len() < self.max_blocks {
            let id = self.pool.len();
            self.pool.push(KvBlock::new(
                self.n_layers,
                self.block_size,
                self.kv_dim,
                self.precision,
                self.use_quest,
            ));
            return Ok(id);
        }
        // Pool is full: recycle the least-recently-used cache-pinned block that no sequence holds.
        if let Some(id) = self.evict_lru() {
            self.pool[id].reset();
            return Ok(id);
        }
        Err(KvError::OutOfBlocks {
            capacity: self.max_blocks,
        })
    }

    /// Drop one lease from `block_id`. The block is returned to the free list only when no lease
    /// remains *and* it is not pinned by the prefix cache; a pinned block stays allocated so the
    /// committed prefix remains reusable. Out-of-range ids are ignored (never panic the server).
    pub fn release_block(&mut self, block_id: usize) {
        if block_id >= self.pool.len() {
            // Out-of-range ids are ignored rather than panicking the server (see commit_prefix_block).
            return;
        }
        {
            let block = &mut self.pool[block_id];
            block.lease_count = block.lease_count.saturating_sub(1);
            if block.lease_count == 0 {
                if block.cached {
                    let seq = self.evict_counter;
                    self.evict_counter += 1;
                    block.evict_seq = seq;
                } else {
                    self.free_list.push(block_id);
                }
            }
        }
    }

    /// Choose the LRU cache-pinned block with no active lease and unpin it. Returns its id, or
    /// `None` when every allocated block is in use or uncommitted.
    fn evict_lru(&mut self) -> Option<usize> {
        let mut victim: Option<(u64, usize)> = None;
        for (id, block) in self.pool.iter().enumerate() {
            if block.cached && block.lease_count == 0 {
                match victim {
                    Some((best_seq, _)) if best_seq <= block.evict_seq => {}
                    _ => victim = Some((block.evict_seq, id)),
                }
            }
        }
        let (_, id) = victim?;
        if let Some(h) = self.pool[id].prefix_hash.take() {
            if let Some(store) = &self.nvme_store {
                let mut payload = Vec::new();
                self.pool[id].keys.encode_bytes(&mut payload);
                self.pool[id].values.encode_bytes(&mut payload);
                payload.extend_from_slice(&(self.pool[id].present.len() as u32).to_le_bytes());
                for &p in &self.pool[id].present {
                    payload.push(p as u8);
                }
                let _ = store.put(h, &payload);
            }
            // Only drop the mapping if it still points at this block; another block may have
            // claimed the hash since (see commit_prefix_block ownership rules).
            if self.prefix_table.get(&h) == Some(&id) {
                self.prefix_table.remove(&h);
            }
        }
        self.pool[id].cached = false;
        Some(id)
    }

    /// Remove every cache-pinned block that no sequence currently holds. In-use blocks are left
    /// untouched. Useful for tests and for freeing prefix memory between unrelated workloads.
    pub fn clear_prefix_cache(&mut self) {
        let mut to_free = Vec::new();
        for (id, block) in self.pool.iter().enumerate() {
            if block.cached && block.lease_count == 0 {
                if let Some(h) = block.prefix_hash {
                    if self.prefix_table.get(&h) == Some(&id) {
                        self.prefix_table.remove(&h);
                    }
                }
                to_free.push(id);
            }
        }
        for id in to_free {
            let block = &mut self.pool[id];
            block.cached = false;
            block.prefix_hash = None;
            self.free_list.push(id);
        }
    }

    /// Write a single token's K/V vectors for `layer` into the sequence's block table.
    ///
    /// Copy-on-write: if the target block is cache-pinned or shared with another lease, it is
    /// cloned into a private block first (and the shared lease dropped) so a diverging continuation
    /// can never corrupt the cached prefix other sequences are reading.
    pub fn write_kv(
        &mut self,
        block_table: &mut Vec<usize>,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvError> {
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err(KvError::LengthMismatch {
                expected: self.kv_dim,
                got: k.len().max(v.len()),
            });
        }
        if layer >= self.n_layers {
            return Err(KvError::InvalidLayer {
                layer,
                n_layers: self.n_layers,
            });
        }
        let block_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        while block_table.len() <= block_idx {
            let new_id = self.allocate_block()?;
            block_table.push(new_id);
        }

        // Copy-on-write a shared / cache-pinned block before mutating it.
        let phys = block_table[block_idx];
        if self.pool[phys].cached || self.pool[phys].lease_count > 1 {
            let new_id = self.allocate_block()?;
            let (keys, values, present, quest) = {
                let src = &self.pool[phys];
                (src.keys.clone(), src.values.clone(), src.present.clone(), src.quest.clone())
            };
            {
                let dst = &mut self.pool[new_id];
                dst.keys = keys;
                dst.values = values;
                dst.present = present;
                dst.quest = quest;
                dst.prefix_hash = None;
                dst.cached = false;
                dst.lease_count = 1;
                dst.evict_seq = 0;
            }
            block_table[block_idx] = new_id;
            // Drop this sequence's lease on the shared original; it stays pinned by the cache.
            self.release_block(phys);
        }

        let phys = block_table[block_idx];
        let slot_idx = layer * self.block_size + slot;
        let block = &mut self.pool[phys];
        block.keys.write_slot(layer, slot_idx, self.kv_dim, k);
        block.values.write_slot(layer, slot_idx, self.kv_dim, v);
        if let Some(qb) = &mut block.quest {
            // Observe pre-FWHT unrotated key so Quest bounding boxes stay maximally selective
            // even when paired with TurboQuant3.
            qb.observe(layer, k);
        }
        block.present[slot_idx] = true;
        Ok(())
    }

    /// Select sink + top-k middle logical block indices for `block_table` using Quest bounds.
    /// Returns all logical block indices when Quest is disabled.
    pub fn select_top_k_pages(
        &self,
        block_table: &[usize],
        layer: usize,
        q: &[f32],
        sink_start: usize,
        sink_recent: usize,
        top_k_middle: usize,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let n = block_table.len();
        if !self.use_quest || n <= sink_start + sink_recent + top_k_middle {
            out.extend(0..n);
            return;
        }
        let mid_start = sink_start.min(n);
        let mid_end = n.saturating_sub(sink_recent).max(mid_start);
        out.extend(0..mid_start);
        let mut scored: Vec<(f32, usize)> = (mid_start..mid_end)
            .map(|bi| {
                let score = self.pool[block_table[bi]]
                    .quest
                    .as_ref()
                    .map_or(f32::INFINITY, |qb| qb.upper_bound_score(layer, q));
                (score, bi)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, bi) in scored.iter().take(top_k_middle) {
            out.push(bi);
        }
        out.extend(mid_end..n);
        out.sort_unstable();
        out.dedup();
    }

    /// Decode a cached K vector into `dst`.
    pub fn read_k(
        &self,
        block_table: &[usize],
        layer: usize,
        pos: usize,
        dst: &mut [f32],
    ) -> Result<(), KvError> {
        if layer >= self.n_layers {
            return Err(KvError::InvalidLayer {
                layer,
                n_layers: self.n_layers,
            });
        }
        let block_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys = *block_table
            .get(block_idx)
            .ok_or(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            })?;
        let slot_idx = layer * self.block_size + slot;
        let block = &self.pool[phys];
        if !block.present[slot_idx] {
            return Err(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            });
        }
        block.keys.read_slot(layer, slot_idx, self.kv_dim, dst);
        Ok(())
    }

    /// Decode a cached V vector into `dst`.
    pub fn read_v(
        &self,
        block_table: &[usize],
        layer: usize,
        pos: usize,
        dst: &mut [f32],
    ) -> Result<(), KvError> {
        if layer >= self.n_layers {
            return Err(KvError::InvalidLayer {
                layer,
                n_layers: self.n_layers,
            });
        }
        let block_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys = *block_table
            .get(block_idx)
            .ok_or(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            })?;
        let slot_idx = layer * self.block_size + slot;
        let block = &self.pool[phys];
        if !block.present[slot_idx] {
            return Err(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            });
        }
        block.values.read_slot(layer, slot_idx, self.kv_dim, dst);
        Ok(())
    }
}

pub fn hash_block(prev_hash: u64, tokens: &[u32]) -> u64 {
    let mut hasher = DefaultHasher::new();
    prev_hash.hash(&mut hasher);
    tokens.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_roundtrip_and_memory() {
        let mut cache = PagedKvCache::new(2, 64, 64, 16, KvPrecision::Q4_0);
        let mut bt = vec![cache.allocate_block().unwrap()];
        let k: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.1).collect();
        let v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin() * 2.0).collect();
        cache.write_kv(&mut bt, 0, 0, &k, &v).unwrap();
        let mut k_out = vec![0.0f32; 64];
        let mut v_out = vec![0.0f32; 64];
        cache.read_k(&bt, 0, 0, &mut k_out).unwrap();
        cache.read_v(&bt, 0, 0, &mut v_out).unwrap();
        for i in 0..64 {
            assert!((k_out[i] - k[i]).abs() <= 0.25, "k[{i}]: got={} ref={}", k_out[i], k[i]);
            assert!((v_out[i] - v[i]).abs() <= 0.20, "v[{i}]: got={} ref={}", v_out[i], v[i]);
        }
        assert_eq!(KvPrecision::Q4_0.bytes_per_element(256), 144);
        assert!(KvPrecision::Q4_0.bytes_per_element(256) < KvPrecision::Q8_0.bytes_per_element(256));
    }

    #[test]
    fn q8_0_roundtrip_accuracy() {
        let mut cache = PagedKvCache::new(2, 64, 64, 16, KvPrecision::Q8_0);
        let mut table = Vec::new();
        let k: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let v: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05).collect();

        cache.write_kv(&mut table, 0, 5, &k, &v).unwrap();

        let mut k_out = vec![0.0f32; 64];
        let mut v_out = vec![0.0f32; 64];
        cache.read_k(&table, 0, 5, &mut k_out).unwrap();
        cache.read_v(&table, 0, 5, &mut v_out).unwrap();

        for i in 0..64 {
            assert!(
                (k[i] - k_out[i]).abs() < 0.03,
                "k[{i}]: {} vs {}",
                k[i],
                k_out[i]
            );
            assert!(
                (v[i] - v_out[i]).abs() < 0.03,
                "v[{i}]: {} vs {}",
                v[i],
                v_out[i]
            );
        }
    }

    #[test]
    fn prefix_cache_reuses_matching_blocks() {
        let mut cache = PagedKvCache::new(1, 32, 128, 16, KvPrecision::Q8_0);
        let b0 = cache.allocate_block().unwrap();
        let b1 = cache.allocate_block().unwrap();

        let prompt: Vec<u32> = (1..=36).collect();
        let h0 = cache.commit_prefix_block(b0, 0, &prompt[0..16]);
        let _h1 = cache.commit_prefix_block(b1, h0, &prompt[16..32]);

        let (matched, matched_tokens) = cache.match_prefix(&prompt);
        assert_eq!(matched, vec![b0, b1]);
        assert_eq!(matched_tokens, 32);
        assert_eq!(cache.prefix_hits, 2);

        // Diverging prompt matches only block 0.
        let mut prompt2 = prompt.clone();
        prompt2[20] = 9999;
        let (matched2, matched_tokens2) = cache.match_prefix(&prompt2);
        assert_eq!(matched2, vec![b0]);
        assert_eq!(matched_tokens2, 16);
        assert_eq!(cache.prefix_misses, 1);
    }

    #[test]
    fn q8_0_saves_almost_half_memory_vs_f16() {
        let f16_cache = PagedKvCache::new(32, 1024, 16384, 16, KvPrecision::F16);
        let q8_cache = PagedKvCache::new(32, 1024, 16384, 16, KvPrecision::Q8_0);
        let ratio = q8_cache.max_bytes() as f64 / f16_cache.max_bytes() as f64;
        assert!(ratio < 0.56, "expected ~0.53, got {ratio}");
    }

    // --- ownership / prefix-cache-survival tests (regressions for the ref_count conflation) ---

    /// A committed block must survive the release of the request that created it and be reusable.
    #[test]
    fn committed_block_survives_release_and_is_reused() {
        let mut cache = PagedKvCache::new(1, 32, 128, 16, KvPrecision::F16);
        let prompt: Vec<u32> = (1..=16).collect();

        // Turn 1: allocate, fill, commit, then release (as the server does at end of request).
        let b0 = cache.allocate_block().unwrap();
        let k: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let mut table = vec![b0];
        cache.write_kv(&mut table, 0, 0, &k, &k).unwrap();
        cache.commit_prefix_block(b0, 0, &prompt);
        cache.release_block(b0);

        // The block is still allocated (pinned) and still matchable.
        assert_eq!(cache.allocated_blocks(), 1);
        let (matched, matched_tokens) = cache.match_prefix(&prompt);
        assert_eq!(
            matched,
            vec![b0],
            "committed prefix must survive request release"
        );
        assert_eq!(matched_tokens, 16);
        assert_eq!(cache.prefix_hits, 1);

        // The cached K/V data is still intact after release + rematch.
        let mut k_out = vec![0.0f32; 32];
        cache.read_k(&matched, 0, 0, &mut k_out).unwrap();
        for i in 0..32 {
            assert!(
                (k[i] - k_out[i]).abs() < 1e-3,
                "k[{i}] corrupted after release"
            );
        }
    }

    /// Two sequences matching the same prefix must not corrupt each other via copy-on-write.
    #[test]
    fn copy_on_write_isolates_diverging_continuations() {
        let mut cache = PagedKvCache::new(1, 32, 256, 16, KvPrecision::F16);
        let prompt: Vec<u32> = (1..=16).collect();

        // Establish a cached prefix block with known K/V.
        let b0 = cache.allocate_block().unwrap();
        let k0: Vec<f32> = vec![1.0; 32];
        let v0: Vec<f32> = vec![2.0; 32];
        let mut t0 = vec![b0];
        cache.write_kv(&mut t0, 0, 0, &k0, &v0).unwrap();
        cache.commit_prefix_block(b0, 0, &prompt);
        cache.release_block(b0);

        // Sequence A matches and writes a *different* V at pos 0 (diverging continuation).
        let (mut table_a, _) = cache.match_prefix(&prompt);
        let v_a: Vec<f32> = vec![9.0; 32];
        cache.write_kv(&mut table_a, 0, 0, &k0, &v_a).unwrap();

        // Sequence B matches the same prefix and must still see the original cached V.
        let (table_b, _) = cache.match_prefix(&prompt);
        let mut v_b_out = vec![0.0f32; 32];
        cache.read_v(&table_b, 0, 0, &mut v_b_out).unwrap();
        for &x in &v_b_out {
            assert!(
                (x - 2.0).abs() < 1e-3,
                "B saw A's write: prefix was corrupted ({x})"
            );
        }

        // A sees its own written value.
        let mut a_out = vec![0.0f32; 32];
        cache.read_v(&table_a, 0, 0, &mut a_out).unwrap();
        for &x in &a_out {
            assert!((x - 9.0).abs() < 1e-3, "A's own write lost ({x})");
        }

        // Releasing both leases leaves the pinned prefix intact and reusable.
        for b in table_a {
            cache.release_block(b);
        }
        for b in table_b {
            cache.release_block(b);
        }
        let (matched, _) = cache.match_prefix(&prompt);
        assert!(
            !matched.is_empty(),
            "prefix must remain reusable after both sequences release"
        );
    }

    /// When the pool is full, eviction must recycle an unpinned cached block, never an in-use one.
    #[test]
    fn lru_eviction_prefers_unpinned_blocks() {
        // max_blocks = 2 -> pool can hold exactly two blocks.
        let mut cache = PagedKvCache::new(1, 32, 32, 16, KvPrecision::F16);
        let b0 = cache.allocate_block().unwrap(); // slot 0
        let b1 = cache.allocate_block().unwrap(); // slot 1 (pool now full)

        // Commit b0 then release it: b0 becomes cache-pinned with zero leases (evictable).
        let prompt0: Vec<u32> = (1..=16).collect();
        cache.commit_prefix_block(b0, 0, &prompt0);
        cache.release_block(b0); // b0 lease 1 -> 0, still cached

        // b1 is still leased (in use), so it must NOT be evicted. Allocating forces eviction of b0.
        let b2 = cache.allocate_block().unwrap();
        assert_ne!(b2, b1, "in-use block must never be evicted");
        assert_eq!(
            b2, b0,
            "the unpinned cached block should be the eviction victim"
        );

        // b0's prefix mapping is gone (it was evicted), b1's data is untouched.
        let (matched, _) = cache.match_prefix(&prompt0);
        assert!(
            matched.is_empty(),
            "evicted block must no longer be matchable"
        );
    }

    /// Re-committing identical content is a no-op; re-committing different content drops the old map.
    #[test]
    fn commit_is_idempotent_and_drops_stale_mapping() {
        let mut cache = PagedKvCache::new(1, 32, 128, 16, KvPrecision::F16);
        let b0 = cache.allocate_block().unwrap();
        let tokens_a: Vec<u32> = (1..=16).collect();
        let tokens_b: Vec<u32> = (100..=115).collect();

        let h_a = cache.commit_prefix_block(b0, 0, &tokens_a);
        let h_a_again = cache.commit_prefix_block(b0, 0, &tokens_a);
        assert_eq!(
            h_a, h_a_again,
            "re-commit of identical content must be idempotent"
        );
        assert_eq!(cache.match_prefix(&tokens_a).1, 16);

        // Re-commit different content: the old hash must be removed (no orphan).
        let h_b = cache.commit_prefix_block(b0, 0, &tokens_b);
        assert_ne!(h_a, h_b);
        assert_eq!(
            cache.match_prefix(&tokens_a).1,
            0,
            "stale hash must no longer match"
        );
        assert_eq!(cache.match_prefix(&tokens_b).1, 16, "new hash must match");
    }

    /// Out-of-range / invalid inputs must not panic the (server) process.
    #[test]
    fn invalid_inputs_are_rejected_not_panics() {
        let mut cache = PagedKvCache::new(1, 32, 64, 16, KvPrecision::F16);
        let b0 = cache.allocate_block().unwrap();
        let _ = cache.commit_prefix_block(b0, 0, &(1..=16).collect::<Vec<u32>>());

        // Out-of-range release/commit are ignored, not panics.
        cache.release_block(999);
        let _ = cache.commit_prefix_block(999, 0, &(1..=16).collect::<Vec<u32>>());

        // Wrong layer on write/read returns an error instead of indexing out of bounds.
        let k = vec![0.0f32; 32];
        let mut table = Vec::new();
        let err = cache.write_kv(&mut table, 5, 0, &k, &k);
        assert!(matches!(
            err,
            Err(KvError::InvalidLayer {
                layer: 5,
                n_layers: 1
            })
        ));

        let mut dst = vec![0.0f32; 32];
        assert!(cache.read_k(&table, 5, 0, &mut dst).is_err());
        assert!(cache.read_v(&table, 5, 0, &mut dst).is_err());
    }

    /// clear_prefix_cache drops unpinned cached blocks but leaves in-use blocks allocated.
    #[test]
    fn clear_prefix_cache_respects_active_leases() {
        let mut cache = PagedKvCache::new(1, 32, 128, 16, KvPrecision::F16);
        let prompt0: Vec<u32> = (1..=16).collect();
        let prompt1: Vec<u32> = (100..=115).collect();

        let b0 = cache.allocate_block().unwrap();
        cache.commit_prefix_block(b0, 0, &prompt0);
        cache.release_block(b0); // b0 pinned, lease 0

        let b1 = cache.allocate_block().unwrap();
        cache.commit_prefix_block(b1, 0, &prompt1);
        // b1 still leased (not released) -> must survive clear.
        cache.clear_prefix_cache();

        assert_eq!(
            cache.allocated_blocks(),
            2,
            "in-use b1 must remain allocated"
        );
        assert!(
            cache.match_prefix(&prompt1).0.contains(&b1),
            "leased b1 still matchable"
        );
        // b0 was unpinned+cached -> evicted by clear; re-match returns it to the free pool.
        let b2 = cache.allocate_block().unwrap();
        assert_eq!(b2, b0, "cleared block should be reusable");
    }

    /// `chain_hash` must equal the running hash a caller gets by committing blocks in order.
    #[test]
    fn chain_hash_matches_sequential_commit_chain() {
        let mut cache = PagedKvCache::new(1, 32, 256, 16, KvPrecision::F16);
        let tokens: Vec<u32> = (1..=48).collect(); // 3 blocks of 16
        let mut prev = 0u64;
        let b0 = cache.allocate_block().unwrap();
        prev = cache.commit_prefix_block(b0, prev, &tokens[0..16]);
        let b1 = cache.allocate_block().unwrap();
        prev = cache.commit_prefix_block(b1, prev, &tokens[16..32]);
        let b2 = cache.allocate_block().unwrap();
        let final_prev = cache.commit_prefix_block(b2, prev, &tokens[32..48]);
        assert_eq!(
            cache.chain_hash(&tokens),
            final_prev,
            "chain_hash must equal the running sequential commit chain"
        );
    }

    /// The server seeds post-match commits with `chain_hash(matched)`. Without that seeding the
    /// new blocks hash from 0 and can never be matched again, so the prefix cache silently dies
    /// after the first request. This reproduces the multi-request flow end to end.
    #[test]
    fn partial_match_commit_chains_onto_matched_prefix() {
        let mut cache = PagedKvCache::new(1, 32, 256, 16, KvPrecision::F16);
        let tokens: Vec<u32> = (1..=64).collect(); // 4 blocks

        // Request 1: commit only the first two blocks (a 32-token prompt).
        let b0 = cache.allocate_block().unwrap();
        let prev = cache.commit_prefix_block(b0, 0, &tokens[0..16]);
        let b1 = cache.allocate_block().unwrap();
        let _ = cache.commit_prefix_block(b1, prev, &tokens[16..32]);
        cache.release_block(b0);
        cache.release_block(b1);

        // Request 2: a 64-token prompt. Blocks 0-1 match; seed prev from the matched prefix
        // (the fix) and commit blocks 2-3 onto that chain.
        let (mut tbl, matched) = cache.match_prefix(&tokens);
        assert_eq!(matched, 32);
        let mut prev = cache.chain_hash(&tokens[..matched]);
        for bi in 2..4 {
            let b = cache.allocate_block().unwrap();
            prev = cache.commit_prefix_block(b, prev, &tokens[bi * 16..(bi + 1) * 16]);
            tbl.push(b);
        }
        for b in &tbl {
            cache.release_block(*b);
        }

        // Request 3: the full 64-token prompt must now match all four blocks.
        let (m, mt) = cache.match_prefix(&tokens);
        assert_eq!(
            mt, 64,
            "blocks committed after a partial match must chain onto the matched prefix"
        );
        assert_eq!(m.len(), 4);
    }

    /// Two blocks holding identical content must not clobber each other's table entry: the first
    /// committer keeps ownership, so a later eviction can never delete the wrong block's mapping.
    #[test]
    fn duplicate_content_commit_does_not_hijack_owner() {
        let mut cache = PagedKvCache::new(1, 32, 128, 16, KvPrecision::F16);
        let tokens: Vec<u32> = (1..=16).collect();
        let a = cache.allocate_block().unwrap();
        let b = cache.allocate_block().unwrap();
        cache.commit_prefix_block(a, 0, &tokens); // a owns hash h
        cache.commit_prefix_block(b, 0, &tokens); // same content; b must NOT hijack a's entry
        let (matched, _) = cache.match_prefix(&tokens);
        assert_eq!(
            matched,
            vec![a],
            "the first committer must keep ownership of the hash"
        );
    }

    #[test]
    fn slab_roundtrip_all_precisions_and_layers() {
        for (prec, tol) in [
            (KvPrecision::F16, 1e-2f32),
            (KvPrecision::Q8_0, 0.05f32),
            (KvPrecision::Q4_0, 0.30f32),
        ] {
            let mut cache = PagedKvCache::new(3, 64, 64, 16, prec);
            let mut bt = vec![cache.allocate_block().unwrap()];
            for layer in 0..3 {
                for pos in 0..16 {
                    let k: Vec<f32> = (0..64)
                        .map(|i| (((i + pos * 7 + layer * 13) as f32) * 0.13).sin() * 2.0)
                        .collect();
                    let v: Vec<f32> = (0..64)
                        .map(|i| (((i + pos * 5 + layer * 11) as f32) * 0.17).cos() * 2.0)
                        .collect();
                    cache.write_kv(&mut bt, layer, pos, &k, &v).unwrap();
                }
            }
            let mut k_out = vec![0.0f32; 64];
            let mut v_out = vec![0.0f32; 64];
            for layer in 0..3 {
                for pos in 0..16 {
                    cache.read_k(&bt, layer, pos, &mut k_out).unwrap();
                    cache.read_v(&bt, layer, pos, &mut v_out).unwrap();
                    for i in 0..64 {
                        let rk = (((i + pos * 7 + layer * 13) as f32) * 0.13).sin() * 2.0;
                        let rv = (((i + pos * 5 + layer * 11) as f32) * 0.17).cos() * 2.0;
                        assert!((k_out[i] - rk).abs() <= tol, "{prec:?} l={layer} p={pos} k[{i}]");
                        assert!((v_out[i] - rv).abs() <= tol, "{prec:?} l={layer} p={pos} v[{i}]");
                    }
                }
            }
        }
    }

    #[test]
    fn paged_kv_quest_with_turboquant3_finds_needle() {
        let dim = 64usize;
        let bs = 4usize;
        let n_pages = 20usize;
        let mut cache = PagedKvCache::new(1, dim, n_pages * bs, bs, KvPrecision::TurboQuant3)
            .with_quest(true);
        let mut bt = Vec::new();
        for pos in 0..n_pages * bs {
            let mut k = vec![0.05f32; dim];
            if pos == 13 * bs + 2 {
                k[19] = 15.0; // Needle in logical page 13.
            }
            let v = vec![0.1f32; dim];
            cache.write_kv(&mut bt, 0, pos, &k, &v).unwrap();
        }
        let mut q = vec![0.0f32; dim];
        q[19] = 1.0;
        let mut sel = Vec::new();
        cache.select_top_k_pages(&bt, 0, &q, 1, 2, 2, &mut sel);
        assert!(sel.contains(&0), "start sink missing");
        assert!(sel.contains(&13), "needle page 13 missed: {sel:?}");
        assert!(sel.contains(&(n_pages - 1)) && sel.contains(&(n_pages - 2)), "recent sinks missing");
        assert_eq!(sel.len(), 5);
    }

    #[test]
    fn nvme_store_evicts_and_restores_prefix_block() {
        let tmp = std::env::temp_dir().join(format!("airtier_paged_nvme_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let store = nvme_store::NvmeKvStore::open(&tmp, 0xCAFE_BABE, 8).unwrap();
        let mut cache = PagedKvCache::new(1, 64, 32, 16, KvPrecision::Q8_0) // max 2 blocks in RAM
            .with_nvme_store(store);

        let p0: Vec<u32> = (0..16).collect();
        let p1: Vec<u32> = (100..116).collect();
        let p2: Vec<u32> = (200..216).collect();
        let mut bt = Vec::new();
        for i in 0..16 {
            let k: Vec<f32> = (0..64).map(|j| (i * 3 + j) as f32 * 0.01).collect();
            let v: Vec<f32> = (0..64).map(|j| (i * 5 + j) as f32 * -0.01).collect();
            cache.write_kv(&mut bt, 0, i, &k, &v).unwrap();
        }
        cache.commit_prefix_block(bt[0], 0, &p0);
        cache.release_block(bt[0]);

        // Fill block 1 and commit.
        let mut bt1 = Vec::new();
        cache.write_kv(&mut bt1, 0, 0, &vec![0.1; 64], &vec![0.2; 64]).unwrap();
        cache.commit_prefix_block(bt1[0], 0, &p1);
        cache.release_block(bt1[0]);

        // Allocating block 2 evicts p0 from RAM -> automatically saved to NVMe.
        let b2 = cache.allocate_block().unwrap();
        cache.commit_prefix_block(b2, 0, &p2);
        cache.release_block(b2);
        assert!(!cache.prefix_table.contains_key(&hash_block(0, &p0)));

        // Matching p0 reloads it transparently from NVMe!
        let (matched, matched_toks) = cache.match_prefix(&p0);
        assert_eq!(matched_toks, 16);
        assert_eq!(matched.len(), 1);
        let mut k_out = vec![0.0f32; 64];
        cache.read_k(&matched, 0, 5, &mut k_out).unwrap();
        let expected_5_10 = (5 * 3 + 10) as f32 * 0.01;
        assert!((k_out[10] - expected_5_10).abs() < 0.02, "got {} vs {expected_5_10}", k_out[10]);
        cache.release_block(matched[0]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
