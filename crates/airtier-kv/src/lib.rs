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
}

/// Storage precision for cached keys & values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPrecision {
    F16,
    Q8_0,
}

impl KvPrecision {
    /// Bytes required per element (approximate for Q8_0 including per-32 f16 scale).
    pub fn bytes_per_element(self, dim: usize) -> usize {
        match self {
            Self::F16 => dim * 2,
            Self::Q8_0 => {
                let blocks = (dim + 31) / 32;
                blocks * 34
            }
        }
    }
}

#[derive(Debug, Clone)]
enum StoredVector {
    F16(Vec<f16>),
    Q8_0 { scales: Vec<f16>, quants: Vec<i8> },
}

impl StoredVector {
    fn encode(src: &[f32], precision: KvPrecision) -> Self {
        match precision {
            KvPrecision::F16 => Self::F16(src.iter().copied().map(f16::from_f32).collect()),
            KvPrecision::Q8_0 => {
                let num_blocks = (src.len() + 31) / 32;
                let mut scales = Vec::with_capacity(num_blocks);
                let mut quants = Vec::with_capacity(src.len());
                for chunk in src.chunks(32) {
                    let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    scales.push(f16::from_f32(d));
                    for &v in chunk {
                        let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                        quants.push(q);
                    }
                }
                Self::Q8_0 { scales, quants }
            }
        }
    }

    fn decode_into(&self, dst: &mut [f32]) {
        match self {
            Self::F16(vals) => {
                for (o, &v) in dst.iter_mut().zip(vals.iter()) {
                    *o = v.to_f32();
                }
            }
            Self::Q8_0 { scales, quants } => {
                for (b, (q_chunk, dst_chunk)) in
                    quants.chunks(32).zip(dst.chunks_mut(32)).enumerate()
                {
                    let d = scales[b].to_f32();
                    for (o, &q) in dst_chunk.iter_mut().zip(q_chunk.iter()) {
                        *o = (q as f32) * d;
                    }
                }
            }
        }
    }
}

/// One physical page holding up to `block_size` tokens of K and V across all layers.
struct KvBlock {
    /// Indexed by `[layer][slot]`
    keys: Vec<Vec<Option<StoredVector>>>,
    values: Vec<Vec<Option<StoredVector>>>,
    prefix_hash: Option<u64>,
    ref_count: usize,
}

impl KvBlock {
    fn new(n_layers: usize, block_size: usize) -> Self {
        Self {
            keys: (0..n_layers).map(|_| vec![None; block_size]).collect(),
            values: (0..n_layers).map(|_| vec![None; block_size]).collect(),
            prefix_hash: None,
            ref_count: 1,
        }
    }

    fn reset(&mut self) {
        for layer in &mut self.keys {
            layer.fill(None);
        }
        for layer in &mut self.values {
            layer.fill(None);
        }
        self.prefix_hash = None;
        self.ref_count = 1;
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
            prefix_hits: 0,
            prefix_misses: 0,
        }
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

    /// Approximate KV memory budget in bytes if all blocks are filled.
    pub fn max_bytes(&self) -> usize {
        let per_vec = self.precision.bytes_per_element(self.kv_dim);
        // 2 for K and V
        self.max_blocks * self.block_size * self.n_layers * 2 * per_vec
    }

    /// Compute prefix hashes for every complete block in `tokens` and return matched block IDs.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<usize>, usize) {
        let mut matched = Vec::new();
        let mut prev_hash = 0u64;
        for chunk in tokens.chunks_exact(self.block_size) {
            let h = hash_block(prev_hash, chunk);
            if let Some(&block_id) = self.prefix_table.get(&h) {
                self.pool[block_id].ref_count += 1;
                matched.push(block_id);
                self.prefix_hits += 1;
                prev_hash = h;
            } else {
                self.prefix_misses += 1;
                break;
            }
        }
        let matched_tokens = matched.len() * self.block_size;
        (matched, matched_tokens)
    }

    /// Register a completed full block's token chunk in the prefix cache.
    pub fn commit_prefix_block(&mut self, block_id: usize, prev_hash: u64, tokens: &[u32]) -> u64 {
        let h = hash_block(prev_hash, tokens);
        self.pool[block_id].prefix_hash = Some(h);
        self.prefix_table.insert(h, block_id);
        h
    }

    pub fn allocate_block(&mut self) -> Result<usize, KvError> {
        if let Some(id) = self.free_list.pop() {
            self.pool[id].reset();
            return Ok(id);
        }
        if self.pool.len() >= self.max_blocks {
            return Err(KvError::OutOfBlocks {
                capacity: self.max_blocks,
            });
        }
        let id = self.pool.len();
        self.pool.push(KvBlock::new(self.n_layers, self.block_size));
        Ok(id)
    }

    pub fn release_block(&mut self, block_id: usize) {
        let block = &mut self.pool[block_id];
        if block.ref_count > 1 {
            block.ref_count -= 1;
            return;
        }
        if let Some(h) = block.prefix_hash.take() {
            self.prefix_table.remove(&h);
        }
        self.free_list.push(block_id);
    }

    /// Write a single token's K/V vectors for `layer` into the sequence's block table.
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
        let block_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        while block_table.len() <= block_idx {
            let new_id = self.allocate_block()?;
            block_table.push(new_id);
        }
        let phys = block_table[block_idx];
        self.pool[phys].keys[layer][slot] = Some(StoredVector::encode(k, self.precision));
        self.pool[phys].values[layer][slot] = Some(StoredVector::encode(v, self.precision));
        Ok(())
    }

    /// Decode a cached K vector into `dst`.
    pub fn read_k(
        &self,
        block_table: &[usize],
        layer: usize,
        pos: usize,
        dst: &mut [f32],
    ) -> Result<(), KvError> {
        let block_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys = *block_table
            .get(block_idx)
            .ok_or(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            })?;
        let vec = self.pool[phys].keys[layer][slot]
            .as_ref()
            .ok_or(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            })?;
        vec.decode_into(dst);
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
        let block_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys = *block_table
            .get(block_idx)
            .ok_or(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            })?;
        let vec = self.pool[phys].values[layer][slot]
            .as_ref()
            .ok_or(KvError::PositionOutOfRange {
                pos,
                len: block_table.len() * self.block_size,
            })?;
        vec.decode_into(dst);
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
            assert!((k[i] - k_out[i]).abs() < 0.03, "k[{i}]: {} vs {}", k[i], k_out[i]);
            assert!((v[i] - v_out[i]).abs() < 0.03, "v[{i}]: {} vs {}", v[i], v_out[i]);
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
}
