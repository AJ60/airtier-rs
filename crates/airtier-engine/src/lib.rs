pub mod expert_store;
pub mod grammar;
pub mod moe;
pub mod nemochonk;
pub mod qwen35;
pub mod qwen4exp;
pub mod speculative;
pub mod ssd_ngram;
pub mod telemetry;
pub mod tokenizer;

/// Maximum tokens per batched forward pass (configurable via `AIRTIER_BATCH_MAX`, default 8).
/// CUDA kernels currently support batches up to 16 (`dispatch_matmul_t<1..=16>`).
pub fn batch_max() -> usize {
    std::env::var("AIRTIER_BATCH_MAX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(1, 16)
}

#[inline]
fn prefetch_enabled() -> bool {
    static PREFETCH_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PREFETCH_ENABLED.get_or_init(|| {
        std::env::var("AIRTIER_PREFETCH")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

#[inline]
fn mtp_cpu_enabled() -> bool {
    static MTP_CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MTP_CPU.get_or_init(|| {
        std::env::var("AIRTIER_MTP_CPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// True when the model fits within 80% of total system RAM, so the OS page cache can hold
/// the whole mmap working set and a duplicate heap RAM expert pool would only waste
/// memory/bandwidth. Override with `AIRTIER_RAM_TIER=1` (force enable) or `=0` (disable).
fn model_fits_in_ram(path: &std::path::Path) -> bool {
    match std::env::var("AIRTIER_RAM_TIER").ok().as_deref() {
        Some("1") | Some("true") => return false,
        Some("0") | Some("false") => return true,
        _ => {}
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let model_bytes = meta.len();
    if model_bytes == 0 {
        return false;
    }
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let total = sys.total_memory();
    total > 0 && model_bytes <= total.saturating_mul(4) / 5
}

pub use tokenizer::{DecodeState, GgufTokenizer, TokenizerModel};
pub use nemochonk::{NemochonkConfig, NemochonkLayerKind};
pub use qwen35::{PrismHadamard, Qwen35Config, Qwen35Engine};
pub use qwen4exp::Qwen4ExpConfig;

use crate::expert_store::ExpertStore;
use airtier_backend::{BackendError, ComputeBackend};
use airtier_format::{GgmlType, GgufFile, MetadataValue};
use airtier_kv::{DEFAULT_BLOCK_SIZE, KvError, KvPrecision, PagedKvCache};
use airtier_tier::{DoubleBufferRing, ExpertKey, SlruExpertCache};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("missing GGUF metadata key: {0}")]
    MissingMetadata(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("kv cache error: {0}")]
    Kv(#[from] KvError),
    #[error("unsupported weight dtype for embedding/norm: {0:?}")]
    UnsupportedType(GgmlType),
    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),
}

impl From<BackendError> for EngineError {
    fn from(e: BackendError) -> Self {
        EngineError::Backend(e.to_string())
    }
}

/// Core transformer hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub n_layers: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub logit_scale: f32,
    pub final_logit_softcap: Option<f32>,
    pub post_norm_eps: f32,
    /// True for models using split-half GPT-NeoX RoPE (`LLAMA_ROPE_TYPE_NEOX`: `muse-glimmer`, `qwen*`, `gemma*`, `phi3`).
    pub use_neox_rope: bool,
    /// Optional sliding-window attention span (tokens) when `sliding_window_pattern[layer]` is true.
    pub sliding_window: Option<usize>,
    pub sliding_window_pattern: Vec<bool>,
    /// Nemochonk-specific config (Some when architecture == "nemochonk").
    pub nemochonk: Option<NemochonkConfig>,
}

impl ModelConfig {
    pub fn is_nemochonk(&self) -> bool {
        self.architecture == "nemochonk"
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture".into()))?
            .to_string();

        let get_u64 = |suffix: &str| -> Result<usize, EngineError> {
            let key = format!("{arch}.{suffix}");
            gguf.metadata
                .get(&key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| EngineError::MissingMetadata(key))
        };

        let get_f32_or = |suffix: &str, default: f32| -> f32 {
            match gguf.metadata.get(&format!("{arch}.{suffix}")) {
                Some(MetadataValue::Float32(v)) => *v,
                Some(MetadataValue::Float64(v)) => *v as f32,
                _ => default,
            }
        };

        // For nemochonk architecture, the top-level {arch}.* keys may not all be present.
        // Use lenient reads (unwrap_or defaults) and try nemochonk.* namespace for values.
        let is_nemo = arch == "nemochonk";
        let n_layers: usize = if is_nemo {
            gguf.metadata
                .get("nemochonk.block_count")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(0)
        } else {
            get_u64("block_count")?
        };
        let dim: usize = if is_nemo {
            gguf.metadata
                .get("nemochonk.embedding_length")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(0)
        } else {
            get_u64("embedding_length")?
        };
        let ffn_dim: usize = if is_nemo {
            // NemoChonk stores `feed_forward_length` as a per-layer array (dense layers only);
            // take the largest entry so the shared scratch sizing covers dense FFN layers.
            match gguf.metadata.get("nemochonk.feed_forward_length") {
                Some(MetadataValue::Array(items)) => items
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .max()
                    .unwrap_or(0) as usize,
                Some(v) => v.as_u64().unwrap_or(0) as usize,
                None => 0,
            }
        } else {
            get_u64("feed_forward_length")?
        };
        let n_heads: usize = if is_nemo {
            gguf.metadata
                .get("nemochonk.attention.head_count")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(0)
        } else {
            get_u64("attention.head_count")?
        };
        let n_kv_heads: u64 = if is_nemo {
            // Per-layer array with 0 for SSM layers and the MQA KV head count for attention
            // layers; use the largest nonzero entry.
            match gguf.metadata.get("nemochonk.attention.head_count_kv") {
                Some(MetadataValue::Array(items)) => items
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .max()
                    .unwrap_or(1),
                Some(v) => v.as_u64().unwrap_or(1),
                None => 1,
            }
        } else {
            gguf.metadata
                .get(&format!("{arch}.attention.head_count_kv"))
                .and_then(|v| v.as_u64())
                .unwrap_or(n_heads as u64)
        };
        let head_dim: u64 = if is_nemo {
            gguf.metadata
                .get("nemochonk.attention.key_length")
                .and_then(|v| v.as_u64())
                .unwrap_or(dim as u64 / n_heads.max(1) as u64)
        } else {
            gguf.metadata
                .get(&format!("{arch}.attention.key_length"))
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    // Derive head_dim from blk.0.attn_q.weight output dim when key_length is omitted
                    // (e.g. Muse-Glimmer: dim=6656, n_heads=32, q_dim=4096 -> head_dim=128).
                    gguf.tensors
                        .get("blk.0.attn_q.weight")
                        .and_then(|t| t.dims.get(1).copied())
                        .filter(|&q_dim| n_heads > 0 && q_dim % n_heads as u64 == 0)
                        .map(|q_dim| q_dim / n_heads as u64)
                })
                .unwrap_or(dim as u64 / n_heads.max(1) as u64)
        };
        let max_ctx: u64 = if is_nemo {
            gguf.metadata
                .get("nemochonk.context_length")
                .and_then(|v| v.as_u64())
                .unwrap_or(4096)
        } else {
            gguf.metadata
                .get(&format!("{arch}.context_length"))
                .and_then(|v| v.as_u64())
                .unwrap_or(4096)
        };

        let vocab_size = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                MetadataValue::Array(items) => Some(items.len()),
                _ => None,
            })
            .or_else(|| {
                gguf.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.last().copied())
                    .map(|d| d as usize)
            })
            .ok_or_else(|| EngineError::MissingMetadata("tokenizer.ggml.tokens".into()))?;

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as u32;
        let expert_count = gguf
            .metadata
            .get(&format!("{arch}.expert_count"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let expert_used_count = gguf
            .metadata
            .get(&format!("{arch}.expert_used_count"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let logit_scale = get_f32_or("logit_scale", 1.0);
        let final_logit_softcap = gguf
            .metadata
            .get(&format!("{arch}.final_logit_softcapping"))
            .or_else(|| gguf.metadata.get(&format!("{arch}.final_logit_softcap")))
            .and_then(|v| match v {
                MetadataValue::Float32(x) if *x > 0.0 => Some(*x),
                MetadataValue::Float64(x) if *x > 0.0 => Some(*x as f32),
                _ => None,
            });

        let use_neox_rope = matches!(
            arch.as_str(),
            "qwen2" | "qwen3" | "qwen35" | "qwen4exp" | "gemma" | "gemma2" | "gemma3" | "phi3"
        );
        let post_norm_eps = if arch == "muse-glimmer" {
            1e-8f32
        } else {
            get_f32_or("attention.layer_norm_rms_epsilon", 1e-5)
        };
        let sliding_window = gguf
            .metadata
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(|v| v.as_u64())
            .filter(|&w| w > 0)
            .map(|w| w as usize);
        let sliding_window_pattern = match gguf.metadata.get(&format!("{arch}.attention.sliding_window_pattern")) {
            Some(MetadataValue::Array(items)) => items
                .iter()
                .map(|v| matches!(v, MetadataValue::Bool(true)))
                .collect(),
            _ => Vec::new(),
        };

        let nemochonk = if arch == "nemochonk" {
            NemochonkConfig::from_gguf(gguf)
        } else {
            None
        };

        Ok(Self {
            architecture: arch.clone(),
            n_layers,
            dim,
            ffn_dim,
            n_heads,
            n_kv_heads: n_kv_heads as usize,
            head_dim: head_dim as usize,
            vocab_size,
            max_ctx: max_ctx as usize,
            rope_theta: get_f32_or("rope.freq_base", 10_000.0),
            rms_norm_eps: get_f32_or("attention.layer_norm_rms_epsilon", 1e-5),
            post_norm_eps,
            eos_token_id,
            bos_token_id,
            expert_count,
            expert_used_count,
            logit_scale,
            final_logit_softcap,
            use_neox_rope,
            sliding_window,
            sliding_window_pattern,
            nemochonk,
        })
    }
}

/// Per-layer norm weights cached at engine construction time.
#[derive(Debug, Clone)]
pub struct LayerCache {
    pub attn_norm: Vec<f32>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub post_attention_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub post_ffw_norm: Option<Vec<f32>>,
    pub has_attn_gate: bool,
    pub has_moe_router: bool,
}

/// O(1) recurrent state snapshot used for exact speculative-decoding rollback.
#[derive(Debug, Clone)]
pub struct EngineSnapshot {
    ssm_states: Vec<Vec<f32>>,
    conv_states: Vec<Vec<f32>>,
}

/// Trait implemented by both `TransformerEngine` and `NemochonkEngine` so the CLI
/// can drive generation generically regardless of architecture.
pub trait ForwardEngine {
    fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError>;
    fn config(&self) -> &ModelConfig;
    fn kv_allocated_blocks(&self) -> usize {
        0
    }
    /// Save recurrent SSM/conv state before speculative draft verification.
    fn snapshot_state(&mut self) -> Option<EngineSnapshot> {
        None
    }
    /// Restore recurrent SSM/conv state after speculative draft rejection.
    fn restore_state(&mut self, _snap: &EngineSnapshot) {}
    /// Optional hot-expert VRAM cache hit stats `(hits, total, cached_pairs)`.
    fn expert_vram_stats(&self) -> Option<(u64, u64, usize)> {
        None
    }
    /// Restore recurrent state to step `step_idx` captured during the most recent
    /// `forward_tokens_batch(..., save_states = true)` call (zero-alloc rollback!).
    fn restore_batch_snap(&mut self, _step_idx: usize) -> bool {
        false
    }
    /// True if a native MTP (NextN) draft layer is attached to this engine.
    fn has_mtp(&self) -> bool {
        false
    }
    /// Draft `k` tokens autoregressively using the attached MTP layer (strictly using RAM KV
    /// and CPU+GPU parallel MoE compute).
    fn draft_mtp(
        &mut self,
        _cur_tok: u32,
        _start_pos: usize,
        _k: usize,
    ) -> Result<Vec<u32>, EngineError> {
        Ok(Vec::new())
    }
    /// Sync MTP layer's RAM KV history after a speculative verify round (only updates accepted tokens).
    fn sync_mtp_kv_after_verify(&mut self, _accepted_tokens: &[u32], _start_pos: usize) {}
    /// Reset recurrent SSM/conv states and MTP KV history for a fresh conversation.
    fn reset_session(&mut self) {}
    /// Batched multi-token forward reading model weights ONCE per chunk (up to 8 tokens).
    /// When `save_states` is true, returns `(logits_per_token, snap_after_each_token)` so
    /// speculative verification can roll back on rejection with zero replay passes.
    fn forward_tokens_batch(
        &mut self,
        block_table: &mut Vec<usize>,
        token_ids: &[u32],
        start_pos: usize,
        save_states: bool,
        last_logits_only: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<EngineSnapshot>), EngineError> {
        let mut out_logits = Vec::with_capacity(token_ids.len());
        let mut snaps = if save_states { Vec::with_capacity(token_ids.len()) } else { Vec::new() };
        for (i, &tok) in token_ids.iter().enumerate() {
            let lg = self.forward_token(block_table, tok, start_pos + i)?;
            if !last_logits_only || i + 1 == token_ids.len() {
                out_logits.push(lg);
            }
            if save_states {
                if let Some(s) = self.snapshot_state() {
                    snaps.push(s);
                }
            }
        }
        Ok((out_logits, snaps))
    }
}

impl<'a, B: ComputeBackend> ForwardEngine for TransformerEngine<'a, B> {
    fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        TransformerEngine::forward_token(self, block_table, token_id, pos)
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn kv_allocated_blocks(&self) -> usize {
        self.kv_cache.allocated_blocks()
    }
}

impl<'a, B: ComputeBackend> ForwardEngine for NemochonkEngine<'a, B> {
    fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        NemochonkEngine::forward_token(self, block_table, token_id, pos)
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn kv_allocated_blocks(&self) -> usize {
        self.kv_cache.allocated_blocks()
    }
    fn snapshot_state(&mut self) -> Option<EngineSnapshot> {
        self.sync_gdp_to_host_all();
        Some(EngineSnapshot {
            ssm_states: self.ssm_states.clone(),
            conv_states: self.conv_states.clone(),
        })
    }
    fn restore_state(&mut self, snap: &EngineSnapshot) {
        for (dst, src) in self.ssm_states.iter_mut().zip(snap.ssm_states.iter()) {
            if dst.len() == src.len() {
                dst.copy_from_slice(src);
            }
        }
        for (dst, src) in self.conv_states.iter_mut().zip(snap.conv_states.iter()) {
            if dst.len() == src.len() {
                dst.copy_from_slice(src);
            }
        }
        self.sync_gdp_from_host_all();
    }
    fn expert_vram_stats(&self) -> Option<(u64, u64, usize)> {
        Some((self.exp_vram_hits, self.exp_vram_total, self.exp_vram_pinned))
    }
    fn restore_batch_snap(&mut self, step_idx: usize) -> bool {
        if let Some(snap) = self.batch_snaps.get(step_idx) {
            for (dst, src) in self.ssm_states.iter_mut().zip(snap.ssm_states.iter()) {
                if dst.len() == src.len() {
                    dst.copy_from_slice(src);
                }
            }
            for (dst, src) in self.conv_states.iter_mut().zip(snap.conv_states.iter()) {
                if dst.len() == src.len() {
                    dst.copy_from_slice(src);
                }
            }
            if let Some(h) = self.batch_hiddens.get(step_idx) {
                if h.len() == self.last_hidden.len() {
                    self.last_hidden.copy_from_slice(h);
                }
            }
            self.sync_gdp_from_host_all();
            return true;
        }
        false
    }
    fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }
    fn draft_mtp(
        &mut self,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>, EngineError> {
        NemochonkEngine::draft_mtp(self, cur_tok, start_pos, k)
    }
    fn sync_mtp_kv_after_verify(&mut self, accepted_tokens: &[u32], start_pos: usize) {
        NemochonkEngine::sync_mtp_kv_after_verify(self, accepted_tokens, start_pos);
    }
    fn reset_session(&mut self) {
        NemochonkEngine::reset_session(self);
    }
    fn forward_tokens_batch(
        &mut self,
        block_table: &mut Vec<usize>,
        token_ids: &[u32],
        start_pos: usize,
        save_states: bool,
        last_logits_only: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<EngineSnapshot>), EngineError> {
        NemochonkEngine::forward_tokens_batch(
            self,
            block_table,
            token_ids,
            start_pos,
            save_states,
            last_logits_only,
        )
    }
}

/// Sampling configuration.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            seed: 42,
        }
    }
}

/// Apply standard repetition penalty (`llama.cpp` convention) over recent history token IDs.
/// No-op when `penalty <= 1.0` or `history` is empty.
#[inline]
pub fn apply_repeat_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if penalty <= 1.0 || history.is_empty() {
        return;
    }
    let window_start = history.len().saturating_sub(256);
    let mut seen = std::collections::HashSet::with_capacity(history.len() - window_start);
    for &tok in &history[window_start..] {
        if seen.insert(tok) {
            if let Some(l) = logits.get_mut(tok as usize) {
                if *l > 0.0 {
                    *l /= penalty;
                } else {
                    *l *= penalty;
                }
            }
        }
    }
}

pub fn sample_token(logits: &[f32], params: SamplingParams, rng_state: &mut u64) -> u32 {
    if params.temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let inv_t = 1.0 / params.temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut cumulative = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cumulative += *p;
        if cumulative >= params.top_p {
            cutoff = idx + 1;
            break;
        }
    }
    let cutoff = cutoff.min(probs.len());

    let mut state = *rng_state;
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    *rng_state = state;
    let idx = (state as usize) % cutoff;
    probs[idx].0 as u32
}

/// Core transformer abstraction implemented by CPU (AVX2/rayon) and CUDA (sm_86+).
pub struct TransformerEngine<'a, B: ComputeBackend> {
    pub gguf: &'a GgufFile,
    pub config: ModelConfig,
    pub backend: B,
    pub kv_cache: PagedKvCache,
    pub expert_cache: SlruExpertCache,
    pub staging_ring: DoubleBufferRing,
    pub layer_cache: Vec<LayerCache>,
}

impl<'a, B: ComputeBackend> TransformerEngine<'a, B> {
    pub fn new(
        gguf: &'a GgufFile,
        backend: B,
        max_tokens: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, EngineError> {
        let config = ModelConfig::from_gguf(gguf)?;
        let kv_dim = config.n_kv_heads * config.head_dim;
        let kv_cache = PagedKvCache::new(
            config.n_layers,
            kv_dim,
            max_tokens.min(config.max_ctx),
            DEFAULT_BLOCK_SIZE,
            kv_precision,
        );
        let expert_cap = if config.expert_count > 0 {
            (config.expert_count * config.n_layers / 4).max(16)
        } else {
            0
        };
        let mut layer_cache = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let prefix = format!("blk.{layer}");
            let attn_norm = tensor_f32_from_gguf(gguf, &format!("{prefix}.attn_norm.weight"))?;
            let attn_q_norm = tensor_f32_from_gguf(gguf, &format!("{prefix}.attn_q_norm.weight")).ok();
            let attn_k_norm = tensor_f32_from_gguf(gguf, &format!("{prefix}.attn_k_norm.weight")).ok();
            let post_attention_norm =
                tensor_f32_from_gguf(gguf, &format!("{prefix}.post_attention_norm.weight"))
                    .unwrap_or_default();
            let ffn_norm = tensor_f32_from_gguf(gguf, &format!("{prefix}.ffn_norm.weight"))?;
            let post_ffw_norm =
                tensor_f32_from_gguf(gguf, &format!("{prefix}.post_ffw_norm.weight")).ok();
            layer_cache.push(LayerCache {
                attn_norm,
                attn_q_norm,
                attn_k_norm,
                post_attention_norm,
                ffn_norm,
                post_ffw_norm,
                has_attn_gate: gguf.tensors.contains_key(&format!("{prefix}.attn_gate.weight")),
                has_moe_router: config.expert_count > 0
                    && gguf.tensors.contains_key(&format!("{prefix}.ffn_gate_inp.weight")),
            });
            // Upload per-layer tensors to the backend (resident layer cache).
            let upload_names = [
                format!("{prefix}.attn_q.weight"),
                format!("{prefix}.attn_k.weight"),
                format!("{prefix}.attn_v.weight"),
                format!("{prefix}.attn_gate.weight"),
                format!("{prefix}.attn_output.weight"),
                format!("{prefix}.ffn_gate.weight"),
                format!("{prefix}.ffn_up.weight"),
                format!("{prefix}.ffn_down.weight"),
                format!("{prefix}.attn_norm.weight"),
                format!("{prefix}.ffn_norm.weight"),
                format!("{prefix}.attn_q_norm.weight"),
                format!("{prefix}.attn_k_norm.weight"),
                format!("{prefix}.post_attention_norm.weight"),
                format!("{prefix}.post_ffw_norm.weight"),
            ];
            let mut upload_list: Vec<(String, Vec<u8>, GgmlType)> = Vec::new();
            for tn in &upload_names {
                if let Some(info) = gguf.tensors.get(tn) {
                    if let Some(raw) = gguf.tensor_bytes(tn) {
                        upload_list.push((tn.clone(), raw.to_vec(), info.ggml_type));
                    }
                }
            }
            let refs: Vec<(String, &[u8], GgmlType)> = upload_list
                .iter()
                .map(|(n, b, t)| (n.clone(), b.as_slice(), *t))
                .collect();
            backend.upload_layer(&prefix, &refs);
        }
        Ok(Self {
            gguf,
            config,
            backend,
            kv_cache,
            expert_cache: SlruExpertCache::new(expert_cap),
            staging_ring: DoubleBufferRing::new(),
            layer_cache,
        })
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, EngineError> {
        tensor_f32_from_gguf(self.gguf, name)
    }

    fn load_embedding(&self, token_id: u32, dst: &mut [f32]) -> Result<(), EngineError> {
        let name = "token_embd.weight";
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let raw = self
            .gguf
            .tensor_bytes(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let row = token_id as usize;
        let (be, bb) = info.ggml_type.block_layout();
        let row_bytes = (self.config.dim as u64 / be as u64 * bb as u64) as usize;
        let slice = &raw[row * row_bytes..(row + 1) * row_bytes];
        airtier_backend::dequantize_row(info.ggml_type, slice, dst).map_err(map_dequant_err)?;
        Ok(())
    }

    /// Try resident (device-local) matvec first, fall back to regular host↔device matvec.
    fn matvec_resident_or_fallback(
        &self,
        layer: &str,
        name: &str,
        raw: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        if let Some(res) =
            self.backend
                .try_matvec_resident(layer, name, rows, cols, x, out)
        {
            res.map_err(|e| EngineError::Backend(e.to_string()))?;
        } else {
            self.backend
                .matvec(raw, weight_type, rows, cols, x, out)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let cfg = &self.config;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let ffn_dim = cfg.ffn_dim;
        let kv_group = cfg.n_heads / cfg.n_kv_heads;

        let mut x = vec![0.0f32; cfg.dim];
        let mut x_norm = vec![0.0f32; cfg.dim];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj_out = vec![0.0f32; cfg.dim];
        let mut gate = vec![0.0f32; ffn_dim];
        let mut up = vec![0.0f32; ffn_dim];
        let mut act = vec![0.0f32; ffn_dim];
        let mut k_tmp = vec![0.0f32; kv_dim];
        let mut v_tmp = vec![0.0f32; kv_dim];

        self.load_embedding(token_id, &mut x)?;
        if cfg.architecture == "muse-glimmer" {
            let ones = vec![1.0f32; cfg.dim];
            let mut normed = vec![0.0f32; cfg.dim];
            self.backend.rmsnorm(&x, &ones, cfg.rms_norm_eps, &mut normed)?;
            x.copy_from_slice(&normed);
        }

        for layer in 0..cfg.n_layers {
            let slot = self.staging_ring.start_prefetch(layer);
            self.staging_ring.mark_ready(slot, layer);
            let _ = self.staging_ring.advance();

            // Try fused device-resident layer forward first (CUDA path).
            // Falls back to regular host↔device matvec path if unavailable.
            let fused_result = self.backend.fused_layer_forward_dev(
                layer,
                pos,
                pos + 1,
                &mut x,
                &mut attn_out,
                cfg.dim,
                q_dim,
                kv_dim,
                ffn_dim,
                cfg.head_dim,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                cfg.post_norm_eps,
            );
            match fused_result {
                Some(Ok(())) => continue,
                Some(Err(e)) => return Err(EngineError::Backend(e.to_string())),
                None => {} // fall through to regular path
            }

            let norm_w = &self.layer_cache[layer].attn_norm;
            self.backend
                .rmsnorm(&x, norm_w, cfg.rms_norm_eps, &mut x_norm)?;

            let q_name = format!("blk.{layer}.attn_q.weight");
            let k_name = format!("blk.{layer}.attn_k.weight");
            let v_name = format!("blk.{layer}.attn_v.weight");
            let q_info = self
                .gguf
                .tensors
                .get(&q_name)
                .ok_or_else(|| EngineError::MissingTensor(q_name.clone()))?;
            let q_raw = self
                .gguf
                .tensor_bytes(&q_name)
                .ok_or_else(|| EngineError::MissingTensor(q_name.clone()))?;
            let k_info = self
                .gguf
                .tensors
                .get(&k_name)
                .ok_or_else(|| EngineError::MissingTensor(k_name.clone()))?;
            let k_raw = self
                .gguf
                .tensor_bytes(&k_name)
                .ok_or_else(|| EngineError::MissingTensor(k_name.clone()))?;
            let v_info = self
                .gguf
                .tensors
                .get(&v_name)
                .ok_or_else(|| EngineError::MissingTensor(v_name.clone()))?;
            let v_raw = self
                .gguf
                .tensor_bytes(&v_name)
                .ok_or_else(|| EngineError::MissingTensor(v_name.clone()))?;

            // Use resident-layer VRAM path first (avoids double-uploading weights into CudaCache).
            let mut attn_gate_buf = if self.layer_cache[layer].has_attn_gate {
                vec![0.0f32; q_dim]
            } else {
                Vec::new()
            };
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &q_name,
                q_raw,
                q_info.ggml_type,
                q_dim,
                cfg.dim,
                &x_norm,
                &mut q,
            )?;
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &k_name,
                k_raw,
                k_info.ggml_type,
                kv_dim,
                cfg.dim,
                &x_norm,
                &mut k,
            )?;
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &v_name,
                v_raw,
                v_info.ggml_type,
                kv_dim,
                cfg.dim,
                &x_norm,
                &mut v,
            )?;
            if !attn_gate_buf.is_empty() {
                let ag_name = format!("blk.{layer}.attn_gate.weight");
                if let (Some(ag_info), Some(ag_raw)) = (
                    self.gguf.tensors.get(&ag_name),
                    self.gguf.tensor_bytes(&ag_name),
                ) {
                    self.matvec_resident_or_fallback(
                        &format!("blk.{layer}"),
                        &ag_name,
                        ag_raw,
                        ag_info.ggml_type,
                        q_dim,
                        cfg.dim,
                        &x_norm,
                        &mut attn_gate_buf,
                    )?;
                } else {
                    attn_gate_buf.clear();
                }
            }

            // Apply optional per-head Q/K RMSNorm before RoPE (e.g. Qwen3 / Muse-Glimmer).
            if let Some(ref qn) = self.layer_cache[layer].attn_q_norm {
                if qn.len() == cfg.head_dim {
                    let mut tmp = vec![0.0f32; cfg.head_dim];
                    for h in 0..cfg.n_heads {
                        let hs = &mut q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        self.backend.rmsnorm(hs, qn, cfg.rms_norm_eps, &mut tmp)?;
                        hs.copy_from_slice(&tmp);
                    }
                }
            }
            if let Some(ref kn) = self.layer_cache[layer].attn_k_norm {
                if kn.len() == cfg.head_dim {
                    let mut tmp = vec![0.0f32; cfg.head_dim];
                    for h in 0..cfg.n_kv_heads {
                        let hs = &mut k[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        self.backend.rmsnorm(hs, kn, cfg.rms_norm_eps, &mut tmp)?;
                        hs.copy_from_slice(&tmp);
                    }
                }
            }

            let is_swa = cfg
                .sliding_window_pattern
                .get(layer)
                .copied()
                .unwrap_or(!cfg.sliding_window_pattern.is_empty());
            let apply_rope = if cfg.architecture == "muse-glimmer" {
                is_swa
            } else {
                true
            };
            if apply_rope {
                if cfg.use_neox_rope {
                    rope_neox_inplace(&mut q, cfg.head_dim, pos, cfg.rope_theta);
                    rope_neox_inplace(&mut k, cfg.head_dim, pos, cfg.rope_theta);
                } else {
                    self.backend.rope(&mut q, cfg.head_dim, pos, cfg.rope_theta);
                    self.backend.rope(&mut k, cfg.head_dim, pos, cfg.rope_theta);
                }
            }

            self.kv_cache.write_kv(block_table, layer, pos, &k, &v)?;

            // Single-decode GQA attention (with optional sliding window): decode each cached K/V
            // vector ONCE per position `t` instead of `n_heads` times (up to 32x less KV decode!).
            let scale = 1.0 / (cfg.head_dim as f32).sqrt();
            attn_out.fill(0.0);
            let start_t = if is_swa {
                cfg.sliding_window
                    .map(|w| (pos + 1).saturating_sub(w))
                    .unwrap_or(0)
            } else {
                0
            };
            let att_len = (pos + 1) - start_t;
            let mut all_scores = vec![0.0f32; cfg.n_heads * att_len];
            for (idx, t) in (start_t..=pos).enumerate() {
                self.kv_cache.read_k(block_table, layer, t, &mut k_tmp)?;
                for h in 0..cfg.n_heads {
                    let kv_h = h / kv_group;
                    let q_head = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    let k_head = &k_tmp[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                    let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(a, b)| a * b).sum();
                    all_scores[h * att_len + idx] = dot * scale;
                }
            }
            for h in 0..cfg.n_heads {
                self.backend.softmax(&mut all_scores[h * att_len..(h + 1) * att_len]);
            }
            for (idx, t) in (start_t..=pos).enumerate() {
                self.kv_cache.read_v(block_table, layer, t, &mut v_tmp)?;
                for h in 0..cfg.n_heads {
                    let w = all_scores[h * att_len + idx];
                    if w > 0.0 {
                        let kv_h = h / kv_group;
                        let v_head = &v_tmp[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                        let out_head = &mut attn_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        for d in 0..cfg.head_dim {
                            out_head[d] += w * v_head[d];
                        }
                    }
                }
            }

            // Optional gated attention (`attn_out *= sigmoid(attn_gate)`).
            if !attn_gate_buf.is_empty() {
                for i in 0..q_dim {
                    attn_out[i] *= 1.0 / (1.0 + (-attn_gate_buf[i]).exp());
                }
            }

            let out_name = format!("blk.{layer}.attn_output.weight");
            let out_info = self
                .gguf
                .tensors
                .get(&out_name)
                .ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
            let out_raw = self
                .gguf
                .tensor_bytes(&out_name)
                .ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &out_name,
                out_raw,
                out_info.ggml_type,
                cfg.dim,
                q_dim,
                &attn_out,
                &mut proj_out,
            )?;
            if !self.layer_cache[layer].post_attention_norm.is_empty() {
                self.backend.rmsnorm(
                    &proj_out,
                    &self.layer_cache[layer].post_attention_norm,
                    cfg.post_norm_eps,
                    &mut x_norm,
                )?;
                for i in 0..cfg.dim {
                    x[i] += x_norm[i];
                }
            } else {
                for i in 0..cfg.dim {
                    x[i] += proj_out[i];
                }
            }

            // SwiGLU FFN (batch gate + up sharing `x_norm` into ONE sync!)
            self.backend.rmsnorm(&x, &self.layer_cache[layer].ffn_norm, cfg.rms_norm_eps, &mut x_norm)?;

            let gate_name = format!("blk.{layer}.ffn_gate.weight");
            let up_name = format!("blk.{layer}.ffn_up.weight");
            let gate_info = self
                .gguf
                .tensors
                .get(&gate_name)
                .ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let gate_raw = self
                .gguf
                .tensor_bytes(&gate_name)
                .ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let up_info = self
                .gguf
                .tensors
                .get(&up_name)
                .ok_or_else(|| EngineError::MissingTensor(up_name.clone()))?;
            let up_raw = self
                .gguf
                .tensor_bytes(&up_name)
                .ok_or_else(|| EngineError::MissingTensor(up_name.clone()))?;
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &gate_name,
                gate_raw,
                gate_info.ggml_type,
                ffn_dim,
                cfg.dim,
                &x_norm,
                &mut gate,
            )?;
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &up_name,
                up_raw,
                up_info.ggml_type,
                ffn_dim,
                cfg.dim,
                &x_norm,
                &mut up,
            )?;

            self.backend.swiglu(&gate, &up, &mut act)?;

            let down_name = format!("blk.{layer}.ffn_down.weight");
            let down_info = self
                .gguf
                .tensors
                .get(&down_name)
                .ok_or_else(|| EngineError::MissingTensor(down_name.clone()))?;
            let down_raw = self
                .gguf
                .tensor_bytes(&down_name)
                .ok_or_else(|| EngineError::MissingTensor(down_name.clone()))?;
            self.matvec_resident_or_fallback(
                &format!("blk.{layer}"),
                &down_name,
                down_raw,
                down_info.ggml_type,
                cfg.dim,
                ffn_dim,
                &act,
                &mut proj_out,
            )?;
            if let Some(ref pfn) = self.layer_cache[layer].post_ffw_norm {
                self.backend.rmsnorm(&proj_out, pfn, cfg.post_norm_eps, &mut x_norm)?;
                for i in 0..cfg.dim {
                    x[i] += x_norm[i];
                }
            } else {
                for i in 0..cfg.dim {
                    x[i] += proj_out[i];
                }
            }
        }

        let output_norm = self.tensor_f32("output_norm.weight")?;
        self.backend
            .rmsnorm(&x, &output_norm, cfg.rms_norm_eps, &mut x_norm)?;

        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_info = self
            .gguf
            .tensors
            .get(lm_head_name)
            .ok_or_else(|| EngineError::MissingTensor(lm_head_name.to_string()))?;
        let lm_raw = self
            .gguf
            .tensor_bytes(lm_head_name)
            .ok_or_else(|| EngineError::MissingTensor(lm_head_name.to_string()))?;
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.matvec_resident_or_fallback(
            "",
            lm_head_name,
            lm_raw,
            lm_info.ggml_type,
            cfg.vocab_size,
            cfg.dim,
            &x_norm,
            &mut logits,
        )?;
        if cfg.logit_scale != 1.0 {
            let s = cfg.logit_scale;
            for v in &mut logits {
                *v *= s;
            }
        }
        if let Some(cap) = cfg.final_logit_softcap {
            let inv_cap = 1.0 / cap;
            for v in &mut logits {
                *v = cap * (*v * inv_cap).tanh();
            }
        }
        Ok(logits)
    }
}

/// Split-half GPT-NeoX RoPE (`LLAMA_ROPE_TYPE_NEOX`: pairs `(i, i + head_dim/2)`),
/// required by `muse-glimmer`, `qwen2`/`qwen3`/`qwen35`/`qwen4exp`, `gemma*`, and `phi3`.
#[inline]
fn rope_neox_inplace(qk: &mut [f32], head_dim: usize, pos: usize, theta_base: f32) {
    let half = head_dim / 2;
    for head in qk.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = theta_base.powf(-((2 * i) as f32) / (head_dim as f32));
            let (sin, cos) = ((pos as f32) * freq).sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
}

/// Pre-parsed F32 control tensors for one NemoChonk layer (avoids re-parsing ~10 MiB/token).
struct NemoLayerF32 {
    hc_attn_read: Vec<f32>,
    hc_attn_mix: Vec<f32>,
    hc_attn_write: Vec<f32>,
    hc_ffn_read: Vec<f32>,
    hc_ffn_mix: Vec<f32>,
    hc_ffn_write: Vec<f32>,
    hc_moe_read: Option<Vec<f32>>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    pre_exp_norm: Vec<f32>,
    routed_norm: Vec<f32>,
    exp_probs_b: Vec<f32>,
    ssm_conv_w: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_norm: Vec<f32>,
}

/// Nemochonk engine: real hybrid Gated DeltaProduct (GDP) + Sparse MLA/MQA + Latent MoE +
/// Hyper-Connections (`n_hc = 3`) architecture matching `NemoChonk-Nano-95B-A7B-Preview`.
pub struct NemochonkEngine<'a, B: ComputeBackend> {
    gguf: &'a GgufFile,
    config: ModelConfig,
    nemo_cfg: NemochonkConfig,
    backend: B,
    kv_cache: PagedKvCache,
    /// Per-layer Gated DeltaProduct recurrent matrix state `[n_heads][k_dim * v_dim]`.
    ssm_states: Vec<Vec<f32>>,
    /// Per-layer depthwise causal conv1d ring buffer `[(conv_kernel - 1) * conv_ch]`.
    conv_states: Vec<Vec<f32>>,
    /// Per-layer KV cache index mapping (only attention layers consume KV pages).
    attn_layer_map: Vec<Option<usize>>,
    /// Pre-parsed F32 norms, hyper-connection matrices, and SSM weights per layer.
    layer_f32: Vec<NemoLayerF32>,
    hc_head_read: Vec<f32>,
    output_norm_f32: Vec<f32>,
    gdp_norm_eps: f32,
    /// Per-layer routed-expert hit counts for pinning hottest experts into spare VRAM.
    expert_hits: Vec<Vec<u32>>,
    /// Per-layer bitmap of routed experts currently pinned in VRAM (both up & down slices).
    expert_pinned: Vec<Vec<bool>>,
    /// Per-layer list of currently pinned expert ids (fast victim search for replacement).
    expert_pinned_list: Vec<Vec<usize>>,
    exp_vram_hits: u64,
    exp_vram_total: u64,
    exp_vram_pinned: usize,
    exp_vram_swaps: u64,
    /// Enable pinning once the trunk & `output.weight` have finished uploading at pos == 0.
    trunk_warmed: bool,
    /// Set when a persistent expert-heat cache was loaded and awaits post-trunk pre-pinning.
    warm_pending: bool,
    /// Reusable pre-allocated per-token snapshot buffers for zero-alloc speculative rollback.
    batch_snaps: Vec<EngineSnapshot>,
    /// Pre-`output_norm` collapsed hyper-connection hidden state for MTP drafting.
    last_hidden: Vec<f32>,
    /// Hidden state saved immediately prior to the latest `forward_tokens_batch` call.
    mtp_pre_batch_hidden: Vec<f32>,
    /// Per-token hidden states saved during `forward_tokens_batch`.
    batch_hiddens: Vec<Vec<f32>>,
    /// Optional attached NemoChonk NextN MTP drafter (`blk.40`, `MXFP4` experts + RAM KV).
    mtp: Option<NemochonkMtpState<'a>>,
    /// Pre-allocated reusable scratch buffers for zero-alloc `cpu_exp` / `gpu_exp` MoE dispatch.
    moe_h_all: Vec<f32>,
    moe_cpu_eo: Vec<f32>,
    moe_gpu_eo: Vec<f32>,
    moe_latent_q8k: airtier_backend::iq_quants::Q8KRow,
    moe_h_q8k: Vec<airtier_backend::iq_quants::Q8KRow>,
    moe_router_raw: Vec<f32>,
    moe_latent_in: Vec<f32>,
    moe_probs: Vec<f32>,
    moe_scored: Vec<(usize, f32)>,
    moe_expert_buf: Vec<f32>,
    moe_routed_lat: Vec<f32>,
    moe_routed_normed: Vec<f32>,
    moe_routed_out: Vec<f32>,
    /// Pre-formatted MoE tensor names per layer (`[gate_inp, lat_dn, lat_up, up_exps, dn_exps, sh_up, sh_dn]`).
    moe_names: Vec<[String; 7]>,
    /// Three-tier expert store (VRAM engine-managed / RAM pool / SSD prefetch ring), per MoE layer.
    expert_store: Vec<Option<ExpertStore>>,
}

/// NemoChonk NextN MTP draft layer (`blk.40`): keeps its tiny MQA KV cache in System RAM,
/// caches its ~85 MiB `Q8_0`/`F32` trunk in VRAM, and overlaps CPU parallel `MXFP4` routed
/// experts with the GPU `Q8_0` shared expert while reusing the target's VRAM-resident LM head.
struct NemochonkMtpState<'a> {
    gguf: &'a GgufFile,
    layer_idx: usize,
    /// MTP's own compact K/V history kept strictly in Tier 2 System RAM (`NoPE` MQA, 1 KV head x 256).
    k_hist: Vec<[f32; 256]>,
    v_hist: Vec<[f32; 256]>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    attn_norm: Vec<f32>,
    pre_exp_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    routed_norm: Vec<f32>,
    exp_probs_b: Vec<f32>,
    shared_head_norm: Vec<f32>,
    n_exp: usize,
    top_k: usize,
    latent_dim: usize,
    w_scale: f32,
}

impl<'a> NemochonkMtpState<'a> {
    fn new(
        mtp_gguf: &'a GgufFile,
        dim: usize,
        w_scale: f32,
        max_seq_len: usize,
        _kv_precision: KvPrecision,
    ) -> Result<Self, EngineError> {
        let block_count = mtp_gguf
            .metadata
            .get("nemochonk.block_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(41) as usize;
        let layer_idx = block_count.saturating_sub(1);
        let n_exp = mtp_gguf
            .metadata
            .get("nemochonk.expert_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(512) as usize;
        let top_k = mtp_gguf
            .metadata
            .get("nemochonk.expert_used_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(10) as usize;
        let latent_dim = mtp_gguf
            .metadata
            .get("nemochonk.moe_latent_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(768) as usize;
        let f32_or_ones = |name: &str, len: usize| -> Vec<f32> {
            tensor_f32_from_gguf(mtp_gguf, name)
                .ok()
                .filter(|v| v.len() == len)
                .unwrap_or_else(|| vec![1.0f32; len])
        };
        let f32_or_zeros = |name: &str, len: usize| -> Vec<f32> {
            tensor_f32_from_gguf(mtp_gguf, name)
                .ok()
                .filter(|v| v.len() == len)
                .unwrap_or_else(|| vec![0.0f32; len])
        };
        Ok(Self {
            gguf: mtp_gguf,
            layer_idx,
            k_hist: Vec::with_capacity(max_seq_len.min(4096)),
            v_hist: Vec::with_capacity(max_seq_len.min(4096)),
            enorm: f32_or_ones(&format!("blk.{layer_idx}.nextn.enorm.weight"), dim),
            hnorm: f32_or_ones(&format!("blk.{layer_idx}.nextn.hnorm.weight"), dim),
            attn_norm: f32_or_ones(&format!("blk.{layer_idx}.attn_norm.weight"), dim),
            pre_exp_norm: f32_or_ones(&format!("blk.{layer_idx}.ffn_pre_exp_norm.weight"), dim),
            ffn_norm: f32_or_ones(&format!("blk.{layer_idx}.ffn_norm.weight"), dim),
            routed_norm: f32_or_ones(&format!("blk.{layer_idx}.ffn_routed_norm.weight"), latent_dim),
            exp_probs_b: f32_or_zeros(&format!("blk.{layer_idx}.exp_probs_b.bias"), n_exp),
            shared_head_norm: f32_or_ones(&format!("blk.{layer_idx}.nextn.shared_head_norm.weight"), dim),
            n_exp,
            top_k: top_k.min(n_exp).max(1),
            latent_dim,
            w_scale,
        })
    }

    fn warmup_vram<B: ComputeBackend>(&self, backend: &B) {
        let l = self.layer_idx;
        let names = [
            format!("blk.{l}.nextn.eh_proj.weight"),
            format!("blk.{l}.attn_q.weight"),
            format!("blk.{l}.attn_k.weight"),
            format!("blk.{l}.attn_v.weight"),
            format!("blk.{l}.attn_output.weight"),
            format!("blk.{l}.ffn_gate_inp.weight"),
            format!("blk.{l}.ffn_latent_down.weight"),
            format!("blk.{l}.ffn_latent_up.weight"),
            format!("blk.{l}.ffn_up_shexp.weight"),
            format!("blk.{l}.ffn_down_shexp.weight"),
        ];
        for n in &names {
            if let Some(bytes) = self.gguf.tensor_bytes(n) {
                let _ = backend.cache_weight_if_fits(bytes);
            }
        }
    }
}

impl<'a, B: ComputeBackend> NemochonkEngine<'a, B> {
    pub fn new(
        gguf: &'a GgufFile,
        backend: B,
        max_tokens: usize,
        kv_precision: KvPrecision,
        model_path: Option<std::path::PathBuf>,
        ram_budget_bytes: usize,
    ) -> Result<Self, EngineError> {
        crate::telemetry::init_from_env();
        let config = ModelConfig::from_gguf(gguf)?;
        let nemo_cfg = config
            .nemochonk
            .clone()
            .ok_or_else(|| EngineError::InvalidConfig("Nemochonk config missing".into()))?;

        // Map only Sparse MLA/MQA attention layers into compact RAM KV cache pages.
        let mut attn_layer_map = vec![None; nemo_cfg.n_layers];
        let mut n_attn_layers = 0usize;
        for (i, &k) in nemo_cfg.layer_kinds.iter().enumerate() {
            if matches!(
                k,
                NemochonkLayerKind::SparseMlaDense | NemochonkLayerKind::SparseMlaMoe
            ) {
                attn_layer_map[i] = Some(n_attn_layers);
                n_attn_layers += 1;
            }
        }
        let kv_dim = 256usize; // 1 KV head * 256 head_dim for MQA attention layers
        let kv_cache = PagedKvCache::new(
            n_attn_layers.max(1),
            kv_dim,
            max_tokens.min(config.max_ctx),
            DEFAULT_BLOCK_SIZE,
            kv_precision,
        );

        let n_ssm_heads = nemo_cfg.ssm_time_step_rank.max(1);
        let ssm_k_dim = nemo_cfg.ssm_state_size.max(128);
        let ssm_v_dim = (nemo_cfg.ssm_inner_size / n_ssm_heads).max(1);
        let conv_kernel = nemo_cfg.ssm_conv_kernel.max(1);

        let dim = config.dim;
        let n_hc = nemo_cfg.hyper_connection_count.max(1);
        let n_exp = nemo_cfg.expert_count.max(1);
        let latent_dim = nemo_cfg.moe_latent_size.max(1);
        let inner_dim = nemo_cfg.ssm_inner_size;
        let gdp_norm_eps = match gguf.metadata.get("nemochonk.attention.layer_norm_epsilon") {
            Some(MetadataValue::Float32(v)) => *v,
            Some(MetadataValue::Float64(v)) => *v as f32,
            _ => 1e-6,
        };
        let norm_or_ones = |name: &str, len: usize| -> Vec<f32> {
            tensor_f32_from_gguf(gguf, name).unwrap_or_else(|_| vec![1.0f32; len])
        };

        let mut ssm_states = Vec::with_capacity(nemo_cfg.n_layers);
        let mut conv_states = Vec::with_capacity(nemo_cfg.n_layers);
        let mut layer_f32 = Vec::with_capacity(nemo_cfg.n_layers);
        for (layer, &kind) in nemo_cfg.layer_kinds.iter().enumerate() {
            let is_ssm = matches!(
                kind,
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::Mamba2Moe
            );
            let conv_ch = gguf
                .tensors
                .get(&format!("blk.{layer}.ssm_conv1d.weight"))
                .map(|t| t.dims[1] as usize)
                .unwrap_or(inner_dim);
            if is_ssm {
                ssm_states.push(vec![0.0f32; n_ssm_heads * ssm_k_dim * ssm_v_dim]);
                conv_states.push(vec![0.0f32; conv_kernel.saturating_sub(1) * conv_ch]);
            } else {
                ssm_states.push(Vec::new());
                conv_states.push(Vec::new());
            }
            let hc_moe_name = format!("blk.{layer}.hc_moe_read.weight");
            let hc_moe_read = if gguf.tensors.contains_key(&hc_moe_name) {
                Some(tensor_f32_or_uniform(gguf, &hc_moe_name, n_hc))
            } else {
                None
            };
            layer_f32.push(NemoLayerF32 {
                hc_attn_read: tensor_f32_or_uniform(gguf, &format!("blk.{layer}.hc_attn_read.weight"), n_hc),
                hc_attn_mix: tensor_f32_or_eye(gguf, &format!("blk.{layer}.hc_attn_mix.weight"), n_hc),
                hc_attn_write: tensor_f32_or_uniform(gguf, &format!("blk.{layer}.hc_attn_write.weight"), n_hc),
                hc_ffn_read: tensor_f32_or_uniform(gguf, &format!("blk.{layer}.hc_ffn_read.weight"), n_hc),
                hc_ffn_mix: tensor_f32_or_eye(gguf, &format!("blk.{layer}.hc_ffn_mix.weight"), n_hc),
                hc_ffn_write: tensor_f32_or_uniform(gguf, &format!("blk.{layer}.hc_ffn_write.weight"), n_hc),
                hc_moe_read,
                attn_norm: norm_or_ones(&format!("blk.{layer}.attn_norm.weight"), dim),
                ffn_norm: norm_or_ones(&format!("blk.{layer}.ffn_norm.weight"), dim),
                pre_exp_norm: norm_or_ones(&format!("blk.{layer}.ffn_pre_exp_norm.weight"), dim),
                routed_norm: norm_or_ones(&format!("blk.{layer}.ffn_routed_norm.weight"), latent_dim),
                exp_probs_b: tensor_f32_from_gguf(gguf, &format!("blk.{layer}.exp_probs_b.bias"))
                    .unwrap_or_else(|_| vec![0.0f32; n_exp]),
                ssm_conv_w: if is_ssm {
                    tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_conv1d.weight"))
                        .unwrap_or_else(|_| vec![0.0f32; conv_kernel * conv_ch])
                } else {
                    Vec::new()
                },
                ssm_a: if is_ssm {
                    tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_a.weight"))
                        .unwrap_or_else(|_| vec![-1.0f32; n_ssm_heads])
                } else {
                    Vec::new()
                },
                ssm_dt: if is_ssm {
                    tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_dt.bias"))
                        .unwrap_or_else(|_| vec![0.0f32; n_ssm_heads])
                } else {
                    Vec::new()
                },
                ssm_norm: if is_ssm {
                    norm_or_ones(&format!("blk.{layer}.ssm_norm.weight"), inner_dim)
                } else {
                    Vec::new()
                },
            });
        }
        let hc_head_read = tensor_f32_or_uniform(gguf, "hc_head_read.weight", n_hc);
        let output_norm_f32 = norm_or_ones("output_norm.weight", dim);
        let expert_hits = vec![vec![0u32; n_exp]; nemo_cfg.n_layers];
        let expert_pinned = vec![vec![false; n_exp]; nemo_cfg.n_layers];
        let n_layers_cfg = nemo_cfg.n_layers;
        let expert_pinned_list = vec![Vec::new(); n_layers_cfg];

        // Build the three-tier expert store for every MoE layer (RAM pool shares the total budget).
        let mut expert_store: Vec<Option<ExpertStore>> = (0..n_layers_cfg).map(|_| None).collect();
        let ram_budget_bytes = if ram_budget_bytes > 0
            && model_path.as_ref().map(|p| model_fits_in_ram(p)).unwrap_or(false)
        {
            eprintln!("[airtier] model fits in system RAM: mmap is the RAM tier (duplicate RAM pool disabled)");
            0
        } else {
            ram_budget_bytes
        };
        if ram_budget_bytes > 0 {
            if let Some(ref path) = model_path {
                let moe_layers: Vec<usize> = nemo_cfg
                    .layer_kinds
                    .iter()
                    .enumerate()
                    .filter_map(|(l, &k)| match k {
                        NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe => Some(l),
                        _ => None,
                    })
                    .collect();
                if !moe_layers.is_empty() {
                    let per_layer_budget = (ram_budget_bytes / moe_layers.len()).max(1);
                    let unbuffered = std::env::var("AIRTIER_SSD_UNBUFFERED")
                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false);
                    let ssd_slots = std::env::var("AIRTIER_SSD_SLOTS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(8)
                        .max(2);
                    for &l in &moe_layers {
                        let up_name = format!("blk.{l}.ffn_up_exps.weight");
                        let dn_name = format!("blk.{l}.ffn_down_exps.weight");
                        let Ok(file) = std::fs::File::open(path) else {
                            break;
                        };
                        match ExpertStore::new(
                            per_layer_budget,
                            ssd_slots,
                            file,
                            gguf,
                            l,
                            n_exp,
                            &up_name,
                            &dn_name,
                            unbuffered,
                        ) {
                            Ok(store) => expert_store[l] = Some(store),
                            Err(e) => {
                                eprintln!("[airtier] expert store layer {l} disabled: {e}");
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            gguf,
            config,
            nemo_cfg,
            backend,
            kv_cache,
            ssm_states,
            conv_states,
            attn_layer_map,
            layer_f32,
            hc_head_read,
            output_norm_f32,
            gdp_norm_eps,
            expert_hits,
            expert_pinned,
            expert_pinned_list,
            exp_vram_hits: 0,
            exp_vram_total: 0,
            exp_vram_pinned: 0,
            exp_vram_swaps: 0,
            trunk_warmed: false,
            warm_pending: false,
            batch_snaps: Vec::new(),
            last_hidden: vec![0.0f32; dim],
            mtp_pre_batch_hidden: vec![0.0f32; dim],
            batch_hiddens: Vec::new(),
            mtp: None,
            moe_h_all: Vec::new(),
            moe_cpu_eo: Vec::new(),
            moe_gpu_eo: Vec::new(),
            moe_latent_q8k: airtier_backend::iq_quants::Q8KRow::empty(),
            moe_h_q8k: Vec::new(),
            moe_router_raw: Vec::new(),
            moe_latent_in: Vec::new(),
            moe_probs: Vec::new(),
            moe_scored: Vec::new(),
            moe_expert_buf: Vec::new(),
            moe_routed_lat: Vec::new(),
            moe_routed_normed: Vec::new(),
            moe_routed_out: Vec::new(),
            moe_names: (0..n_layers_cfg)
                .map(|l| {
                    [
                        format!("blk.{l}.ffn_gate_inp.weight"),
                        format!("blk.{l}.ffn_latent_down.weight"),
                        format!("blk.{l}.ffn_latent_up.weight"),
                        format!("blk.{l}.ffn_up_exps.weight"),
                        format!("blk.{l}.ffn_down_exps.weight"),
                        format!("blk.{l}.ffn_up_shexp.weight"),
                        format!("blk.{l}.ffn_down_shexp.weight"),
                    ]
                })
                .collect(),
            expert_store,
        })
    }

    /// Attach a NemoChonk NextN MTP drafter (`blk.40`, `MXFP4` experts + System RAM KV cache)
    /// and pre-warm its ~85 MiB trunk in VRAM before the target fills spare VRAM with hot experts.
    /// When `AIRTIER_MTP_CPU=1`, skips VRAM warmup so all spare VRAM stays available for target experts.
    pub fn attach_mtp(
        &mut self,
        mtp_gguf: &'a GgufFile,
        max_seq_len: usize,
        kv_precision: KvPrecision,
    ) -> Result<(), EngineError> {
        let mtp = NemochonkMtpState::new(mtp_gguf, self.config.dim, self.nemo_cfg.expert_weights_scale, max_seq_len, kv_precision)?;
        if !mtp_cpu_enabled() {
            mtp.warmup_vram(&self.backend);
        }
        self.mtp = Some(mtp);
        Ok(())
    }

    /// Download any device-resident GDP state back to host slices (snapshot/export paths).
    fn sync_gdp_to_host_all(&mut self) {
        let backend = &self.backend;
        let ssm = &mut self.ssm_states;
        let conv = &mut self.conv_states;
        for i in 0..ssm.len() {
            if !ssm[i].is_empty() && !conv[i].is_empty() {
                let _ = backend.sync_gdp_state_to_host(&mut ssm[i], &mut conv[i]);
            }
        }
    }

    /// Push host GDP state to any device-resident copy (after restore/import/reset/CPU batch).
    fn sync_gdp_from_host_all(&self) {
        let backend = &self.backend;
        for i in 0..self.ssm_states.len() {
            if !self.ssm_states[i].is_empty() && !self.conv_states[i].is_empty() {
                let _ = backend
                    .sync_gdp_state_from_host(&self.ssm_states[i], &self.conv_states[i]);
            }
        }
    }

    /// Reset recurrent GDP/conv states and MTP KV history for a fresh conversation.
    pub fn reset_session(&mut self) {
        for s in &mut self.ssm_states {
            s.fill(0.0);
        }
        for c in &mut self.conv_states {
            c.fill(0.0);
        }
        self.sync_gdp_from_host_all();
        self.last_hidden.fill(0.0);
        self.mtp_pre_batch_hidden.fill(0.0);
        self.batch_hiddens.clear();
        if let Some(ref mut mtp) = self.mtp {
            mtp.k_hist.clear();
            mtp.v_hist.clear();
        }
    }

    /// Release all paged KV blocks leased by `block_table` and clear the table.
    pub fn release_kv_blocks(&mut self, block_table: &mut Vec<usize>) {
        for b in block_table.drain(..) {
            self.kv_cache.release_block(b);
        }
    }

    /// Return `(prefix_hits, prefix_misses, allocated_blocks, active_leases)` for `/health`.
    pub fn kv_stats(&self) -> (usize, usize, usize, usize) {
        (
            self.kv_cache.prefix_hits,
            self.kv_cache.prefix_misses,
            self.kv_cache.allocated_blocks(),
            self.kv_cache.active_leases(),
        )
    }

    /// Serialize `(tokens, ssm_states, conv_states)` into an `ATSN` v1 byte blob for SSD parking.
    pub fn export_session_state(&mut self, tokens: &[u32]) -> Vec<u8> {
        self.sync_gdp_to_host_all();
        let mut out = Vec::with_capacity(20 + tokens.len() * 4);
        out.extend_from_slice(b"ATSN");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.ssm_states.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.conv_states.len() as u32).to_le_bytes());
        for &t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        for s in &self.ssm_states {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            for &v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for c in &self.conv_states {
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            for &v in c {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Deserialize an `ATSN` v1 byte blob into `(tokens, ssm_states, conv_states)`.
    pub fn import_session_state(&mut self, data: &[u8]) -> Option<Vec<u32>> {
        if data.len() < 20 || &data[0..4] != b"ATSN" {
            return None;
        }
        let ver = u32::from_le_bytes(data[4..8].try_into().ok()?);
        let n_tok = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
        let n_ssm = u32::from_le_bytes(data[12..16].try_into().ok()?) as usize;
        let n_conv = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
        if ver != 1 || n_ssm != self.ssm_states.len() || n_conv != self.conv_states.len() {
            return None;
        }
        let mut off = 20usize;
        let tok_bytes = n_tok.checked_mul(4)?;
        if off.checked_add(tok_bytes)? > data.len() {
            return None;
        }
        let mut tokens = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            tokens.push(u32::from_le_bytes(data[off..off + 4].try_into().ok()?));
            off += 4;
        }
        let mut new_ssm = Vec::with_capacity(n_ssm);
        for i in 0..n_ssm {
            if off + 4 > data.len() {
                return None;
            }
            let len = u32::from_le_bytes(data[off..off + 4].try_into().ok()?) as usize;
            off += 4;
            if len != self.ssm_states[i].len() || off.checked_add(len.checked_mul(4)?)? > data.len() {
                return None;
            }
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(f32::from_le_bytes(data[off..off + 4].try_into().ok()?));
                off += 4;
            }
            new_ssm.push(v);
        }
        let mut new_conv = Vec::with_capacity(n_conv);
        for i in 0..n_conv {
            if off + 4 > data.len() {
                return None;
            }
            let len = u32::from_le_bytes(data[off..off + 4].try_into().ok()?) as usize;
            off += 4;
            if len != self.conv_states[i].len() || off.checked_add(len.checked_mul(4)?)? > data.len() {
                return None;
            }
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(f32::from_le_bytes(data[off..off + 4].try_into().ok()?));
                off += 4;
            }
            new_conv.push(v);
        }
        // Copy in place to preserve stable host-slice pointers used as device-state keys.
        for (dst, src) in self.ssm_states.iter_mut().zip(new_ssm.iter()) {
            dst.copy_from_slice(src);
        }
        for (dst, src) in self.conv_states.iter_mut().zip(new_conv.iter()) {
            dst.copy_from_slice(src);
        }
        self.sync_gdp_from_host_all();
        Some(tokens)
    }

    /// Cheaply populate MTP's RAM KV entry at `pos` (only `eh_proj` + `attn_k` + `attn_v`, no MoE).
    fn mtp_fill_kv(&mut self, token_id: u32, prev_h: Option<&[f32]>, pos: usize) {
        let Some(mut mtp) = self.mtp.take() else {
            return;
        };
        let dim = self.config.dim;
        let rms_eps = self.config.rms_norm_eps;
        let l = mtp.layer_idx;
        let mut k = [0.0f32; 256];
        let mut v = [0.0f32; 256];
        if let Some(ph) = prev_h {
            let mut emb = vec![0.0f32; dim];
            if self.load_embedding(token_id, &mut emb).is_ok() {
                let mut e_n = vec![0.0f32; dim];
                let mut h_n = vec![0.0f32; dim];
                if self.backend.rmsnorm(&emb, &mtp.enorm, rms_eps, &mut e_n).is_ok()
                    && self.backend.rmsnorm(ph, &mtp.hnorm, rms_eps, &mut h_n).is_ok()
                {
                    let mut eh = Vec::with_capacity(dim * 2);
                    eh.extend_from_slice(&e_n);
                    eh.extend_from_slice(&h_n);
                    let eh_name = format!("blk.{l}.nextn.eh_proj.weight");
                    let kn = format!("blk.{l}.attn_k.weight");
                    let vn = format!("blk.{l}.attn_v.weight");
                    if let (Some(eh_i), Some(eh_b), Some(ki), Some(kb), Some(vi), Some(vb)) = (
                        mtp.gguf.tensors.get(&eh_name),
                        mtp.gguf.tensor_bytes(&eh_name),
                        mtp.gguf.tensors.get(&kn),
                        mtp.gguf.tensor_bytes(&kn),
                        mtp.gguf.tensors.get(&vn),
                        mtp.gguf.tensor_bytes(&vn),
                    ) {
                        let mut x = vec![0.0f32; dim];
                        let mut x_norm = vec![0.0f32; dim];
                        if self.backend.matvec(eh_b, eh_i.ggml_type, dim, dim * 2, &eh, &mut x).is_ok()
                            && self.backend.rmsnorm(&x, &mtp.attn_norm, rms_eps, &mut x_norm).is_ok()
                        {
                            let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                                (kb, ki.ggml_type, 256, &mut k),
                                (vb, vi.ggml_type, 256, &mut v),
                            ];
                            let _ = self.backend.matvec_batch_same_x(&x_norm, &mut ops);
                        }
                    }
                }
            }
        }
        if pos >= mtp.k_hist.len() {
            mtp.k_hist.resize(pos + 1, [0.0f32; 256]);
            mtp.v_hist.resize(pos + 1, [0.0f32; 256]);
        }
        mtp.k_hist[pos] = k;
        mtp.v_hist[pos] = v;
        self.mtp = Some(mtp);
    }

    /// Update MTP's RAM KV history for accepted tokens after a speculative verify batch
    /// and truncate any rejected draft tail so future `draft_mtp` calls see exact target KV.
    pub fn sync_mtp_kv_after_verify(&mut self, accepted_tokens: &[u32], start_pos: usize) {
        if self.mtp.is_none() || accepted_tokens.is_empty() {
            return;
        }
        let pre_h = self.mtp_pre_batch_hidden.clone();
        for (i, &tok) in accepted_tokens.iter().enumerate() {
            let pos = start_pos + i;
            let prev_h = if pos == 0 {
                None
            } else if i == 0 {
                Some(pre_h.clone())
            } else {
                self.batch_hiddens.get(i - 1).cloned()
            };
            self.mtp_fill_kv(tok, prev_h.as_deref(), pos);
        }
        if let Some(ref mut mtp) = self.mtp {
            let keep = start_pos + accepted_tokens.len();
            if mtp.k_hist.len() > keep {
                mtp.k_hist.truncate(keep);
                mtp.v_hist.truncate(keep);
            }
        }
    }

    /// Compute the default persistent expert-heat cache path for a model file:
    /// `~/.airtier/cache/<stem>_<file_len_hex>.experts`.
    pub fn default_expert_cache_path(model_path: &std::path::Path) -> std::path::PathBuf {
        let home = std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let safe_stem: String = stem
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let flen = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
        home.join(".airtier")
            .join("cache")
            .join(format!("{safe_stem}_{flen:x}.experts"))
    }

    /// Load persistent expert-heat counts (`ATEX` v1), decaying prior counts by `>> 1` so stale
    /// workloads age out gracefully. Pre-pinning executes automatically after the trunk warms.
    pub fn load_expert_heat_cache(&mut self, path: &std::path::Path) -> std::io::Result<usize> {
        let data = std::fs::read(path)?;
        if data.len() < 16 || &data[0..4] != b"ATEX" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad ATEX header"));
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let n_layers = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let n_exp = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if version != 1 || n_layers != self.expert_hits.len() || n_exp == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "ATEX geometry mismatch"));
        }
        let expected = 16 + n_layers * n_exp * 4;
        if data.len() < expected || self.expert_hits.first().map(|r| r.len()).unwrap_or(0) != n_exp {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "ATEX size mismatch"));
        }
        let mut loaded = 0usize;
        let mut off = 16usize;
        for l in 0..n_layers {
            for e in 0..n_exp {
                let raw = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                off += 4;
                let decayed = raw >> 1;
                if decayed > 0 {
                    self.expert_hits[l][e] = decayed;
                    loaded += 1;
                }
            }
        }
        if loaded > 0 {
            self.warm_pending = true;
        }
        Ok(loaded)
    }

    /// Save per-layer expert-heat counts (`ATEX` v1) to disk.
    pub fn save_expert_heat_cache(&self, path: &std::path::Path) -> std::io::Result<()> {
        let n_layers = self.expert_hits.len();
        let n_exp = self.expert_hits.first().map(|r| r.len()).unwrap_or(0);
        if n_layers == 0 || n_exp == 0 {
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut buf = Vec::with_capacity(16 + n_layers * n_exp * 4);
        buf.extend_from_slice(b"ATEX");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(n_layers as u32).to_le_bytes());
        buf.extend_from_slice(&(n_exp as u32).to_le_bytes());
        for row in &self.expert_hits {
            for &c in row {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(path, buf)
    }

    /// Pre-pin the globally hottest CUDA-supported experts into spare VRAM after trunk warm-up.
    pub fn warm_pinned_experts_from_heat(&mut self) -> usize {
        self.warm_pending = false;
        if self.backend.remaining_vram_bytes() == 0 {
            return 0;
        }
        let thresh = pin_threshold();
        let mut cands: Vec<(u32, usize, usize)> = Vec::new();
        for (l, row) in self.expert_hits.iter().enumerate() {
            for (e, &h) in row.iter().enumerate() {
                if h >= thresh && !self.expert_pinned[l][e] {
                    cands.push((h, l, e));
                }
            }
        }
        if cands.is_empty() {
            return 0;
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut pinned_now = 0usize;
        for (_, l, e) in cands {
            let up_name = format!("blk.{l}.ffn_up_exps.weight");
            let dn_name = format!("blk.{l}.ffn_down_exps.weight");
            let (Some(ui), Some(di), Some(ub), Some(db)) = (
                self.gguf.tensors.get(&up_name),
                self.gguf.tensors.get(&dn_name),
                self.gguf.tensor_bytes(&up_name),
                self.gguf.tensor_bytes(&dn_name),
            ) else {
                continue;
            };
            let ok = matches!(
                ui.ggml_type,
                GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
                    | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                    | GgmlType::IQ4XS | GgmlType::MXFP4
            ) && matches!(
                di.ggml_type,
                GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
                    | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                    | GgmlType::IQ4XS | GgmlType::MXFP4
            );
            if !ok {
                continue;
            }
            let n_exp = self.expert_pinned[l].len().max(1);
            let us = ub.len() / n_exp;
            let ds = db.len() / n_exp;
            if self.backend.remaining_vram_bytes() < us + ds {
                break;
            }
            if e * us + us <= ub.len() && e * ds + ds <= db.len() {
                let up_s = &ub[e * us..(e + 1) * us];
                let dn_s = &db[e * ds..(e + 1) * ds];
                if self.backend.cache_weight_if_fits(up_s) {
                    if self.backend.cache_weight_if_fits(dn_s) {
                        self.mark_expert_pinned(l, e);
                        pinned_now += 1;
                    } else {
                        self.backend.free_weight(up_s);
                    }
                }
            }
        }
        pinned_now
    }

    /// Draft `k` tokens autoregressively using the attached NextN MTP layer.
    pub fn draft_mtp(
        &mut self,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>, EngineError> {
        use rayon::prelude::*;

        let Some(mut mtp) = self.mtp.take() else {
            return Ok(Vec::new());
        };
        let dim = self.config.dim;
        let rms_eps = self.config.rms_norm_eps;
        let vocab_size = self.config.vocab_size;
        let l = mtp.layer_idx;
        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };

        let mut drafts = Vec::with_capacity(k);
        let mut prev_h = self.last_hidden.clone();
        let mut tok = cur_tok;

        // Keep MTP Q8_0 draft layer weights on CPU by default so they don't evict the target
        // model's hot routed experts from VRAM (145 -> 91 pinned). lm_head stays on GPU since
        // it is already resident for the target model. Override with AIRTIER_MTP_CPU=0.
        let mtp_cpu = mtp_cpu_enabled();
        let cpu_backend = airtier_backend::CpuBackend::new();
        let res: Result<(), EngineError> = (|| {
            for j in 0..k {
                let mut emb = vec![0.0f32; dim];
                self.load_embedding(tok, &mut emb)?;
                let mut e_n = vec![0.0f32; dim];
                let mut h_n = vec![0.0f32; dim];
                self.backend.rmsnorm(&emb, &mtp.enorm, rms_eps, &mut e_n)?;
                self.backend.rmsnorm(&prev_h, &mtp.hnorm, rms_eps, &mut h_n)?;
                let mut eh = Vec::with_capacity(dim * 2);
                eh.extend_from_slice(&e_n);
                eh.extend_from_slice(&h_n);

                let eh_name = format!("blk.{l}.nextn.eh_proj.weight");
                let eh_i = mtp.gguf.tensors.get(&eh_name).ok_or_else(|| EngineError::MissingTensor(eh_name.clone()))?;
                let eh_b = mtp.gguf.tensor_bytes(&eh_name).ok_or_else(|| EngineError::MissingTensor(eh_name.clone()))?;
                let mut x = vec![0.0f32; dim];
                if mtp_cpu {
                    cpu_backend.matvec(eh_b, eh_i.ggml_type, dim, dim * 2, &eh, &mut x)
                } else {
                    self.backend.matvec(eh_b, eh_i.ggml_type, dim, dim * 2, &eh, &mut x)
                }
                .map_err(|e| EngineError::Backend(e.to_string()))?;

                // NoPE MQA attention with MTP's own tiny System RAM KV history.
                let mut x_norm = vec![0.0f32; dim];
                self.backend.rmsnorm(&x, &mtp.attn_norm, rms_eps, &mut x_norm)?;
                let mut attn_out = vec![0.0f32; dim];
                {
                    let n_heads = 16usize;
                    let head_dim = 256usize;
                    let q_dim = n_heads * head_dim;
                    let kv_dim = head_dim;
                    let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
                        let tn = format!("blk.{l}.{suffix}");
                        let info = mtp.gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
                        let raw = mtp.gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
                        Ok((raw, info.ggml_type))
                    };
                    let (qb, qt) = fetch("attn_q.weight")?;
                    let (kb, kt) = fetch("attn_k.weight")?;
                    let (vb, vt) = fetch("attn_v.weight")?;
                    let mut q = vec![0.0f32; q_dim];
                    let mut k = [0.0f32; 256];
                    let mut v = [0.0f32; 256];
                    {
                        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 3] = [
                            (qb, qt, q_dim, &mut q),
                            (kb, kt, kv_dim, &mut k),
                            (vb, vt, kv_dim, &mut v),
                        ];
                        if mtp_cpu {
                            cpu_backend.matvec_batch_same_x(&x_norm, &mut ops)
                        } else {
                            self.backend.matvec_batch_same_x(&x_norm, &mut ops)
                        }
                        .map_err(|e| EngineError::Backend(e.to_string()))?;
                    }
                    let kv_pos = start_pos + j;
                    if kv_pos < mtp.k_hist.len() {
                        mtp.k_hist[kv_pos] = k;
                        mtp.v_hist[kv_pos] = v;
                    } else {
                        mtp.k_hist.push(k);
                        mtp.v_hist.push(v);
                    }
                    let seq_len = mtp.k_hist.len().min(kv_pos + 1);
                    let scale = 1.0f32 / (head_dim as f32).sqrt();
                    let mut a_out = vec![0.0f32; q_dim];
                    let mut scores = vec![0.0f32; seq_len];
                    for h in 0..n_heads {
                        let qh = &q[h * head_dim..(h + 1) * head_dim];
                        for t in 0..seq_len {
                            let kt_ref = &mtp.k_hist[t];
                            let mut dot = 0.0f32;
                            for i in 0..head_dim { dot += qh[i] * kt_ref[i]; }
                            scores[t] = dot * scale;
                        }
                        self.backend.softmax(&mut scores);
                        let oh = &mut a_out[h * head_dim..(h + 1) * head_dim];
                        for t in 0..seq_len {
                            let w = scores[t];
                            if w > 1e-7 {
                                let vt_ref = &mtp.v_hist[t];
                                for i in 0..head_dim { oh[i] += w * vt_ref[i]; }
                            }
                        }
                    }
                    let (ob, ot) = fetch("attn_output.weight")?;
                    if mtp_cpu {
                        cpu_backend.matvec(ob, ot, dim, q_dim, &a_out, &mut attn_out)
                    } else {
                        self.backend.matvec(ob, ot, dim, q_dim, &a_out, &mut attn_out)
                    }
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                for i in 0..dim { x[i] += attn_out[i]; }

                // Latent MoE (CPU parallel MXFP4 routed experts + optional CPU/GPU Q8_0 shared expert).
                let mut moe_norm = vec![0.0f32; dim];
                let mut shexp_norm = vec![0.0f32; dim];
                self.backend.rmsnorm(&x, &mtp.pre_exp_norm, rms_eps, &mut moe_norm)?;
                self.backend.rmsnorm(&x, &mtp.ffn_norm, rms_eps, &mut shexp_norm)?;

                let n_exp = mtp.n_exp;
                let top_k = mtp.top_k;
                let latent_dim = mtp.latent_dim;
                let gate_name = format!("blk.{l}.ffn_gate_inp.weight");
                let lat_dn_name = format!("blk.{l}.ffn_latent_down.weight");
                let lat_up_name = format!("blk.{l}.ffn_latent_up.weight");
                let mut router_raw = vec![0.0f32; n_exp];
                let mut latent_in = vec![0.0f32; latent_dim];
                {
                    let gi = mtp.gguf.tensors.get(&gate_name).ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
                    let gb = mtp.gguf.tensor_bytes(&gate_name).ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
                    let li = mtp.gguf.tensors.get(&lat_dn_name).ok_or_else(|| EngineError::MissingTensor(lat_dn_name.clone()))?;
                    let lb = mtp.gguf.tensor_bytes(&lat_dn_name).ok_or_else(|| EngineError::MissingTensor(lat_dn_name.clone()))?;
                    let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                        (gb, gi.ggml_type, n_exp, &mut router_raw),
                        (lb, li.ggml_type, latent_dim, &mut latent_in),
                    ];
                    if mtp_cpu {
                        cpu_backend.matvec_batch_same_x(&moe_norm, &mut ops)
                    } else {
                        self.backend.matvec_batch_same_x(&moe_norm, &mut ops)
                    }
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                let probs: Vec<f32> = router_raw.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut scored: Vec<(usize, f32)> = probs
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (i, p + mtp.exp_probs_b.get(i).copied().unwrap_or(0.0)))
                    .collect();
                scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                scored.truncate(top_k);
                let mut wv: Vec<(usize, f32)> = scored.into_iter().map(|(idx, _)| (idx, probs[idx])).collect();
                let w_sum: f32 = wv.iter().map(|&(_, w)| w).sum::<f32>().max(1e-6);
                for (_, w) in &mut wv { *w = (*w / w_sum) * mtp.w_scale; }

                let up_name = format!("blk.{l}.ffn_up_exps.weight");
                let dn_name = format!("blk.{l}.ffn_down_exps.weight");
                let sh_up_name = format!("blk.{l}.ffn_up_shexp.weight");
                let sh_dn_name = format!("blk.{l}.ffn_down_shexp.weight");
                let ui = mtp.gguf.tensors.get(&up_name).ok_or_else(|| EngineError::MissingTensor(up_name.clone()))?;
                let di = mtp.gguf.tensors.get(&dn_name).ok_or_else(|| EngineError::MissingTensor(dn_name.clone()))?;
                let ub = mtp.gguf.tensor_bytes(&up_name).ok_or_else(|| EngineError::MissingTensor(up_name.clone()))?;
                let db = mtp.gguf.tensor_bytes(&dn_name).ok_or_else(|| EngineError::MissingTensor(dn_name.clone()))?;
                let exp_ffn = ui.dims[1] as usize;
                let us = ub.len() / n_exp;
                let ds = db.len() / n_exp;
                let sh_len = mtp.gguf.tensors.get(&sh_up_name).map(|t| t.dims[1] as usize).unwrap_or(0);
                let mut sh_out = vec![0.0f32; dim];
                let mut expert_buf = vec![0.0f32; top_k * latent_dim];

                let backend_ref = &self.backend;
                if prefetch_enabled() {
                    let mut pf: Vec<&[u8]> = Vec::with_capacity(top_k * 2);
                    for &(eid, _) in &wv {
                        pf.push(&ub[eid * us..(eid + 1) * us]);
                        pf.push(&db[eid * ds..(eid + 1) * ds]);
                    }
                    airtier_format::prefetch_slices(&pf);
                }
                rayon::join(
                    || {
                        expert_buf
                            .par_chunks_mut(latent_dim)
                            .enumerate()
                            .for_each(|(slot, eo)| {
                                let eid = wv[slot].0;
                                let u_s = &ub[eid * us..(eid + 1) * us];
                                let d_s = &db[eid * ds..(eid + 1) * ds];
                                let mut h_e = vec![0.0f32; exp_ffn];
                                let _ = airtier_backend::matvec_serial(u_s, ui.ggml_type, exp_ffn, latent_dim, &latent_in, &mut h_e);
                                relu2_inplace(&mut h_e);
                                let _ = airtier_backend::matvec_serial(d_s, di.ggml_type, latent_dim, exp_ffn, &h_e, eo);
                            });
                    },
                    || {
                        if sh_len > 0 {
                            if let (Some(sui), Some(sub), Some(sdi), Some(sdb)) = (
                                mtp.gguf.tensors.get(&sh_up_name),
                                mtp.gguf.tensor_bytes(&sh_up_name),
                                mtp.gguf.tensors.get(&sh_dn_name),
                                mtp.gguf.tensor_bytes(&sh_dn_name),
                            ) {
                                let mut h_sh = vec![0.0f32; sh_len];
                                if mtp_cpu {
                                    let _ = cpu_backend.matvec(sub, sui.ggml_type, sh_len, dim, &shexp_norm, &mut h_sh);
                                    relu2_inplace(&mut h_sh);
                                    let _ = cpu_backend.matvec(sdb, sdi.ggml_type, dim, sh_len, &h_sh, &mut sh_out);
                                } else {
                                    let _ = backend_ref.matvec(sub, sui.ggml_type, sh_len, dim, &shexp_norm, &mut h_sh);
                                    relu2_inplace(&mut h_sh);
                                    let _ = backend_ref.matvec(sdb, sdi.ggml_type, dim, sh_len, &h_sh, &mut sh_out);
                                }
                            }
                        }
                    },
                );

                let mut routed_lat = vec![0.0f32; latent_dim];
                for (slot, &(_, w)) in wv.iter().enumerate() {
                    let eo = &expert_buf[slot * latent_dim..(slot + 1) * latent_dim];
                    for i in 0..latent_dim { routed_lat[i] += w * eo[i]; }
                }
                let mut routed_normed = vec![0.0f32; latent_dim];
                self.backend.rmsnorm(&routed_lat, &mtp.routed_norm, rms_eps, &mut routed_normed)?;
                let mut routed_out = vec![0.0f32; dim];
                let lui = mtp.gguf.tensors.get(&lat_up_name).ok_or_else(|| EngineError::MissingTensor(lat_up_name.clone()))?;
                let lub = mtp.gguf.tensor_bytes(&lat_up_name).ok_or_else(|| EngineError::MissingTensor(lat_up_name.clone()))?;
                if mtp_cpu {
                    cpu_backend.matvec(lub, lui.ggml_type, dim, latent_dim, &routed_normed, &mut routed_out)
                } else {
                    self.backend.matvec(lub, lui.ggml_type, dim, latent_dim, &routed_normed, &mut routed_out)
                }
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                for i in 0..dim { x[i] += sh_out[i] + routed_out[i]; }

                let t_mtp = if profile_nemo() { Some(std::time::Instant::now()) } else { None };
                let mut h_final = vec![0.0f32; dim];
                self.backend.rmsnorm(&x, &mtp.shared_head_norm, rms_eps, &mut h_final)?;
                let mut logits = vec![0.0f32; vocab_size];
                self.backend_proj(lm_head_name, vocab_size, dim, &h_final, &mut logits)?;
                let next_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                if let Some(t) = t_mtp {
                    eprintln!("  [mtp pos={} j={j}] lm_head={:.1}ms draft={next_tok}", start_pos + j, t.elapsed().as_secs_f64() * 1000.0);
                }
                drafts.push(next_tok);
                prev_h = x;
                tok = next_tok;
            }
            Ok(())
        })();
        self.mtp = Some(mtp);
        res?;
        Ok(drafts)
    }

    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let prof = profile_nemo();
        let t_total = std::time::Instant::now();
        let t_tele = t_total;
        let (mut ms_gdp, mut ms_mqa, mut ms_dense, mut ms_moe) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

        let dim = self.config.dim;
        let rms_norm_eps = self.config.rms_norm_eps;
        let gdp_norm_eps = self.gdp_norm_eps;
        let vocab_size = self.config.vocab_size;
        let n_hc = self.nemo_cfg.hyper_connection_count.max(1);
        let n_layers = self.nemo_cfg.n_layers;
        let layer_kinds = self.nemo_cfg.layer_kinds.clone();

        // Initialize multi-stream hyper-connection residual state by replicating embedding.
        let mut emb = vec![0.0f32; dim];
        self.load_embedding(token_id, &mut emb)?;
        let mut hc_streams = vec![emb; n_hc];
        let mut x = vec![0.0f32; dim];
        let mut x_norm = vec![0.0f32; dim];
        let mut sub_out = vec![0.0f32; dim];
        let mut moe_norm_pre = vec![0.0f32; dim];
        let mut moe_in = vec![0.0f32; dim];

        for layer in 0..n_layers {
            let lf = &self.layer_f32[layer];
            let is_moe = matches!(
                layer_kinds[layer],
                NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe
            );
            // In shortcut MoE blocks, the routed expert input reads the block streams
            // BEFORE the sequence mixer writes back (official Nemotron Shortcut spec).
            if is_moe {
                let mr = lf.hc_moe_read.as_deref().unwrap_or(&lf.hc_attn_read);
                hc_read_streams(&hc_streams, mr, &mut moe_in);
                self.backend
                    .rmsnorm(&moe_in, &lf.pre_exp_norm, rms_norm_eps, &mut moe_norm_pre)?;
            }

            // --- Sublayer 1: Sequence mixer (Gated DeltaProduct SSM or NoPE MQA Attention) ---
            hc_read_streams(&hc_streams, &lf.hc_attn_read, &mut x);
            self.backend
                .rmsnorm(&x, &lf.attn_norm, rms_norm_eps, &mut x_norm)?;

            {
                let _tele_trunk = crate::telemetry::TimedPhase::new(&crate::telemetry::telemetry().gpu_trunk_ms);
                match layer_kinds[layer] {
                    NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::Mamba2Moe => {
                        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                        let ssm_state = &mut self.ssm_states[layer];
                        let conv_state = &mut self.conv_states[layer];
                        gdp_ssm_forward(
                            &self.backend,
                            self.gguf,
                            &self.nemo_cfg,
                            layer,
                            &x_norm,
                            &mut sub_out,
                            ssm_state,
                            conv_state,
                            lf,
                            gdp_norm_eps,
                        )?;
                        if let Some(t) = t0 { ms_gdp += t.elapsed().as_secs_f64() * 1000.0; }
                    }
                    NemochonkLayerKind::SparseMlaDense | NemochonkLayerKind::SparseMlaMoe => {
                        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                        let kv_layer = self.attn_layer_map[layer].unwrap_or(0);
                        nemo_mqa_attention(
                            &self.backend,
                            self.gguf,
                            &self.config,
                            &mut self.kv_cache,
                            layer,
                            kv_layer,
                            block_table,
                            pos,
                            &x_norm,
                            &mut sub_out,
                        )?;
                        if let Some(t) = t0 { ms_mqa += t.elapsed().as_secs_f64() * 1000.0; }
                    }
                }
            }

            hc_mix_and_write(&mut hc_streams, &lf.hc_attn_mix, &lf.hc_attn_write, &sub_out);

            // --- Sublayer 2: FFN (Dense ReLU² or Latent MoE + Shared Expert) ---
            hc_read_streams(&hc_streams, &lf.hc_ffn_read, &mut x);
            self.backend
                .rmsnorm(&x, &lf.ffn_norm, rms_norm_eps, &mut x_norm)?;

            match layer_kinds[layer] {
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::SparseMlaDense => {
                    let _tele_dense = crate::telemetry::TimedPhase::new(&crate::telemetry::telemetry().gpu_trunk_ms);
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let up_name = format!("blk.{layer}.ffn_up.weight");
                    let dn_name = format!("blk.{layer}.ffn_down.weight");
                    if let Some(up_info) = self.gguf.tensors.get(&up_name) {
                        let ffn_len = up_info.dims[1] as usize;
                        let mut h = vec![0.0f32; ffn_len];
                        self.backend_proj(&up_name, ffn_len, dim, &x_norm, &mut h)?;
                        relu2_inplace(&mut h);
                        self.backend_proj(&dn_name, dim, ffn_len, &h, &mut sub_out)?;
                    } else {
                        continue;
                    }
                    if let Some(t) = t0 { ms_dense += t.elapsed().as_secs_f64() * 1000.0; }
                }
                NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe => {
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    self.latent_moe_forward(layer, &moe_norm_pre, &x_norm, &mut sub_out)?;
                    if let Some(t) = t0 { ms_moe += t.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            let lf = &self.layer_f32[layer];
            hc_mix_and_write(&mut hc_streams, &lf.hc_ffn_mix, &lf.hc_ffn_write, &sub_out);

            if debug_nemo() && (layer <= 3 || layer == n_layers - 1) {
                let s0_max = hc_streams[0].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let s0_rms = (hc_streams[0].iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
                let sub_rms = (sub_out.iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
                eprintln!("[nemo pos={pos} L{layer:02} {:?}] sub_rms={sub_rms:.4} s0_rms={s0_rms:.4} s0_max={s0_max:.4}", layer_kinds[layer]);
            }
        }

        // Collapse final hyper-connection streams and project logits.
        let prev_h = if self.mtp.is_some() && pos > 0 {
            Some(self.last_hidden.clone())
        } else {
            None
        };
        hc_read_streams(&hc_streams, &self.hc_head_read, &mut x);
        if self.last_hidden.len() == dim {
            self.last_hidden.copy_from_slice(&x);
        } else {
            self.last_hidden = x.clone();
        }
        self.backend
            .rmsnorm(&x, &self.output_norm_f32, rms_norm_eps, &mut x_norm)?;

        let t_lm = if prof { Some(std::time::Instant::now()) } else { None };
        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut logits = vec![0.0f32; vocab_size];
        {
            let _tele_lm = crate::telemetry::TimedPhase::new(&crate::telemetry::telemetry().gpu_trunk_ms);
            self.backend_proj(lm_head_name, vocab_size, dim, &x_norm, &mut logits)?;
        }
        self.trunk_warmed = true;
        if self.warm_pending {
            let n = self.warm_pinned_experts_from_heat();
            if n > 0 {
                eprintln!("[airtier] expert-heat cache pre-pinned {n} hot experts into VRAM");
            }
        }
        if self.mtp.is_some() {
            self.mtp_fill_kv(token_id, prev_h.as_deref(), pos);
        }
        if let Some(t) = t_lm {
            let ms_lm = t.elapsed().as_secs_f64() * 1000.0;
            let ms_tot = t_total.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[nemo-prof pos={pos}] total={ms_tot:.1}ms | gdp={ms_gdp:.1} mqa={ms_mqa:.1} dense={ms_dense:.1} moe={ms_moe:.1} lm_head={ms_lm:.1} swaps={}",
                self.exp_vram_swaps
            );
        }
        {
            let tel = crate::telemetry::telemetry();
            tel.record_decode_ms(t_tele.elapsed().as_secs_f64() * 1000.0);
            tel.record_token(1);
            if crate::telemetry::telemetry_enabled() {
                let tok = tel.tokens_decoded.load(std::sync::atomic::Ordering::Relaxed);
                if tok % 8 == 0 {
                    eprintln!("{}", tel.summary());
                }
            }
        }
        Ok(logits)
    }

    /// Batched multi-token forward for NemoChonk: reads every trunk, LM head, shared-expert,
    /// and unique active routed-expert weight matrix ONCE across up to `batch_max` tokens!
    pub fn forward_tokens_batch(
        &mut self,
        block_table: &mut Vec<usize>,
        token_ids: &[u32],
        start_pos: usize,
        save_states: bool,
        last_logits_only: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<EngineSnapshot>), EngineError> {
        if token_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if token_ids.len() == 1 {
            let l = self.forward_token(block_table, token_ids[0], start_pos)?;
            let snaps = if save_states {
                self.sync_gdp_to_host_all();
                vec![EngineSnapshot {
                    ssm_states: self.ssm_states.clone(),
                    conv_states: self.conv_states.clone(),
                }]
            } else {
                Vec::new()
            };
            return Ok((vec![l], snaps));
        }
        if token_ids.len() > crate::batch_max() {
            let mut all_logits = Vec::with_capacity(token_ids.len());
            let mut all_snaps = if save_states { Vec::with_capacity(token_ids.len()) } else { Vec::new() };
            let mut off = 0;
            while off < token_ids.len() {
                let end = (off + crate::batch_max()).min(token_ids.len());
                let chunk_last = last_logits_only && end == token_ids.len();
                let (l, s) = self.forward_tokens_batch(
                    block_table,
                    &token_ids[off..end],
                    start_pos + off,
                    save_states,
                    chunk_last,
                )?;
                if !last_logits_only {
                    all_logits.extend(l);
                } else if end == token_ids.len() {
                    all_logits = l;
                }
                all_snaps.extend(s);
                off = end;
            }
            return Ok((all_logits, all_snaps));
        }

        // Only pull dirty GPU GDP state back to host when we need per-token snapshots on CPU.
        if save_states {
            self.sync_gdp_to_host_all();
        }

        let nb = token_ids.len();
        let dim = self.config.dim;
        let rms_norm_eps = self.config.rms_norm_eps;
        let gdp_norm_eps = self.gdp_norm_eps;
        let vocab_size = self.config.vocab_size;
        let n_hc = self.nemo_cfg.hyper_connection_count.max(1);
        let n_layers = self.nemo_cfg.n_layers;
        let layer_kinds = self.nemo_cfg.layer_kinds.clone();

        let mut hc_streams: Vec<Vec<Vec<f32>>> = Vec::with_capacity(nb);
        for &tok in token_ids {
            let mut emb = vec![0.0f32; dim];
            self.load_embedding(tok, &mut emb)?;
            hc_streams.push(vec![emb; n_hc]);
        }

        if save_states {
            while self.batch_snaps.len() < nb {
                self.batch_snaps.push(EngineSnapshot {
                    ssm_states: self.ssm_states.iter().map(|v| vec![0.0f32; v.len()]).collect(),
                    conv_states: self.conv_states.iter().map(|v| vec![0.0f32; v.len()]).collect(),
                });
            }
        }

        let mut x = vec![0.0f32; dim];
        let mut x_norms: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; dim]).collect();
        let mut moe_norms: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; dim]).collect();
        let mut sub_outs: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; dim]).collect();

        let prof = profile_nemo();
        let t_tot = std::time::Instant::now();
        let (mut ms_gdp, mut ms_mqa, mut ms_dn, mut ms_moe) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

        for layer in 0..n_layers {
            let lf = &self.layer_f32[layer];
            let is_moe = matches!(
                layer_kinds[layer],
                NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe
            );
            for b in 0..nb {
                if is_moe {
                    let mr = lf.hc_moe_read.as_deref().unwrap_or(&lf.hc_attn_read);
                    hc_read_streams(&hc_streams[b], mr, &mut x);
                    self.backend.rmsnorm(&x, &lf.pre_exp_norm, rms_norm_eps, &mut moe_norms[b])?;
                }
                hc_read_streams(&hc_streams[b], &lf.hc_attn_read, &mut x);
                self.backend.rmsnorm(&x, &lf.attn_norm, rms_norm_eps, &mut x_norms[b])?;
            }

            match layer_kinds[layer] {
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::Mamba2Moe => {
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let ssm_state = &mut self.ssm_states[layer];
                    let conv_state = &mut self.conv_states[layer];
                    gdp_ssm_forward_batch(
                        &self.backend,
                        self.gguf,
                        &self.nemo_cfg,
                        layer,
                        &x_norms,
                        &mut sub_outs,
                        ssm_state,
                        conv_state,
                        lf,
                        gdp_norm_eps,
                        if save_states { Some(&mut self.batch_snaps[..nb]) } else { None },
                    )?;
                    if let Some(t) = t0 { ms_gdp += t.elapsed().as_secs_f64() * 1000.0; }
                }
                NemochonkLayerKind::SparseMlaDense | NemochonkLayerKind::SparseMlaMoe => {
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let kv_layer = self.attn_layer_map[layer].unwrap_or(0);
                    nemo_mqa_attention_batch(
                        &self.backend,
                        self.gguf,
                        &self.config,
                        &mut self.kv_cache,
                        layer,
                        kv_layer,
                        block_table,
                        start_pos,
                        &x_norms,
                        &mut sub_outs,
                    )?;
                    if let Some(t) = t0 { ms_mqa += t.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            for b in 0..nb {
                hc_mix_and_write(&mut hc_streams[b], &lf.hc_attn_mix, &lf.hc_attn_write, &sub_outs[b]);
                hc_read_streams(&hc_streams[b], &lf.hc_ffn_read, &mut x);
                self.backend.rmsnorm(&x, &lf.ffn_norm, rms_norm_eps, &mut x_norms[b])?;
            }

            match layer_kinds[layer] {
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::SparseMlaDense => {
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let up_name = format!("blk.{layer}.ffn_up.weight");
                    let dn_name = format!("blk.{layer}.ffn_down.weight");
                    if let Some(up_info) = self.gguf.tensors.get(&up_name) {
                        let ffn_len = up_info.dims[1] as usize;
                        let up_b = self.gguf.tensor_bytes(&up_name).ok_or_else(|| EngineError::MissingTensor(up_name.clone()))?;
                        let dn_i = self.gguf.tensors.get(&dn_name).ok_or_else(|| EngineError::MissingTensor(dn_name.clone()))?;
                        let dn_b = self.gguf.tensor_bytes(&dn_name).ok_or_else(|| EngineError::MissingTensor(dn_name.clone()))?;
                        let mut h_flat = vec![0.0f32; nb * ffn_len];
                        {
                            let xs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
                            let mut ops = [(up_b, up_info.ggml_type, ffn_len, h_flat.as_mut_slice())];
                            self.backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
                        }
                        relu2_inplace(&mut h_flat);
                        let mut out_flat = vec![0.0f32; nb * dim];
                        {
                            let hs: Vec<&[f32]> = h_flat.chunks_exact(ffn_len).collect();
                            let mut ops = [(dn_b, dn_i.ggml_type, dim, out_flat.as_mut_slice())];
                            self.backend.matvec_batch_same_xs(&hs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
                        }
                        for b in 0..nb {
                            sub_outs[b].copy_from_slice(&out_flat[b * dim..(b + 1) * dim]);
                        }
                    } else {
                        continue;
                    }
                    if let Some(t) = t0 { ms_dn += t.elapsed().as_secs_f64() * 1000.0; }
                }
                NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe => {
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    self.latent_moe_forward_batch(layer, &moe_norms, &x_norms, &mut sub_outs)?;
                    if let Some(t) = t0 { ms_moe += t.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            let lf = &self.layer_f32[layer];
            for b in 0..nb {
                hc_mix_and_write(&mut hc_streams[b], &lf.hc_ffn_mix, &lf.hc_ffn_write, &sub_outs[b]);
            }
        }

        if self.mtp_pre_batch_hidden.len() == dim {
            self.mtp_pre_batch_hidden.copy_from_slice(&self.last_hidden);
        } else {
            self.mtp_pre_batch_hidden = self.last_hidden.clone();
        }
        self.batch_hiddens.resize(nb, Vec::new());
        let lm_start = if last_logits_only { nb - 1 } else { 0 };
        for b in 0..nb {
            hc_read_streams(&hc_streams[b], &self.hc_head_read, &mut x);
            if self.batch_hiddens[b].len() == dim {
                self.batch_hiddens[b].copy_from_slice(&x);
            } else {
                self.batch_hiddens[b] = x.clone();
            }
            if b >= lm_start {
                self.backend.rmsnorm(&x, &self.output_norm_f32, rms_norm_eps, &mut x_norms[b])?;
            }
        }
        if let Some(last) = self.batch_hiddens.last() {
            if self.last_hidden.len() == dim {
                self.last_hidden.copy_from_slice(last);
            }
        }
        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_i = self.gguf.tensors.get(lm_head_name).ok_or_else(|| EngineError::MissingTensor(lm_head_name.to_string()))?;
        let lm_b = self.gguf.tensor_bytes(lm_head_name).ok_or_else(|| EngineError::MissingTensor(lm_head_name.to_string()))?;
        let t_lm = if prof { Some(std::time::Instant::now()) } else { None };
        let lm_n = nb - lm_start;
        let mut logits_flat = vec![0.0f32; lm_n * vocab_size];
        {
            let xs: Vec<&[f32]> = x_norms[lm_start..].iter().map(|v| v.as_slice()).collect();
            let mut ops = [(lm_b, lm_i.ggml_type, vocab_size, logits_flat.as_mut_slice())];
            self.backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        self.trunk_warmed = true;
        if self.warm_pending {
            let n = self.warm_pinned_experts_from_heat();
            if n > 0 {
                eprintln!("[airtier] expert-heat cache pre-pinned {n} hot experts into VRAM");
            }
        }
        if !save_states && self.mtp.is_some() {
            let pre_h = self.mtp_pre_batch_hidden.clone();
            let hiddens_copy = self.batch_hiddens.clone();
            for b in 0..nb {
                let pos = start_pos + b;
                let prev_h = if pos == 0 {
                    None
                } else if b == 0 {
                    Some(pre_h.as_slice())
                } else {
                    hiddens_copy.get(b - 1).map(|v| v.as_slice())
                };
                self.mtp_fill_kv(token_ids[b], prev_h, pos);
            }
        }
        if let Some(t) = t_lm {
            eprintln!(
                "[nemo-batch nb={nb} pos={start_pos} snap={save_states}] total={:.1}ms ({:.1}ms/tok) | gdp={ms_gdp:.1} mqa={ms_mqa:.1} dense={ms_dn:.1} moe={ms_moe:.1} lm_head={:.1}",
                t_tot.elapsed().as_secs_f64() * 1000.0,
                t_tot.elapsed().as_secs_f64() * 1000.0 / nb as f64,
                t.elapsed().as_secs_f64() * 1000.0,
            );
        }
        let out_logits: Vec<Vec<f32>> = logits_flat
            .chunks_exact(vocab_size)
            .map(|c| c.to_vec())
            .collect();
        Ok((out_logits, Vec::new()))
    }

    fn latent_moe_forward_batch(
        &mut self,
        layer: usize,
        moe_norms: &[Vec<f32>],
        shexp_norms: &[Vec<f32>],
        outs: &mut [Vec<f32>],
    ) -> Result<(), EngineError> {
        use rayon::prelude::*;

        let nb = moe_norms.len();
        let dim = self.config.dim;
        let n_exp = self.nemo_cfg.expert_count.max(1);
        let top_k = self.nemo_cfg.expert_used_count.min(n_exp).max(1);
        let latent_dim = self.nemo_cfg.moe_latent_size.max(1);
        let rms_eps = self.config.rms_norm_eps;
        let w_scale = self.nemo_cfg.expert_weights_scale;

        let gate_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let lat_dn_name = format!("blk.{layer}.ffn_latent_down.weight");
        let lat_up_name = format!("blk.{layer}.ffn_latent_up.weight");
        let mut router_flat = vec![0.0f32; nb * n_exp];
        let mut latent_in_flat = vec![0.0f32; nb * latent_dim];
        {
            let gi = self.gguf.tensors.get(&gate_name).ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let gb = self.gguf.tensor_bytes(&gate_name).ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let li = self.gguf.tensors.get(&lat_dn_name).ok_or_else(|| EngineError::MissingTensor(lat_dn_name.clone()))?;
            let lb = self.gguf.tensor_bytes(&lat_dn_name).ok_or_else(|| EngineError::MissingTensor(lat_dn_name.clone()))?;
            let xs: Vec<&[f32]> = moe_norms.iter().map(|v| v.as_slice()).collect();
            let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                (gb, gi.ggml_type, n_exp, &mut router_flat),
                (lb, li.ggml_type, latent_dim, &mut latent_in_flat),
            ];
            self.backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
        }

        let bias = &self.layer_f32[layer].exp_probs_b;
        let routed_norm_w = self.layer_f32[layer].routed_norm.clone();
        let mut weights_all: Vec<Vec<(usize, f32)>> = Vec::with_capacity(nb);
        // Group unique active expert IDs across ALL `nb` tokens so each expert is read ONCE!
        let mut eid_to_uses: std::collections::HashMap<usize, Vec<(usize, usize)>> = std::collections::HashMap::new();
        for b in 0..nb {
            let raw = &router_flat[b * n_exp..(b + 1) * n_exp];
            let probs: Vec<f32> = raw.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut scored: Vec<(usize, f32)> = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i, p + bias.get(i).copied().unwrap_or(0.0)))
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(top_k);
            let mut wv: Vec<(usize, f32)> = scored.into_iter().map(|(idx, _)| (idx, probs[idx])).collect();
            let w_sum: f32 = wv.iter().map(|&(_, w)| w).sum::<f32>().max(1e-6);
            for (slot, (eid, w)) in wv.iter_mut().enumerate() {
                *w = (*w / w_sum) * w_scale;
                eid_to_uses.entry(*eid).or_default().push((b, slot));
            }
            weights_all.push(wv);
        }

        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
        let dn_name = format!("blk.{layer}.ffn_down_exps.weight");
        let sh_up_name = format!("blk.{layer}.ffn_up_shexp.weight");
        let sh_dn_name = format!("blk.{layer}.ffn_down_shexp.weight");
        let sh_len = self.gguf.tensors.get(&sh_up_name).map(|t| t.dims[1] as usize).unwrap_or(0);
        let (Some(ui), Some(di), Some(ub), Some(db)) = (
            self.gguf.tensors.get(&up_name),
            self.gguf.tensors.get(&dn_name),
            self.gguf.tensor_bytes(&up_name),
            self.gguf.tensor_bytes(&dn_name),
        ) else {
            return Ok(());
        };
        let exp_ffn = ui.dims[1] as usize;
        let us = ub.len() / n_exp;
        let ds = db.len() / n_exp;
        let cuda_exp_ok = matches!(
            ui.ggml_type,
            GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
                | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                | GgmlType::IQ4XS | GgmlType::MXFP4
        ) && matches!(
            di.ggml_type,
            GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
                | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                | GgmlType::IQ4XS | GgmlType::MXFP4
        );

        let mut gpu_items: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut cpu_items: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let active_eids: Vec<usize> = eid_to_uses.keys().copied().collect();
        for (eid, uses) in eid_to_uses {
            let n_uses = uses.len() as u64;
            self.exp_vram_total += n_uses;
            self.expert_hits[layer][eid] = self.expert_hits[layer][eid].saturating_add(n_uses as u32);
            if self.expert_pinned[layer][eid] {
                self.exp_vram_hits += n_uses;
                gpu_items.push((eid, uses));
            } else if self.trunk_warmed
                && cuda_exp_ok
                && self.expert_hits[layer][eid] >= pin_threshold()
                && self.try_pin_or_replace(
                    layer,
                    eid,
                    &ub[eid * us..(eid + 1) * us],
                    &db[eid * ds..(eid + 1) * ds],
                    us,
                    ds,
                    &active_eids,
                )
            {
                self.exp_vram_hits += n_uses;
                gpu_items.push((eid, uses));
            } else {
                cpu_items.push((eid, uses));
            }
        }

        let mut expert_buf = vec![0.0f32; nb * top_k * latent_dim];
        let mut sh_in_flat = Vec::with_capacity(nb * dim);
        for v in shexp_norms {
            sh_in_flat.extend_from_slice(v);
        }
        let mut sh_out_flat = vec![0.0f32; nb * dim];

        // Pack inputs for GPU-resident unique experts.
        let mut gpu_exp_xs: Vec<f32> = Vec::new();
        let mut gpu_meta: Vec<(&[u8], &[u8], usize)> = Vec::with_capacity(gpu_items.len());
        let mut gpu_total_x = 0usize;
        for (eid, uses) in &gpu_items {
            for &(b, _slot) in uses {
                gpu_exp_xs.extend_from_slice(&latent_in_flat[b * latent_dim..(b + 1) * latent_dim]);
            }
            gpu_meta.push((&ub[eid * us..(eid + 1) * us], &db[eid * ds..(eid + 1) * ds], uses.len()));
            gpu_total_x += uses.len();
        }
        let mut gpu_exp_outs = vec![0.0f32; gpu_total_x * latent_dim];

        // Resolve each CPU expert's (up, down) byte slices: RAM pool if resident, else mmap fallback.
        // Prefill deliberately does not populate the RAM pool (avoid duplicate copies / thrash);
        // decode populates it asynchronously via background prefetch and reuses it token-by-token.
        if let Some(store) = self.expert_store.get_mut(layer).and_then(|s| s.as_mut()) {
            let _ = store.poll_prefetch(&[]);
        }
        let cpu_payloads: Vec<(&[u8], &[u8])> = cpu_items
            .iter()
            .map(|(eid, _)| {
                let key = ExpertKey { layer, expert: *eid };
                self.expert_store[layer]
                    .as_ref()
                    .and_then(|s| s.peek_payload(key))
                    .unwrap_or((&ub[eid * us..(eid + 1) * us], &db[eid * ds..(eid + 1) * ds]))
            })
            .collect();

        // Batch-prefetch cold CPU expert slices via OS virtual memory hint ONLY when opted in
        // (`AIRTIER_PREFETCH=1`, useful for NVMe-overflow models). For RAM-resident models,
        // synchronous Win32 `PrefetchVirtualMemory` adds heavy kernel page-table lock overhead.
        if prefetch_enabled() && !cpu_payloads.is_empty() {
            let mut pf: Vec<&[u8]> = Vec::with_capacity(cpu_payloads.len() * 2);
            for &(u, d) in &cpu_payloads {
                pf.push(u);
                pf.push(d);
            }
            airtier_format::prefetch_slices(&pf);
        }

        // Pre-quantize each batch token's latent input ONCE per layer for the AVX2 Q8_K path
        // used by m==1 unique routed experts (~93-95% of CPU experts in nb=3..8 batches).
        let lat_is_iq = matches!(
            ui.ggml_type,
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
        );
        let dn_is_iq = matches!(
            di.ggml_type,
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
        );
        let latent_q8ks: Vec<airtier_backend::iq_quants::Q8KRow> = if lat_is_iq {
            (0..nb)
                .map(|b| {
                    let mut row = airtier_backend::iq_quants::Q8KRow::with_capacity_cols(latent_dim);
                    airtier_backend::iq_quants::quantize_row_q8_k_into(
                        &latent_in_flat[b * latent_dim..(b + 1) * latent_dim],
                        &mut row,
                    );
                    row
                })
                .collect()
        } else {
            Vec::new()
        };

        // Overlap parallel CPU unique experts (each weight row read ONCE!) with batched GPU call
        // via rayon::join (avoids 28x/batch OS thread spawn/join overhead).
        let backend_ref = &self.backend;
        let lat_in_ref = &latent_in_flat;
        let sh_in_ref = &sh_in_flat;
        let lat_q8k_ref = &latent_q8ks;
        let (cpu_res, ()) = rayon::join(
            || {
                cpu_items
                    .par_iter()
                    .zip(cpu_payloads.par_iter())
                    .map_init(
                        || {
                            (
                                Vec::<f32>::with_capacity(exp_ffn),
                                Vec::<f32>::with_capacity(latent_dim),
                                if dn_is_iq {
                                    airtier_backend::iq_quants::Q8KRow::with_capacity_cols(exp_ffn)
                                } else {
                                    airtier_backend::iq_quants::Q8KRow::with_capacity_cols(0)
                                },
                            )
                        },
                        |(h_buf, eo_buf, h_q8k), ((_eid, uses), &(u_s, d_s))| {
                            let m = uses.len();
                            if m == 1 && lat_is_iq {
                                let b = uses[0].0;
                                let x0 = &lat_in_ref[b * latent_dim..(b + 1) * latent_dim];
                                h_buf.resize(exp_ffn, 0.0);
                                let _ = airtier_backend::matvec_q8k_serial(
                                    u_s,
                                    ui.ggml_type,
                                    exp_ffn,
                                    latent_dim,
                                    x0,
                                    &lat_q8k_ref[b],
                                    &mut h_buf[..exp_ffn],
                                );
                                relu2_inplace(&mut h_buf[..exp_ffn]);
                                eo_buf.resize(latent_dim, 0.0);
                                if dn_is_iq {
                                    airtier_backend::iq_quants::quantize_row_q8_k_into(
                                        &h_buf[..exp_ffn],
                                        h_q8k,
                                    );
                                    let _ = airtier_backend::matvec_q8k_serial(
                                        d_s,
                                        di.ggml_type,
                                        latent_dim,
                                        exp_ffn,
                                        &h_buf[..exp_ffn],
                                        h_q8k,
                                        &mut eo_buf[..latent_dim],
                                    );
                                } else {
                                    let _ = airtier_backend::matvec_serial(
                                        d_s,
                                        di.ggml_type,
                                        latent_dim,
                                        exp_ffn,
                                        &h_buf[..exp_ffn],
                                        &mut eo_buf[..latent_dim],
                                    );
                                }
                                return eo_buf[..latent_dim].to_vec();
                            }

                            let xs: Vec<&[f32]> = uses
                                .iter()
                                .map(|&(b, _)| &lat_in_ref[b * latent_dim..(b + 1) * latent_dim])
                                .collect();
                            h_buf.resize(m * exp_ffn, 0.0);
                            {
                                let mut h_refs: Vec<&mut [f32]> = h_buf[..m * exp_ffn]
                                    .chunks_exact_mut(exp_ffn)
                                    .collect();
                                let _ = airtier_backend::matvec_multi_x_serial(
                                    u_s,
                                    ui.ggml_type,
                                    exp_ffn,
                                    latent_dim,
                                    &xs,
                                    &mut h_refs,
                                );
                            }
                            relu2_inplace(&mut h_buf[..m * exp_ffn]);
                            eo_buf.resize(m * latent_dim, 0.0);
                            {
                                let h_xs: Vec<&[f32]> = h_buf[..m * exp_ffn]
                                    .chunks_exact(exp_ffn)
                                    .collect();
                                let mut o_refs: Vec<&mut [f32]> = eo_buf[..m * latent_dim]
                                    .chunks_exact_mut(latent_dim)
                                    .collect();
                                let _ = airtier_backend::matvec_multi_x_serial(
                                    d_s,
                                    di.ggml_type,
                                    latent_dim,
                                    exp_ffn,
                                    &h_xs,
                                    &mut o_refs,
                                );
                            }
                            eo_buf[..m * latent_dim].to_vec()
                        },
                    )
                    .collect::<Vec<Vec<f32>>>()
            },
            || {
                let shared_opt = if sh_len > 0 {
                    if let (Some(sh_ui), Some(sh_ub), Some(sh_di), Some(sh_db)) = (
                        self.gguf.tensors.get(&sh_up_name),
                        self.gguf.tensor_bytes(&sh_up_name),
                        self.gguf.tensors.get(&sh_dn_name),
                        self.gguf.tensor_bytes(&sh_dn_name),
                    ) {
                        Some((sh_ub, sh_ui.ggml_type, sh_db, sh_di.ggml_type, sh_len, nb, sh_in_ref.as_slice(), sh_out_flat.as_mut_slice()))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let fused_ok = matches!(
                    backend_ref.try_moe_batch_gpu(
                        shared_opt,
                        &gpu_meta,
                        ui.ggml_type,
                        di.ggml_type,
                        exp_ffn,
                        latent_dim,
                        &gpu_exp_xs,
                        gpu_total_x,
                        &mut gpu_exp_outs,
                    ),
                    Some(Ok(()))
                );
                if !fused_ok {
                    if sh_len > 0 {
                        if let (Some(sh_ui), Some(sh_ub), Some(sh_di), Some(sh_db)) = (
                            self.gguf.tensors.get(&sh_up_name),
                            self.gguf.tensor_bytes(&sh_up_name),
                            self.gguf.tensors.get(&sh_dn_name),
                            self.gguf.tensor_bytes(&sh_dn_name),
                        ) {
                            let xs: Vec<&[f32]> = sh_in_ref.chunks_exact(dim).collect();
                            let mut h_flat = vec![0.0f32; nb * sh_len];
                            let mut ops = [(sh_ub, sh_ui.ggml_type, sh_len, h_flat.as_mut_slice())];
                            let _ = backend_ref.matvec_batch_same_xs(&xs, &mut ops);
                            relu2_inplace(&mut h_flat);
                            let hs: Vec<&[f32]> = h_flat.chunks_exact(sh_len).collect();
                            let mut ops2 = [(sh_db, sh_di.ggml_type, dim, sh_out_flat.as_mut_slice())];
                            let _ = backend_ref.matvec_batch_same_xs(&hs, &mut ops2);
                        }
                    }
                    let mut g_off = 0usize;
                    for (eid, uses) in &gpu_items {
                        let m = uses.len();
                        let u_s = &ub[eid * us..(eid + 1) * us];
                        let d_s = &db[eid * ds..(eid + 1) * ds];
                        let xs: Vec<&[f32]> = uses.iter().map(|&(b, _)| &lat_in_ref[b * latent_dim..(b + 1) * latent_dim]).collect();
                        let mut hs: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; exp_ffn]).collect();
                        {
                            let mut h_refs: Vec<&mut [f32]> = hs.iter_mut().map(|v| v.as_mut_slice()).collect();
                            let _ = airtier_backend::matvec_multi_x_serial(u_s, ui.ggml_type, exp_ffn, latent_dim, &xs, &mut h_refs);
                        }
                        for h in &mut hs { relu2_inplace(h); }
                        let h_xs: Vec<&[f32]> = hs.iter().map(|v| v.as_slice()).collect();
                        let mut eo_vecs: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; latent_dim]).collect();
                        {
                            let mut o_refs: Vec<&mut [f32]> = eo_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                            let _ = airtier_backend::matvec_multi_x_serial(d_s, di.ggml_type, latent_dim, exp_ffn, &h_xs, &mut o_refs);
                        }
                        for (k, v) in eo_vecs.into_iter().enumerate() {
                            gpu_exp_outs[(g_off + k) * latent_dim..(g_off + k + 1) * latent_dim].copy_from_slice(&v);
                        }
                        g_off += m;
                    }
                }
            },
        );

        for ((_, uses), flat) in cpu_items.iter().zip(cpu_res.iter()) {
            for (k, &(b, slot)) in uses.iter().enumerate() {
                expert_buf[(b * top_k + slot) * latent_dim..(b * top_k + slot + 1) * latent_dim]
                    .copy_from_slice(&flat[k * latent_dim..(k + 1) * latent_dim]);
            }
        }
        let mut g_off = 0usize;
        for (_, uses) in &gpu_items {
            for (k, &(b, slot)) in uses.iter().enumerate() {
                expert_buf[(b * top_k + slot) * latent_dim..(b * top_k + slot + 1) * latent_dim]
                    .copy_from_slice(&gpu_exp_outs[(g_off + k) * latent_dim..(g_off + k + 1) * latent_dim]);
            }
            g_off += uses.len();
        }

        let mut normed_all: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; latent_dim]).collect();
        for b in 0..nb {
            let mut routed_lat = vec![0.0f32; latent_dim];
            for (slot, &(_, w)) in weights_all[b].iter().enumerate() {
                let eo = &expert_buf[(b * top_k + slot) * latent_dim..(b * top_k + slot + 1) * latent_dim];
                for i in 0..latent_dim {
                    routed_lat[i] += w * eo[i];
                }
            }
            self.backend.rmsnorm(&routed_lat, &routed_norm_w, rms_eps, &mut normed_all[b])?;
        }
        let lui = self.gguf.tensors.get(&lat_up_name).ok_or_else(|| EngineError::MissingTensor(lat_up_name.clone()))?;
        let lub = self.gguf.tensor_bytes(&lat_up_name).ok_or_else(|| EngineError::MissingTensor(lat_up_name.clone()))?;
        let mut routed_out_flat = vec![0.0f32; nb * dim];
        {
            let xs: Vec<&[f32]> = normed_all.iter().map(|v| v.as_slice()).collect();
            let mut ops = [(lub, lui.ggml_type, dim, routed_out_flat.as_mut_slice())];
            self.backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        for b in 0..nb {
            for i in 0..dim {
                outs[b][i] = sh_out_flat[b * dim + i] + routed_out_flat[b * dim + i];
            }
        }
        Ok(())
    }

    fn latent_moe_forward(
        &mut self,
        layer: usize,
        moe_norm: &[f32],
        shexp_norm: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        use rayon::prelude::*;

        let dim = self.config.dim;
        let n_exp = self.nemo_cfg.expert_count.max(1);
        let top_k = self.nemo_cfg.expert_used_count.min(n_exp).max(1);
        let latent_dim = self.nemo_cfg.moe_latent_size.max(1);
        let rms_eps = self.config.rms_norm_eps;

        let prof = profile_nemo() && (layer == 3 || layer == 25);
        let t_m0 = if prof { Some(std::time::Instant::now()) } else { None };
        // 1+2. Batch router (`ffn_gate_inp`) + latent down (`ffn_latent_down`) — both share `moe_norm`!
        let gate_name = self.moe_names[layer][0].clone();
        let lat_dn_name = self.moe_names[layer][1].clone();
        let lat_up_name = self.moe_names[layer][2].clone();
        if self.moe_router_raw.len() < n_exp {
            self.moe_router_raw.resize(n_exp, 0.0);
        }
        if self.moe_latent_in.len() < latent_dim {
            self.moe_latent_in.resize(latent_dim, 0.0);
        }
        let router_raw = &mut self.moe_router_raw[..n_exp];
        let latent_in = &mut self.moe_latent_in[..latent_dim];
        {
            let gi = self.gguf.tensors.get(gate_name.as_str()).ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let gb = self.gguf.tensor_bytes(gate_name.as_str()).ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let li = self.gguf.tensors.get(lat_dn_name.as_str()).ok_or_else(|| EngineError::MissingTensor(lat_dn_name.clone()))?;
            let lb = self.gguf.tensor_bytes(lat_dn_name.as_str()).ok_or_else(|| EngineError::MissingTensor(lat_dn_name.clone()))?;
            let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                (gb, gi.ggml_type, n_exp, router_raw),
                (lb, li.ggml_type, latent_dim, latent_in),
            ];
            self.backend
                .matvec_batch_same_x(moe_norm, &mut ops)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        self.moe_probs.clear();
        self.moe_probs.extend(self.moe_router_raw[..n_exp].iter().map(|&v| 1.0 / (1.0 + (-v).exp())));
        let probs = &self.moe_probs[..n_exp];
        let bias = &self.layer_f32[layer].exp_probs_b;
        self.moe_scored.clear();
        self.moe_scored.extend(
            probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i, p + bias.get(i).copied().unwrap_or(0.0))),
        );
        self.moe_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.moe_scored.truncate(top_k);

        let mut weights: Vec<(usize, f32)> = self.moe_scored
            .iter()
            .map(|&(idx, _)| (idx, probs[idx]))
            .collect();
        let w_sum: f32 = weights.iter().map(|&(_, w)| w).sum::<f32>().max(1e-6);
        let w_scale = self.nemo_cfg.expert_weights_scale;
        for (_, w) in &mut weights {
            *w = (*w / w_sum) * w_scale;
        }
        let t_m1 = if prof { Some(std::time::Instant::now()) } else { None };

        // 3. Overlap CPU parallel routed experts WITH GPU/backend shared expert!
        let up_name = self.moe_names[layer][3].clone();
        let dn_name = self.moe_names[layer][4].clone();
        let sh_up_name = self.moe_names[layer][5].clone();
        let sh_dn_name = self.moe_names[layer][6].clone();
        let sh_len = self
            .gguf
            .tensors
            .get(&sh_up_name)
            .map(|t| t.dims[1] as usize)
            .unwrap_or(0);

        let eb_need = top_k * latent_dim;
        if self.moe_expert_buf.len() < eb_need {
            self.moe_expert_buf.resize(eb_need, 0.0);
        }
        self.moe_expert_buf[..eb_need].fill(0.0);

        // Partition active routed experts into VRAM-resident (GPU) vs RAM/SSD (CPU).
        let (Some(ui), Some(di), Some(ub), Some(db)) = (
            self.gguf.tensors.get(&up_name),
            self.gguf.tensors.get(&dn_name),
            self.gguf.tensor_bytes(&up_name),
            self.gguf.tensor_bytes(&dn_name),
        ) else {
            return Ok(());
        };
        let exp_ffn = ui.dims[1] as usize;
        let us = ub.len() / n_exp;
        let ds = db.len() / n_exp;

        // Update hit counts and opportunistically pin hot experts (>=2 hits) into spare VRAM
        // AFTER trunk + output.weight are fully resident (`trunk_warmed == true`).
        let mut gpu_slots: Vec<(usize, usize)> = Vec::new();
        let mut cpu_slots: Vec<(usize, usize)> = Vec::new();
        let active_eids: Vec<usize> = weights.iter().map(|&(eid, _)| eid).collect();
        let cuda_exp_ok = matches!(
            ui.ggml_type,
            GgmlType::F32
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ1S
                | GgmlType::IQ4XS
                | GgmlType::MXFP4
        ) && matches!(
            di.ggml_type,
            GgmlType::F32
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ1S
                | GgmlType::IQ4XS
                | GgmlType::MXFP4
        );
        for (slot, &(eid, _)) in weights.iter().enumerate() {
            self.exp_vram_total += 1;
            self.expert_hits[layer][eid] = self.expert_hits[layer][eid].saturating_add(1);
            if self.expert_pinned[layer][eid] {
                self.exp_vram_hits += 1;
                gpu_slots.push((slot, eid));
            } else if self.trunk_warmed
                && cuda_exp_ok
                && self.expert_hits[layer][eid] >= pin_threshold()
                && self.try_pin_or_replace(
                    layer,
                    eid,
                    &ub[eid * us..(eid + 1) * us],
                    &db[eid * ds..(eid + 1) * ds],
                    us,
                    ds,
                    &active_eids,
                )
            {
                self.exp_vram_hits += 1;
                gpu_slots.push((slot, eid));
            } else {
                cpu_slots.push((slot, eid));
            }
        }

        // Non-blocking tier maintenance: drain completed background SSD prefetches into the
        // RAM pool and queue warm-hot experts (hit count >= 2) for async prefetch. Current
        // token always computes from the RAM pool when resident, else mmap (never stalls).
        if !cpu_slots.is_empty() {
            let eids: Vec<usize> = cpu_slots.iter().map(|&(_, eid)| eid).collect();
            let hits: Vec<u32> = eids
                .iter()
                .map(|&eid| self.expert_hits[layer][eid])
                .collect();
            if let Some(store) = self.expert_store.get_mut(layer).and_then(|s| s.as_mut()) {
                let protected: Vec<ExpertKey> = eids
                    .iter()
                    .map(|&eid| ExpertKey { layer, expert: eid })
                    .collect();
                let _ = store.poll_prefetch(&protected);
                for (&eid, &h) in eids.iter().zip(hits.iter()) {
                    if h >= 2 {
                        let _ = store.prefetch_async(ExpertKey { layer, expert: eid });
                    }
                }
            }
        }
        let cpu_payloads: Vec<(&[u8], &[u8])> = cpu_slots
            .iter()
            .map(|&(_, eid)| {
                let key = ExpertKey { layer, expert: eid };
                self.expert_store[layer]
                    .as_ref()
                    .and_then(|s| s.peek_payload(key))
                    .unwrap_or((&ub[eid * us..(eid + 1) * us], &db[eid * ds..(eid + 1) * ds]))
            })
            .collect();

        // Batch-prefetch cold CPU expert slices via OS virtual memory hint ONLY when opted in
        // (`AIRTIER_PREFETCH=1`, useful for NVMe-overflow 120B–1TB models). For RAM-resident
        // models, synchronous Win32 `PrefetchVirtualMemory` adds ~18–22 ms/tok of kernel
        // page-table lock overhead with zero benefit.
        let t_m_pf = if prof { Some(std::time::Instant::now()) } else { None };
        if prefetch_enabled() && !cpu_slots.is_empty() {
            let mut pf: Vec<&[u8]> = Vec::with_capacity(cpu_slots.len() * 2);
            for &(_, eid) in &cpu_slots {
                pf.push(&ub[eid * us..(eid + 1) * us]);
                pf.push(&db[eid * ds..(eid + 1) * ds]);
            }
            airtier_format::prefetch_slices(&pf);
        }

        // Borrow backend + reusable scratch buffers cleanly for parallel CPU+GPU overlap.
        let backend_ref = &self.backend;
        let gpu_need = gpu_slots.len() * latent_dim;
        if self.moe_gpu_eo.len() < gpu_need {
            self.moe_gpu_eo.resize(gpu_need, 0.0);
        }
        let mut gpu_eo_buf = &mut self.moe_gpu_eo[..gpu_need];
        let moe_h_all = &mut self.moe_h_all;
        let moe_cpu_eo = &mut self.moe_cpu_eo;
        let moe_latent_q8k = &mut self.moe_latent_q8k;
        let moe_h_q8k = &mut self.moe_h_q8k;
        let expert_buf = &mut self.moe_expert_buf[..eb_need];
        let latent_in = &self.moe_latent_in[..latent_dim];
        let n_cpu_log = cpu_slots.len();
        let t_m_scope = if prof { Some(std::time::Instant::now()) } else { None };
        let ((cpu_ms, cpu_up_ms, cpu_q8_ms, cpu_dn_ms), gpu_res) = rayon::join(
            || {
                if cpu_slots.is_empty() {
                    return (0.0, 0.0, 0.0, 0.0);
                }
                let _cpu_tel = crate::telemetry::TimedPhase::new(&crate::telemetry::telemetry().cpu_expert_ms);
                let tc = if prof { Some(std::time::Instant::now()) } else { None };
                let (u_be, u_bb) = ui.ggml_type.block_layout();
                let (d_be, d_bb) = di.ggml_type.block_layout();
                let u_row_bytes = (latent_dim as u64 / u_be * u_bb) as usize;
                let d_row_bytes = (exp_ffn as u64 / d_be * d_bb) as usize;
                let n_cpu = cpu_slots.len();

                // Pre-quantize latent_in ONCE per layer into reusable Q8_K buffer.
                let lat_is_iq = matches!(
                    ui.ggml_type,
                    GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                );
                let latent_q8k = if lat_is_iq {
                    airtier_backend::iq_quants::quantize_row_q8_k_into(&latent_in, moe_latent_q8k);
                    Some(&*moe_latent_q8k)
                } else {
                    None
                };
                // Load-balanced parallel MoE fan-out across ALL CPU threads for non-VRAM experts.
                // Choose enough row slices per expert so every thread gets several tasks
                // (avoids the 24-task-on-16-thread two-wave imbalance from a fixed 4 slices).
                let n_threads = rayon::current_num_threads().max(1);
                let up_slices_per_exp = ((n_threads * 3 + n_cpu - 1) / n_cpu.max(1)).clamp(2, 32);
                let up_chunk_rows = (((exp_ffn + up_slices_per_exp - 1) / up_slices_per_exp) + 3) & !3;
                let up_chunks_per_exp = (exp_ffn + up_chunk_rows - 1) / up_chunk_rows;
                let h_need = n_cpu * exp_ffn;
                if moe_h_all.len() < h_need {
                    moe_h_all.resize(h_need, 0.0);
                }
                let h_all = &mut moe_h_all[..h_need];
                h_all
                    .par_chunks_mut(up_chunk_rows)
                    .enumerate()
                    .for_each(|(task_id, h_slice)| {
                        let cidx = task_id / up_chunks_per_exp;
                        let sub = task_id % up_chunks_per_exp;
                        if cidx >= n_cpu { return; }
                        let row_start = sub * up_chunk_rows;
                        let rows = h_slice.len().min(exp_ffn.saturating_sub(row_start));
                        if rows == 0 { return; }
                        let u_payload = cpu_payloads[cidx].0;
                        let u_off = row_start * u_row_bytes;
                        let u_s = &u_payload[u_off..u_off + rows * u_row_bytes];
                        if let Some(y) = latent_q8k {
                            let _ = airtier_backend::matvec_q8k_serial(
                                u_s,
                                ui.ggml_type,
                                rows,
                                latent_dim,
                                &latent_in,
                                y,
                                &mut h_slice[..rows],
                            );
                        } else {
                            let _ = airtier_backend::matvec_serial(
                                u_s,
                                ui.ggml_type,
                                rows,
                                latent_dim,
                                &latent_in,
                                &mut h_slice[..rows],
                            );
                        }
                        relu2_inplace(&mut h_slice[..rows]);
                    });
                let tc_after_up = if prof { Some(std::time::Instant::now()) } else { None };

                // Pre-quantize each expert's ReLU² hidden vector into reusable Q8_K buffers.
                let dn_is_iq = matches!(
                    di.ggml_type,
                    GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                );
                if dn_is_iq {
                    while moe_h_q8k.len() < n_cpu {
                        moe_h_q8k.push(airtier_backend::iq_quants::Q8KRow::with_capacity_cols(exp_ffn));
                    }
                    for cidx in 0..n_cpu {
                        airtier_backend::iq_quants::quantize_row_q8_k_into(
                            &h_all[cidx * exp_ffn..(cidx + 1) * exp_ffn],
                            &mut moe_h_q8k[cidx],
                        );
                    }
                }
                let h_q8k = &*moe_h_q8k;
                let tc_after_q8 = if prof { Some(std::time::Instant::now()) } else { None };
                let dn_slices_per_exp = up_slices_per_exp;
                let dn_chunk_rows = (((latent_dim + dn_slices_per_exp - 1) / dn_slices_per_exp) + 3) & !3;
                let dn_chunks_per_exp = (latent_dim + dn_chunk_rows - 1) / dn_chunk_rows;
                let eo_need = n_cpu * latent_dim;
                if moe_cpu_eo.len() < eo_need {
                    moe_cpu_eo.resize(eo_need, 0.0);
                }
                let cpu_eo_buf = &mut moe_cpu_eo[..eo_need];
                cpu_eo_buf
                    .par_chunks_mut(dn_chunk_rows)
                    .enumerate()
                    .for_each(|(task_id, eo_slice)| {
                        let cidx = task_id / dn_chunks_per_exp;
                        let sub = task_id % dn_chunks_per_exp;
                        if cidx >= n_cpu { return; }
                        let row_start = sub * dn_chunk_rows;
                        let rows = eo_slice.len().min(latent_dim.saturating_sub(row_start));
                        if rows == 0 { return; }
                        let d_payload = cpu_payloads[cidx].1;
                        let d_off = row_start * d_row_bytes;
                        let d_s = &d_payload[d_off..d_off + rows * d_row_bytes];
                        let h_ref = &h_all[cidx * exp_ffn..(cidx + 1) * exp_ffn];
                        if dn_is_iq {
                            let _ = airtier_backend::matvec_q8k_serial(
                                d_s,
                                di.ggml_type,
                                rows,
                                exp_ffn,
                                h_ref,
                                &h_q8k[cidx],
                                &mut eo_slice[..rows],
                            );
                        } else {
                            let _ = airtier_backend::matvec_serial(
                                d_s,
                                di.ggml_type,
                                rows,
                                exp_ffn,
                                h_ref,
                                &mut eo_slice[..rows],
                            );
                        }
                    });

                for (cidx, &(slot, _)) in cpu_slots.iter().enumerate() {
                    expert_buf[slot * latent_dim..(slot + 1) * latent_dim]
                        .copy_from_slice(&cpu_eo_buf[cidx * latent_dim..(cidx + 1) * latent_dim]);
                }
                match (tc, tc_after_up, tc_after_q8) {
                    (Some(t0), Some(t1), Some(t2)) => {
                        let t3 = std::time::Instant::now();
                        (
                            (t3 - t0).as_secs_f64() * 1000.0,
                            (t1 - t0).as_secs_f64() * 1000.0,
                            (t2 - t1).as_secs_f64() * 1000.0,
                            (t3 - t2).as_secs_f64() * 1000.0,
                        )
                    }
                    _ => (0.0, 0.0, 0.0, 0.0),
                }
            },
            || -> Result<f64, EngineError> {
                let _gpu_tel = crate::telemetry::TimedPhase::new(&crate::telemetry::telemetry().gpu_moe_ms);
                let tg = if prof { Some(std::time::Instant::now()) } else { None };
            // Run shared expert + ALL VRAM-pinned hot routed experts in ONE fused GPU launch
            // (1 H2D + 1 D2H + 1 sync instead of 10-20 syncs per layer!).
            let gpu_pairs: Vec<(&[u8], &[u8])> = gpu_slots
                .iter()
                .map(|&(_slot, eid)| (&ub[eid * us..(eid + 1) * us], &db[eid * ds..(eid + 1) * ds]))
                .collect();
            let shared_opt = if sh_len > 0 {
                let sh_ui = self.gguf.tensors.get(&sh_up_name).ok_or_else(|| EngineError::MissingTensor(sh_up_name.clone()))?;
                let sh_ub = self.gguf.tensor_bytes(&sh_up_name).ok_or_else(|| EngineError::MissingTensor(sh_up_name.clone()))?;
                let sh_di = self.gguf.tensors.get(&sh_dn_name).ok_or_else(|| EngineError::MissingTensor(sh_dn_name.clone()))?;
                let sh_db = self.gguf.tensor_bytes(&sh_dn_name).ok_or_else(|| EngineError::MissingTensor(sh_dn_name.clone()))?;
                Some((sh_ub, sh_ui.ggml_type, sh_db, sh_di.ggml_type, sh_len, shexp_norm, &mut *out))
            } else {
                out.fill(0.0);
                None
            };
            let fused_ok = matches!(
                backend_ref.try_moe_shared_and_experts(
                    shared_opt,
                    &gpu_pairs,
                    ui.ggml_type,
                    di.ggml_type,
                    exp_ffn,
                    latent_dim,
                    &latent_in,
                    &mut gpu_eo_buf,
                ),
                Some(Ok(()))
            );
            if !fused_ok {
                if sh_len > 0 {
                    let mut h_sh = vec![0.0f32; sh_len];
                    let sh_ui = self.gguf.tensors.get(&sh_up_name).ok_or_else(|| EngineError::MissingTensor(sh_up_name.clone()))?;
                    let sh_ub = self.gguf.tensor_bytes(&sh_up_name).ok_or_else(|| EngineError::MissingTensor(sh_up_name.clone()))?;
                    let sh_di = self.gguf.tensors.get(&sh_dn_name).ok_or_else(|| EngineError::MissingTensor(sh_dn_name.clone()))?;
                    let sh_db = self.gguf.tensor_bytes(&sh_dn_name).ok_or_else(|| EngineError::MissingTensor(sh_dn_name.clone()))?;
                    backend_ref.matvec(sh_ub, sh_ui.ggml_type, sh_len, dim, shexp_norm, &mut h_sh).map_err(|e| EngineError::Backend(e.to_string()))?;
                    relu2_inplace(&mut h_sh);
                    backend_ref.matvec(sh_db, sh_di.ggml_type, dim, sh_len, &h_sh, out).map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                if !gpu_slots.is_empty() {
                    let mut h_gpu = vec![0.0f32; exp_ffn];
                    for (gidx, &(_slot, eid)) in gpu_slots.iter().enumerate() {
                        let u_s = &ub[eid * us..(eid + 1) * us];
                        let d_s = &db[eid * ds..(eid + 1) * ds];
                        let eo = &mut gpu_eo_buf[gidx * latent_dim..(gidx + 1) * latent_dim];
                        let _ = backend_ref.matvec(u_s, ui.ggml_type, exp_ffn, latent_dim, &latent_in, &mut h_gpu);
                        relu2_inplace(&mut h_gpu);
                        let _ = backend_ref.matvec(d_s, di.ggml_type, latent_dim, exp_ffn, &h_gpu, eo);
                    }
                }
            }
                Ok(tg.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0))
            },
        );
        let gpu_ms = gpu_res?;
        for (gidx, &(slot, _)) in gpu_slots.iter().enumerate() {
            expert_buf[slot * latent_dim..(slot + 1) * latent_dim]
                .copy_from_slice(&gpu_eo_buf[gidx * latent_dim..(gidx + 1) * latent_dim]);
        }
        let t_m2 = if prof { Some(std::time::Instant::now()) } else { None };

        if self.moe_routed_lat.len() < latent_dim {
            self.moe_routed_lat.resize(latent_dim, 0.0);
        }
        if self.moe_routed_normed.len() < latent_dim {
            self.moe_routed_normed.resize(latent_dim, 0.0);
        }
        if self.moe_routed_out.len() < dim {
            self.moe_routed_out.resize(dim, 0.0);
        }
        let routed_lat = &mut self.moe_routed_lat[..latent_dim];
        routed_lat.fill(0.0);
        let expert_buf_ro = &self.moe_expert_buf[..eb_need];
        for (slot, &(_, w)) in weights.iter().enumerate() {
            let eo = &expert_buf_ro[slot * latent_dim..(slot + 1) * latent_dim];
            for i in 0..latent_dim {
                routed_lat[i] += w * eo[i];
            }
        }

        // 5. RMSNorm routed latent output and project back up (`latent_dim -> dim`).
        let routed_norm_w = &self.layer_f32[layer].routed_norm;
        let routed_normed = &mut self.moe_routed_normed[..latent_dim];
        self.backend
            .rmsnorm(routed_lat, routed_norm_w, rms_eps, routed_normed)?;
        let routed_out = &mut self.moe_routed_out[..dim];
        let li_up = self.gguf.tensors.get(&lat_up_name).ok_or_else(|| EngineError::MissingTensor(lat_up_name.clone()))?;
        let lb_up = self.gguf.tensor_bytes(&lat_up_name).ok_or_else(|| EngineError::MissingTensor(lat_up_name.clone()))?;
        self.backend
            .matvec(lb_up, li_up.ggml_type, dim, latent_dim, routed_normed, routed_out)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        for i in 0..dim {
            out[i] += routed_out[i];
        }
        if let (Some(t0), Some(t1), Some(tp), Some(ts), Some(t2)) = (t_m0, t_m1, t_m_pf, t_m_scope, t_m2) {
            let t_end = std::time::Instant::now();
            eprintln!(
                "  [moe L{layer:02} n_cpu={n_cpu_log} {:?}/{:?}] tot={:.2}ms route+ldn={:.2}ms pin={:.2}ms pf={:.2}ms cpu_exp={:.2}ms (up={:.2} q8={:.2} dn={:.2}) gpu_sh={:.2}ms lup={:.2}ms",
                ui.ggml_type,
                di.ggml_type,
                (t_end - t0).as_secs_f64() * 1000.0,
                (t1 - t0).as_secs_f64() * 1000.0,
                (tp - t1).as_secs_f64() * 1000.0,
                (ts - tp).as_secs_f64() * 1000.0,
                cpu_ms,
                cpu_up_ms,
                cpu_q8_ms,
                cpu_dn_ms,
                gpu_ms,
                (t_end - t2).as_secs_f64() * 1000.0,
            );
        }
        Ok(())
    }

    fn mark_expert_pinned(&mut self, layer: usize, eid: usize) {
        if !self.expert_pinned[layer][eid] {
            self.expert_pinned[layer][eid] = true;
            self.expert_pinned_list[layer].push(eid);
            self.exp_vram_pinned += 1;
        }
    }

    /// Pin a hot routed expert (`up`/`down` slices) into VRAM. If the budget is full, evict the
    /// coldest pinned expert (fewest lifetime hits, and never one active in this layer right now)
    /// when the candidate is clearly hotter (`>= victim + 2` hits). Returns true if now resident.
    #[allow(clippy::too_many_arguments)]
    fn try_pin_or_replace(
        &mut self,
        layer: usize,
        eid: usize,
        up_s: &[u8],
        dn_s: &[u8],
        us: usize,
        ds: usize,
        active_eids: &[usize],
    ) -> bool {
        if self.backend.remaining_vram_bytes() >= us + ds {
            if self.backend.cache_weight_if_fits(up_s) {
                if self.backend.cache_weight_if_fits(dn_s) {
                    self.mark_expert_pinned(layer, eid);
                    return true;
                }
                self.backend.free_weight(up_s);
            }
            return false;
        }
        let margin = swap_margin();
        if margin == 0 {
            return false;
        }
        let cand_hits = self.expert_hits[layer][eid];
        let n_layers = self.expert_pinned_list.len();
        let mut victim: Option<(u32, usize, usize)> = None;
        for vl in 0..n_layers {
            for &ve in &self.expert_pinned_list[vl] {
                if vl == layer && active_eids.contains(&ve) {
                    continue;
                }
                let h = self.expert_hits[vl][ve];
                if cand_hits >= h.saturating_add(margin) {
                    match victim {
                        Some((bh, _, _)) if bh <= h => {}
                        _ => victim = Some((h, vl, ve)),
                    }
                }
            }
        }
        let Some((_vh, vl, ve)) = victim else { return false; };
        let gguf = self.gguf;
        let up_name = format!("blk.{vl}.ffn_up_exps.weight");
        let dn_name = format!("blk.{vl}.ffn_down_exps.weight");
        let vn_exp = self.expert_pinned[vl].len().max(1);
        let (Some(vub), Some(vdb)) = (
            gguf.tensor_bytes(&up_name),
            gguf.tensor_bytes(&dn_name),
        ) else {
            return false;
        };
        let vus = vub.len() / vn_exp;
        let vds = vdb.len() / vn_exp;
        if ve * vus + vus > vub.len() || ve * vds + vds > vdb.len() {
            return false;
        }
        let vup = &vub[ve * vus..(ve + 1) * vus];
        let vdn = &vdb[ve * vds..(ve + 1) * vds];
        self.backend.free_weight(vup);
        self.backend.free_weight(vdn);
        self.expert_pinned[vl][ve] = false;
        if let Some(pos) = self.expert_pinned_list[vl].iter().position(|&e| e == ve) {
            self.expert_pinned_list[vl].swap_remove(pos);
        }
        self.exp_vram_pinned = self.exp_vram_pinned.saturating_sub(1);
        if self.backend.cache_weight_if_fits(up_s) {
            if self.backend.cache_weight_if_fits(dn_s) {
                self.mark_expert_pinned(layer, eid);
                self.exp_vram_swaps += 1;
                return true;
            }
            self.backend.free_weight(up_s);
        }
        false
    }

    fn load_embedding(&self, token_id: u32, dst: &mut [f32]) -> Result<(), EngineError> {
        let name = "token_embd.weight";
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let raw = self
            .gguf
            .tensor_bytes(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let row = token_id as usize;
        let (be, bb) = info.ggml_type.block_layout();
        let row_bytes = (self.config.dim as u64 / be as u64 * bb as u64) as usize;
        let slice = &raw[row * row_bytes..(row + 1) * row_bytes];
        airtier_backend::dequantize_row(info.ggml_type, slice, dst).map_err(map_dequant_err)?;
        Ok(())
    }

    fn backend_proj(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let raw = self
            .gguf
            .tensor_bytes(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        self.backend
            .matvec(raw, info.ggml_type, rows, cols, x, out)
            .map_err(|e| EngineError::Backend(e.to_string()))
    }
}

#[inline]
fn debug_nemo() -> bool {
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("AIRTIER_DEBUG_NEMO").is_some())
}

#[inline]
fn swap_margin() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    // 2 = optimal measured on RTX 3050 + Ryzen 7 5800H (+78% hit rate, +3.3% tok/s vs 0).
    *M.get_or_init(|| {
        std::env::var("AIRTIER_EXPERT_SWAP_MARGIN")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(2)
    })
}

#[inline]
fn pin_threshold() -> u32 {
    static T: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("AIRTIER_EXPERT_PIN_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(2)
    })
}

#[inline]
fn profile_nemo() -> bool {
    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROF.get_or_init(|| std::env::var_os("AIRTIER_PROFILE_NEMO").is_some())
}

#[inline]
fn relu2_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        let r = *x;
        if r <= 0.0 {
            *x = 0.0;
        } else if r <= 48.0 {
            // Padé [7/6] rational tanh(r / 16.0): < 1e-6 error on [0, 3.0], zero libm calls.
            let t = r * (1.0 / 16.0);
            let t2 = t * t;
            let num = t * (135_135.0 + t2 * (17_325.0 + t2 * (378.0 + t2)));
            let den = 135_135.0 + t2 * (62_370.0 + t2 * (3_150.0 + t2 * 28.0));
            let c = 16.0 * (num / den);
            *x = c * c;
        } else if r >= 96.0 {
            *x = 256.0;
        } else {
            let c = 16.0 * (r * (1.0 / 16.0)).tanh();
            *x = c * c;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn tensor_f32_or_uniform(gguf: &GgufFile, name: &str, len: usize) -> Vec<f32> {
    tensor_f32_from_gguf(gguf, name)
        .ok()
        .filter(|v| v.len() == len)
        .unwrap_or_else(|| vec![1.0f32 / len.max(1) as f32; len])
}

fn tensor_f32_or_eye(gguf: &GgufFile, name: &str, n: usize) -> Vec<f32> {
    tensor_f32_from_gguf(gguf, name)
        .ok()
        .filter(|v| v.len() == n * n)
        .unwrap_or_else(|| {
            let mut m = vec![0.0f32; n * n];
            for i in 0..n {
                m[i * n + i] = 1.0;
            }
            m
        })
}

fn hc_read_streams(streams: &[Vec<f32>], weights: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for (s, stream) in streams.iter().enumerate() {
        let w = weights.get(s).copied().unwrap_or(0.0);
        for i in 0..out.len() {
            out[i] += w * stream[i];
        }
    }
}

fn hc_mix_and_write(streams: &mut [Vec<f32>], mix: &[f32], write: &[f32], sub_out: &[f32]) {
    let n = streams.len();
    let dim = sub_out.len();
    // Common case n_hc == 3: avoid heap allocation per sublayer!
    if n == 3 {
        let w0 = write.first().copied().unwrap_or(0.0);
        let w1 = write.get(1).copied().unwrap_or(0.0);
        let w2 = write.get(2).copied().unwrap_or(0.0);
        let m00 = mix[0]; let m01 = mix[1]; let m02 = mix[2];
        let m10 = mix[3]; let m11 = mix[4]; let m12 = mix[5];
        let m20 = mix[6]; let m21 = mix[7]; let m22 = mix[8];
        let (s0_rest, s12) = streams.split_at_mut(1);
        let (s1_rest, s2_rest) = s12.split_at_mut(1);
        let s0 = &mut s0_rest[0];
        let s1 = &mut s1_rest[0];
        let s2 = &mut s2_rest[0];
        for d in 0..dim {
            let x0 = s0[d];
            let x1 = s1[d];
            let x2 = s2[d];
            let u = sub_out[d];
            s0[d] = m00 * x0 + m01 * x1 + m02 * x2 + w0 * u;
            s1[d] = m10 * x0 + m11 * x1 + m12 * x2 + w1 * u;
            s2[d] = m20 * x0 + m21 * x1 + m22 * x2 + w2 * u;
        }
        return;
    }
    let mut mixed = vec![vec![0.0f32; dim]; n];
    for i in 0..n {
        let w_add = write.get(i).copied().unwrap_or(0.0);
        for j in 0..n {
            let m = mix.get(i * n + j).copied().unwrap_or(if i == j { 1.0 } else { 0.0 });
            for d in 0..dim {
                mixed[i][d] += m * streams[j][d];
            }
        }
        for d in 0..dim {
            mixed[i][d] += w_add * sub_out[d];
        }
    }
    for i in 0..n {
        streams[i].copy_from_slice(&mixed[i]);
    }
}

/// Real Gated DeltaProduct (rank-3) SSM step for `NemoChonk` hybrid sequence layers.
#[allow(clippy::too_many_arguments)]
fn gdp_ssm_forward<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    nemo_cfg: &NemochonkConfig,
    layer: usize,
    x_norm: &[f32],
    x_out: &mut [f32],
    ssm_state: &mut [f32],
    conv_state: &mut [f32],
    lf: &NemoLayerF32,
    rms_norm_eps: f32,
) -> Result<(), EngineError> {
    let dim = nemo_cfg.dim;
    let n_heads = nemo_cfg.ssm_time_step_rank.max(1);
    let k_dim = nemo_cfg.ssm_state_size.max(128);
    let inner_dim = nemo_cfg.ssm_inner_size;
    let v_dim = (inner_dim / n_heads).max(1);
    let conv_k = nemo_cfg.ssm_conv_kernel.max(1);

    let q_len = gguf
        .tensors
        .get(&format!("blk.{layer}.attn_q.weight"))
        .map(|t| t.dims[1] as usize)
        .unwrap_or(n_heads * k_dim);
    let k_len = gguf
        .tensors
        .get(&format!("blk.{layer}.attn_k.weight"))
        .map(|t| t.dims[1] as usize)
        .unwrap_or(q_len);
    let v_len = gguf
        .tensors
        .get(&format!("blk.{layer}.attn_v.weight"))
        .map(|t| t.dims[1] as usize)
        .unwrap_or(inner_dim);
    let conv_ch = q_len + k_len + v_len;
    let order = (k_len / (n_heads * k_dim)).max(1);
    let beta_len = n_heads * order;

    // Fast path: fused CUDA GDP step keeps conv_state & ssm_state permanently in VRAM,
    // eliminating 2 host<->device syncs, 10k-channel CPU conv1d, and 24-head Rayon barrier.
    {
        let fetch = |suffix: &str| -> Option<(&[u8], GgmlType)> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn)?;
            let raw = gguf.tensor_bytes(&tn)?;
            Some((raw, info.ggml_type))
        };
        if let (
            Some(qw), Some(kw), Some(vw), Some(aw), Some(bw), Some(gw), Some(ow),
        ) = (
            fetch("attn_q.weight"),
            fetch("attn_k.weight"),
            fetch("attn_v.weight"),
            fetch("ssm_alpha.weight"),
            fetch("ssm_beta.weight"),
            fetch("attn_gate.weight"),
            fetch("attn_output.weight"),
        ) {
            let t_gpu = if profile_nemo() && layer == 0 {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Some(Ok(())) = backend.try_gdp_step(
                qw, kw, vw, aw, bw, gw, ow,
                &lf.ssm_conv_w, &lf.ssm_a, &lf.ssm_dt, &lf.ssm_norm,
                ssm_state, conv_state, x_norm, x_out,
                n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_norm_eps,
            ) {
                if let Some(t) = t_gpu {
                    eprintln!("  [gdp L00 GPU-fused] total={:.2}ms", t.elapsed().as_secs_f64() * 1000.0);
                }
                return Ok(());
            }
        }
    }

    // CPU fallback: ensure host slices reflect any dirty device state before computing on them.
    let _ = backend.sync_gdp_state_to_host(ssm_state, conv_state);
    let mut qkv = vec![0.0f32; conv_ch];
    let mut alpha_raw = vec![0.0f32; n_heads];
    let mut beta_raw = vec![0.0f32; beta_len];
    let mut gate = vec![0.0f32; inner_dim];
    let t_gdp = std::time::Instant::now();
    // Batch ALL 6 projections sharing `x_norm` into ONE H2D + ONE D2H + ONE stream sync!
    {
        let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            Ok((raw, info.ggml_type))
        };
        let (qb, qt) = fetch("attn_q.weight")?;
        let (kb, kt) = fetch("attn_k.weight")?;
        let (vb, vt) = fetch("attn_v.weight")?;
        let (ab, at) = fetch("ssm_alpha.weight")?;
        let (bb, bt) = fetch("ssm_beta.weight")?;
        let (gb, gt) = fetch("attn_gate.weight")?;
        let (q_slice, kv_slice) = qkv.split_at_mut(q_len);
        let (k_slice, v_slice) = kv_slice.split_at_mut(k_len);
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 6] = [
            (qb, qt, q_len, q_slice),
            (kb, kt, k_len, k_slice),
            (vb, vt, v_len, v_slice),
            (ab, at, n_heads, &mut alpha_raw),
            (bb, bt, beta_len, &mut beta_raw),
            (gb, gt, inner_dim, &mut gate),
        ];
        backend
            .matvec_batch_same_x(x_norm, &mut ops)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
    }
    let t_conv = std::time::Instant::now();

    // Causal depthwise conv1d + SiLU over concatenated [q, k, v] (uses cached F32 weights).
    let mut qkv_conv = vec![0.0f32; conv_ch];
    let conv_w = &lf.ssm_conv_w;
    let hist_len = conv_k.saturating_sub(1);
    if hist_len > 0 && conv_state.len() == hist_len * conv_ch {
        for c in 0..conv_ch {
            let w_off = c * conv_k;
            let mut acc = 0.0f32;
            for t in 0..hist_len {
                acc += conv_w[w_off + t] * conv_state[t * conv_ch + c];
            }
            acc += conv_w[w_off + hist_len] * qkv[c];
            qkv_conv[c] = silu(acc);
        }
        // Shift history buffer left by 1 step and append raw qkv.
        for t in 0..hist_len - 1 {
            conv_state.copy_within((t + 1) * conv_ch..(t + 2) * conv_ch, t * conv_ch);
        }
        conv_state[(hist_len - 1) * conv_ch..].copy_from_slice(&qkv);
    } else {
        for c in 0..conv_ch {
            qkv_conv[c] = silu(qkv[c]);
        }
    }

    let ssm_a = &lf.ssm_a;
    let ssm_dt = &lf.ssm_dt;

    let q_all = &qkv_conv[0..q_len];
    let k_all = &qkv_conv[q_len..q_len + k_len];
    let v_all = &qkv_conv[q_len + k_len..conv_ch];
    let q_scale = 1.0f32 / (k_dim as f32).sqrt();

    let mut y = vec![0.0f32; inner_dim];
    let t_state = std::time::Instant::now();
    {
        use rayon::prelude::*;
        let head_state_len = k_dim * v_dim;
        y.par_chunks_mut(v_dim)
            .zip(ssm_state.par_chunks_mut(head_state_len))
            .enumerate()
            .for_each(|(h, (yh, state))| {
                // Decay gate g_h = exp(A_h * softplus(alpha_h + dt_bias_h))
                let sp = (alpha_raw[h] + ssm_dt[h]).max(-20.0);
                let softplus = if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() };
                let g = (ssm_a[h] * softplus).exp().clamp(0.0, 1.0);

                // Rank-`order` Gated DeltaProduct Householder updates (householder-major layout).
                // Stack buffer (zero heap alloc/head!) + fuse `state *= g` into `j == 0` pass
                // to eliminate a full read+write sweep over ~49 MiB of SSM state per token!
                let mut sk_stack = [0.0f32; 256];
                let mut sk_heap: Vec<f32> = Vec::new();
                let sk: &mut [f32] = if v_dim <= 256 {
                    &mut sk_stack[..v_dim]
                } else {
                    sk_heap.resize(v_dim, 0.0);
                    &mut sk_heap[..v_dim]
                };
                let mut decayed = false;
                for j in 0..order {
                    let k_off = (j * n_heads + h) * k_dim;
                    let v_off = (j * n_heads + h) * v_dim;
                    if k_off + k_dim > k_all.len() || v_off + v_dim > v_all.len() {
                        continue;
                    }
                    let kj = &k_all[k_off..k_off + k_dim];
                    let vj = &v_all[v_off..v_off + v_dim];
                    let k_norm = kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                    let inv_k = 1.0 / k_norm;
                    let beta = 1.0 / (1.0 + (-beta_raw[j * n_heads + h]).exp());

                    // sk = S^T k_hat (contiguous over v_dim!), fusing `*sv *= g` on the first pass.
                    sk.fill(0.0);
                    if !decayed {
                        decayed = true;
                        for ki in 0..k_dim {
                            let k_val = kj[ki] * inv_k;
                            let s_row = &mut state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim {
                                let sv = s_row[vi] * g;
                                s_row[vi] = sv;
                                sk[vi] += sv * k_val;
                            }
                        }
                    } else {
                        for ki in 0..k_dim {
                            let k_val = kj[ki] * inv_k;
                            let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim {
                                sk[vi] += s_row[vi] * k_val;
                            }
                        }
                    }
                    for vi in 0..v_dim {
                        sk[vi] = beta * (vj[vi] - sk[vi]);
                    }
                    // S += k_hat * (beta * (v - S^T k_hat))^T (contiguous over v_dim!)
                    for ki in 0..k_dim {
                        let k_val = kj[ki] * inv_k;
                        let s_row = &mut state[ki * v_dim..(ki + 1) * v_dim];
                        for vi in 0..v_dim {
                            s_row[vi] += k_val * sk[vi];
                        }
                    }
                }
                if !decayed {
                    for sv in state.iter_mut() {
                        *sv *= g;
                    }
                }

                // Readout y_h = S^T q_hat (contiguous over v_dim!)
                let q_off = h * k_dim;
                if q_off + k_dim <= q_all.len() {
                    let qh = &q_all[q_off..q_off + k_dim];
                    let q_norm = qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                    let qs = q_scale / q_norm;
                    yh.fill(0.0);
                    for ki in 0..k_dim {
                        let q_val = qh[ki] * qs;
                        let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                        for vi in 0..v_dim {
                            yh[vi] += s_row[vi] * q_val;
                        }
                    }
                }
            });
    }
    // CPU fallback mutated host state; push it back into any device-resident copy.
    let _ = backend.sync_gdp_state_from_host(ssm_state, conv_state);

    let t_out = std::time::Instant::now();
    // RMSNormGated(norm_before_gate=False, group_size = inner_dim / n_heads = 64, eps = 1e-6).
    let ssm_norm = &lf.ssm_norm;
    for i in 0..inner_dim {
        y[i] *= silu(gate[i]);
    }
    let mut y_norm = vec![0.0f32; inner_dim];
    let group_size = (inner_dim / n_heads).max(1);
    for g in 0..n_heads {
        let s = g * group_size;
        let e = (s + group_size).min(inner_dim);
        backend.rmsnorm(&y[s..e], &ssm_norm[s..e], rms_norm_eps, &mut y_norm[s..e])?;
    }
    let out_name = format!("blk.{layer}.attn_output.weight");
    let oi = gguf
        .tensors
        .get(&out_name)
        .ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let ob = gguf
        .tensor_bytes(&out_name)
        .ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let res = backend
        .matvec(ob, oi.ggml_type, dim, inner_dim, &y_norm, x_out)
        .map_err(|e| EngineError::Backend(e.to_string()));
    if profile_nemo() && layer == 0 {
        eprintln!(
            "  [gdp L00] qkv={:.2}ms conv+ab={:.2}ms state={:.2}ms gate+out={:.2}ms",
            (t_conv - t_gdp).as_secs_f64() * 1000.0,
            (t_state - t_conv).as_secs_f64() * 1000.0,
            (t_out - t_state).as_secs_f64() * 1000.0,
            t_out.elapsed().as_secs_f64() * 1000.0,
        );
    }
    res
}

const MQA_HEADS: usize = 16;
const MQA_HEAD_DIM: usize = 256;

#[inline]
fn attn_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot256_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= MQA_HEAD_DIM {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                acc1,
            );
            i += 16;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let mut s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy256_avx2(dst: &mut [f32], w: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let vw = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 8 <= MQA_HEAD_DIM {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, s, d));
            i += 8;
        }
    }
}

#[inline]
fn dot256_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..MQA_HEAD_DIM {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn axpy256_scalar(dst: &mut [f32], w: f32, src: &[f32]) {
    for i in 0..MQA_HEAD_DIM {
        dst[i] += w * src[i];
    }
}

/// Exact full NoPE MQA attention for one query over `seq_len` cached K/V positions in RAM.
///
/// Each cached K/V vector is decoded ONCE (the old path decoded K and V once per head = 16x
/// redundant work), positions are parallelized across CPU threads, and the 256-wide dot / axpy
/// loops use AVX2+FMA when available. Cost is linear in `seq_len` instead of 16x linear.
fn mqa_attention_impl(
    kv_cache: &PagedKvCache,
    block_table: &[usize],
    kv_layer: usize,
    q: &[f32],
    seq_len: usize,
    attn_out: &mut [f32],
) -> Result<(), EngineError> {
    use rayon::prelude::*;
    attn_out.fill(0.0);
    if seq_len == 0 {
        return Ok(());
    }
    let scale = 1.0f32 / (MQA_HEAD_DIM as f32).sqrt();
    let threads = rayon::current_num_threads().max(1);
    let chunk = ((seq_len + threads * 2 - 1) / (threads * 2)).max(256);
    let n_chunks = (seq_len + chunk - 1) / chunk;

    // Pass 1: decode each K once and score all 16 heads for a chunk of positions.
    let score_parts: Vec<Vec<f32>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| -> Result<Vec<f32>, EngineError> {
            let t0 = c * chunk;
            let t1 = (t0 + chunk).min(seq_len);
            let len = t1 - t0;
            let mut local = vec![0.0f32; MQA_HEADS * len];
            let mut k_buf = vec![0.0f32; MQA_HEAD_DIM];
            let avx2 = attn_has_avx2_fma();
            for (i, t) in (t0..t1).enumerate() {
                kv_cache.read_k(block_table, kv_layer, t, &mut k_buf)?;
                for h in 0..MQA_HEADS {
                    let qh = &q[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                    let dot = if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            unsafe { dot256_avx2(qh, &k_buf) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            dot256_scalar(qh, &k_buf)
                        }
                    } else {
                        dot256_scalar(qh, &k_buf)
                    };
                    local[h * len + i] = dot * scale;
                }
            }
            Ok(local)
        })
        .collect::<Result<Vec<_>, EngineError>>()?;

    let mut scores: Vec<Vec<f32>> = vec![vec![0.0f32; seq_len]; MQA_HEADS];
    for (c, local) in score_parts.iter().enumerate() {
        let t0 = c * chunk;
        let t1 = (t0 + chunk).min(seq_len);
        let len = t1 - t0;
        for h in 0..MQA_HEADS {
            scores[h][t0..t1].copy_from_slice(&local[h * len..(h + 1) * len]);
        }
    }
    scores.par_iter_mut().for_each(|s| {
        let mut m = f32::NEG_INFINITY;
        for &v in s.iter() {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0.0f32;
        for v in s.iter_mut() {
            let e = (*v - m).exp();
            *v = e;
            sum += e;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in s.iter_mut() {
                *v *= inv;
            }
        }
    });

    // Pass 2: decode each V once and accumulate into all 16 heads (chunked reduction).
    let acc_parts: Vec<Vec<f32>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| -> Result<Vec<f32>, EngineError> {
            let t0 = c * chunk;
            let t1 = (t0 + chunk).min(seq_len);
            let mut acc = vec![0.0f32; MQA_HEADS * MQA_HEAD_DIM];
            let mut v_buf = vec![0.0f32; MQA_HEAD_DIM];
            let avx2 = attn_has_avx2_fma();
            for t in t0..t1 {
                let mut any = false;
                for h in 0..MQA_HEADS {
                    if scores[h][t] > 1e-7 {
                        any = true;
                        break;
                    }
                }
                if !any {
                    continue;
                }
                kv_cache.read_v(block_table, kv_layer, t, &mut v_buf)?;
                for h in 0..MQA_HEADS {
                    let w = scores[h][t];
                    if w > 1e-7 {
                        let oh = &mut acc[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                        if avx2 {
                            #[cfg(target_arch = "x86_64")]
                            {
                                unsafe { axpy256_avx2(oh, w, &v_buf) }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                axpy256_scalar(oh, w, &v_buf);
                            }
                        } else {
                            axpy256_scalar(oh, w, &v_buf);
                        }
                    }
                }
            }
            Ok(acc)
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    for acc in &acc_parts {
        for i in 0..attn_out.len() {
            attn_out[i] += acc[i];
        }
    }
    Ok(())
}

/// Real MQA attention (`16 Q heads : 1 KV head`, `head_dim = 256`) using the paged RAM KV cache.
#[allow(clippy::too_many_arguments)]
fn nemo_mqa_attention<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    config: &ModelConfig,
    kv_cache: &mut PagedKvCache,
    layer: usize,
    kv_layer: usize,
    block_table: &mut Vec<usize>,
    pos: usize,
    x_norm: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let dim = config.dim;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let q_dim = n_heads * head_dim; // 4096
    let kv_dim = head_dim; // 256 (1 KV head)

    let proj = |suffix: &str, rows: usize, cols: usize, inp: &[f32], dst: &mut [f32]| -> Result<(), EngineError> {
        let tn = format!("blk.{layer}.{suffix}");
        let info = gguf
            .tensors
            .get(&tn)
            .ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        let raw = gguf
            .tensor_bytes(&tn)
            .ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        backend
            .matvec(raw, info.ggml_type, rows, cols, inp, dst)
            .map_err(|e| EngineError::Backend(e.to_string()))
    };

    let mut q = vec![0.0f32; q_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    {
        let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            Ok((raw, info.ggml_type))
        };
        let (qb, qt) = fetch("attn_q.weight")?;
        let (kb, kt) = fetch("attn_k.weight")?;
        let (vb, vt) = fetch("attn_v.weight")?;
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 3] = [
            (qb, qt, q_dim, &mut q),
            (kb, kt, kv_dim, &mut k),
            (vb, vt, kv_dim, &mut v),
        ];
        backend
            .matvec_batch_same_x(x_norm, &mut ops)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
    }

    // NoPE: position information only enters NemoChonk through the GDP mixers.
    kv_cache.write_kv(block_table, kv_layer, pos, &k, &v)?;

    let seq_len = pos + 1;
    let mut attn_out = vec![0.0f32; q_dim];
    mqa_attention_impl(kv_cache, block_table, kv_layer, &q, seq_len, &mut attn_out)?;

    proj("attn_output.weight", dim, q_dim, &attn_out, out)
}

/// Batched Gated DeltaProduct SSM: reads all 6 projection weights + `attn_output` ONCE for `nb` tokens,
/// runs the fast causal conv1d + Householder state update sequentially, and optionally snapshots
/// per-token state for zero-replay speculative rollback.
#[allow(clippy::too_many_arguments)]
fn gdp_ssm_forward_batch<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    nemo_cfg: &NemochonkConfig,
    layer: usize,
    x_norms: &[Vec<f32>],
    x_outs: &mut [Vec<f32>],
    ssm_state: &mut [f32],
    conv_state: &mut [f32],
    lf: &NemoLayerF32,
    rms_norm_eps: f32,
    mut step_snaps: Option<&mut [EngineSnapshot]>,
) -> Result<(), EngineError> {
    let nb = x_norms.len();
    let dim = nemo_cfg.dim;
    let n_heads = nemo_cfg.ssm_time_step_rank.max(1);
    let k_dim = nemo_cfg.ssm_state_size.max(128);
    let inner_dim = nemo_cfg.ssm_inner_size;
    let v_dim = (inner_dim / n_heads).max(1);
    let conv_k = nemo_cfg.ssm_conv_kernel.max(1);
    let q_len = gguf.tensors.get(&format!("blk.{layer}.attn_q.weight")).map(|t| t.dims[1] as usize).unwrap_or(n_heads * k_dim);
    let k_len = gguf.tensors.get(&format!("blk.{layer}.attn_k.weight")).map(|t| t.dims[1] as usize).unwrap_or(q_len);
    let v_len = gguf.tensors.get(&format!("blk.{layer}.attn_v.weight")).map(|t| t.dims[1] as usize).unwrap_or(inner_dim);
    let conv_ch = q_len + k_len + v_len;
    let order = (k_len / (n_heads * k_dim)).max(1);
    let beta_len = n_heads * order;

    // Fast path: run the entire batched GDP step on GPU with device-resident state.
    // When `step_snaps` is provided (speculative verify), async D2H copies capture each token's
    // post-step `ssm_state` / `conv_state` into the host snapshot buffers with zero extra VRAM.
    if nb >= 1 && nb <= 16 {
        let fetch = |suffix: &str| -> Option<(&[u8], GgmlType)> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn)?;
            let raw = gguf.tensor_bytes(&tn)?;
            Some((raw, info.ggml_type))
        };
        if let (Some(qw), Some(kw), Some(vw), Some(aw), Some(bw), Some(gw), Some(ow)) = (
            fetch("attn_q.weight"),
            fetch("attn_k.weight"),
            fetch("attn_v.weight"),
            fetch("ssm_alpha.weight"),
            fetch("ssm_beta.weight"),
            fetch("attn_gate.weight"),
            fetch("attn_output.weight"),
        ) {
            let mut xs_flat = Vec::with_capacity(nb * dim);
            for xv in x_norms {
                xs_flat.extend_from_slice(xv);
            }
            let mut outs_flat = vec![0.0f32; nb * dim];
            let gpu_res = if let Some(snaps) = step_snaps.as_deref_mut() {
                for snap in snaps.iter_mut().take(nb) {
                    if snap.ssm_states[layer].len() != ssm_state.len() {
                        snap.ssm_states[layer].resize(ssm_state.len(), 0.0);
                    }
                    if snap.conv_states[layer].len() != conv_state.len() {
                        snap.conv_states[layer].resize(conv_state.len(), 0.0);
                    }
                }
                let mut ssm_slices: Vec<&mut [f32]> = Vec::with_capacity(nb);
                let mut conv_slices: Vec<&mut [f32]> = Vec::with_capacity(nb);
                for snap in snaps.iter_mut().take(nb) {
                    ssm_slices.push(snap.ssm_states[layer].as_mut_slice());
                    conv_slices.push(snap.conv_states[layer].as_mut_slice());
                }
                backend.try_gdp_batch_with_snaps(
                    qw, kw, vw, aw, bw, gw, ow,
                    &lf.ssm_conv_w, &lf.ssm_a, &lf.ssm_dt, &lf.ssm_norm,
                    ssm_state, conv_state, &xs_flat, &mut outs_flat,
                    nb, n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_norm_eps,
                    &mut ssm_slices, &mut conv_slices,
                )
            } else {
                backend.try_gdp_batch(
                    qw, kw, vw, aw, bw, gw, ow,
                    &lf.ssm_conv_w, &lf.ssm_a, &lf.ssm_dt, &lf.ssm_norm,
                    ssm_state, conv_state, &xs_flat, &mut outs_flat,
                    nb, n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_norm_eps,
                )
            };
            if let Some(Ok(())) = gpu_res {
                for b in 0..nb {
                    x_outs[b].copy_from_slice(&outs_flat[b * dim..(b + 1) * dim]);
                }
                return Ok(());
            }
        }
    }

    // Host fallback: ensure host slices reflect any dirty device state before computing on them.
    let _ = backend.sync_gdp_state_to_host(ssm_state, conv_state);

    let mut q_flat = vec![0.0f32; nb * q_len];
    let mut k_flat = vec![0.0f32; nb * k_len];
    let mut v_flat = vec![0.0f32; nb * v_len];
    let mut alpha_flat = vec![0.0f32; nb * n_heads];
    let mut beta_flat = vec![0.0f32; nb * beta_len];
    let mut gate_flat = vec![0.0f32; nb * inner_dim];
    {
        let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            Ok((raw, info.ggml_type))
        };
        let (qb, qt) = fetch("attn_q.weight")?;
        let (kb, kt) = fetch("attn_k.weight")?;
        let (vb, vt) = fetch("attn_v.weight")?;
        let (ab, at) = fetch("ssm_alpha.weight")?;
        let (bb, bt) = fetch("ssm_beta.weight")?;
        let (gb, gt) = fetch("attn_gate.weight")?;
        let xs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 6] = [
            (qb, qt, q_len, &mut q_flat),
            (kb, kt, k_len, &mut k_flat),
            (vb, vt, v_len, &mut v_flat),
            (ab, at, n_heads, &mut alpha_flat),
            (bb, bt, beta_len, &mut beta_flat),
            (gb, gt, inner_dim, &mut gate_flat),
        ];
        backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }

    let conv_w = &lf.ssm_conv_w;
    let ssm_a = &lf.ssm_a;
    let ssm_dt = &lf.ssm_dt;
    let ssm_norm = &lf.ssm_norm;
    let hist_len = conv_k.saturating_sub(1);
    let q_scale = 1.0f32 / (k_dim as f32).sqrt();
    let group_size = (inner_dim / n_heads).max(1);
    let mut y_norms: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; inner_dim]).collect();

    for b in 0..nb {
        let mut qkv = vec![0.0f32; conv_ch];
        qkv[..q_len].copy_from_slice(&q_flat[b * q_len..(b + 1) * q_len]);
        qkv[q_len..q_len + k_len].copy_from_slice(&k_flat[b * k_len..(b + 1) * k_len]);
        qkv[q_len + k_len..].copy_from_slice(&v_flat[b * v_len..(b + 1) * v_len]);
        let alpha_raw = &alpha_flat[b * n_heads..(b + 1) * n_heads];
        let beta_raw = &beta_flat[b * beta_len..(b + 1) * beta_len];
        let gate = &gate_flat[b * inner_dim..(b + 1) * inner_dim];

        let mut qkv_conv = vec![0.0f32; conv_ch];
        if hist_len > 0 && conv_state.len() == hist_len * conv_ch {
            for c in 0..conv_ch {
                let w_off = c * conv_k;
                let mut acc = 0.0f32;
                for t in 0..hist_len {
                    acc += conv_w[w_off + t] * conv_state[t * conv_ch + c];
                }
                acc += conv_w[w_off + hist_len] * qkv[c];
                qkv_conv[c] = silu(acc);
            }
            for t in 0..hist_len - 1 {
                conv_state.copy_within((t + 1) * conv_ch..(t + 2) * conv_ch, t * conv_ch);
            }
            conv_state[(hist_len - 1) * conv_ch..].copy_from_slice(&qkv);
        } else {
            for c in 0..conv_ch {
                qkv_conv[c] = silu(qkv[c]);
            }
        }

        let q_all = &qkv_conv[0..q_len];
        let k_all = &qkv_conv[q_len..q_len + k_len];
        let v_all = &qkv_conv[q_len + k_len..conv_ch];
        let mut y = vec![0.0f32; inner_dim];
        {
            use rayon::prelude::*;
            let head_state_len = k_dim * v_dim;
            y.par_chunks_mut(v_dim)
                .zip(ssm_state.par_chunks_mut(head_state_len))
                .enumerate()
                .for_each(|(h, (yh, state))| {
                    let sp = (alpha_raw[h] + ssm_dt[h]).max(-20.0);
                    let softplus = if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() };
                    let g = (ssm_a[h] * softplus).exp().clamp(0.0, 1.0);
                    for sv in state.iter_mut() { *sv *= g; }
                    let mut sk = vec![0.0f32; v_dim];
                    for j in 0..order {
                        let k_off = (j * n_heads + h) * k_dim;
                        let v_off = (j * n_heads + h) * v_dim;
                        if k_off + k_dim > k_all.len() || v_off + v_dim > v_all.len() { continue; }
                        let kj = &k_all[k_off..k_off + k_dim];
                        let vj = &v_all[v_off..v_off + v_dim];
                        let k_norm = kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                        let inv_k = 1.0 / k_norm;
                        let beta = 1.0 / (1.0 + (-beta_raw[j * n_heads + h]).exp());
                        sk.fill(0.0);
                        for ki in 0..k_dim {
                            let kv = kj[ki] * inv_k;
                            let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim { sk[vi] += s_row[vi] * kv; }
                        }
                        for vi in 0..v_dim { sk[vi] = beta * (vj[vi] - sk[vi]); }
                        for ki in 0..k_dim {
                            let kv = kj[ki] * inv_k;
                            let s_row = &mut state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim { s_row[vi] += kv * sk[vi]; }
                        }
                    }
                    let q_off = h * k_dim;
                    if q_off + k_dim <= q_all.len() {
                        let qh = &q_all[q_off..q_off + k_dim];
                        let q_norm = qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                        let qs = q_scale / q_norm;
                        yh.fill(0.0);
                        for ki in 0..k_dim {
                            let qv = qh[ki] * qs;
                            let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim { yh[vi] += s_row[vi] * qv; }
                        }
                    }
                });
        }
        if let Some(snaps) = step_snaps.as_deref_mut() {
            if snaps[b].ssm_states[layer].len() == ssm_state.len() {
                snaps[b].ssm_states[layer].copy_from_slice(ssm_state);
            } else {
                snaps[b].ssm_states[layer] = ssm_state.to_vec();
            }
            if snaps[b].conv_states[layer].len() == conv_state.len() {
                snaps[b].conv_states[layer].copy_from_slice(conv_state);
            } else {
                snaps[b].conv_states[layer] = conv_state.to_vec();
            }
        }
        for i in 0..inner_dim { y[i] *= silu(gate[i]); }
        for g in 0..n_heads {
            let s = g * group_size;
            let e = (s + group_size).min(inner_dim);
            backend.rmsnorm(&y[s..e], &ssm_norm[s..e], rms_norm_eps, &mut y_norms[b][s..e])?;
        }
    }

    let out_name = format!("blk.{layer}.attn_output.weight");
    let oi = gguf.tensors.get(&out_name).ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let ob = gguf.tensor_bytes(&out_name).ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let mut out_flat = vec![0.0f32; nb * dim];
    {
        let ys: Vec<&[f32]> = y_norms.iter().map(|v| v.as_slice()).collect();
        let mut ops = [(ob, oi.ggml_type, dim, out_flat.as_mut_slice())];
        backend.matvec_batch_same_xs(&ys, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }
    for b in 0..nb {
        x_outs[b].copy_from_slice(&out_flat[b * dim..(b + 1) * dim]);
    }
    // Host fallback mutated ssm_state/conv_state; push updated state to any device copy.
    let _ = backend.sync_gdp_state_from_host(ssm_state, conv_state);
    Ok(())
}

/// Batched NoPE MQA attention reading Q/K/V/O weights ONCE across `nb` tokens.
#[allow(clippy::too_many_arguments)]
fn nemo_mqa_attention_batch<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    config: &ModelConfig,
    kv_cache: &mut PagedKvCache,
    layer: usize,
    kv_layer: usize,
    block_table: &mut Vec<usize>,
    start_pos: usize,
    x_norms: &[Vec<f32>],
    outs: &mut [Vec<f32>],
) -> Result<(), EngineError> {
    let nb = x_norms.len();
    let dim = config.dim;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = head_dim;
    let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
        let tn = format!("blk.{layer}.{suffix}");
        let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        Ok((raw, info.ggml_type))
    };
    let (qb, qt) = fetch("attn_q.weight")?;
    let (kb, kt) = fetch("attn_k.weight")?;
    let (vb, vt) = fetch("attn_v.weight")?;
    let mut q_flat = vec![0.0f32; nb * q_dim];
    let mut k_flat = vec![0.0f32; nb * kv_dim];
    let mut v_flat = vec![0.0f32; nb * kv_dim];
    {
        let xs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 3] = [
            (qb, qt, q_dim, &mut q_flat),
            (kb, kt, kv_dim, &mut k_flat),
            (vb, vt, kv_dim, &mut v_flat),
        ];
        backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }

    let mut attn_outs: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; q_dim]).collect();
    for b in 0..nb {
        let pos = start_pos + b;
        kv_cache.write_kv(
            block_table,
            kv_layer,
            pos,
            &k_flat[b * kv_dim..(b + 1) * kv_dim],
            &v_flat[b * kv_dim..(b + 1) * kv_dim],
        )?;
        let q = &q_flat[b * q_dim..(b + 1) * q_dim];
        mqa_attention_impl(
            kv_cache,
            block_table,
            kv_layer,
            q,
            pos + 1,
            &mut attn_outs[b],
        )?;
    }
    let (ob, ot) = fetch("attn_output.weight")?;
    let mut out_flat = vec![0.0f32; nb * dim];
    {
        let a_refs: Vec<&[f32]> = attn_outs.iter().map(|v| v.as_slice()).collect();
        let mut ops = [(ob, ot, dim, out_flat.as_mut_slice())];
        backend.matvec_batch_same_xs(&a_refs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }
    for b in 0..nb {
        outs[b].copy_from_slice(&out_flat[b * dim..(b + 1) * dim]);
    }
    Ok(())
}

impl<'a, B: ComputeBackend> ComputeBackend for NemochonkEngine<'a, B> {
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), BackendError> {
        self.backend.rmsnorm(x, weight, eps, out)
    }
    fn rope(&self, qk: &mut [f32], head_dim: usize, pos: usize, theta_base: f32) {
        self.backend.rope(qk, head_dim, pos, theta_base)
    }
    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        self.backend.swiglu(gate, up, out)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.backend.softmax(x)
    }
    fn matvec(
        &self,
        weight: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.backend.matvec(weight, weight_type, rows, cols, x, out)
    }
    fn try_matvec_resident(
        &self,
        _layer: &str,
        _tensor_name: &str,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }
    fn upload_layer(&self, _layer: &str, _tensors: &[(String, &[u8], GgmlType)]) -> bool {
        false
    }
    fn layer_resident(&self, _layer: &str) -> bool {
        false
    }
    fn evict_layer(&self, _layer: &str) {}
    fn fused_layer_forward_dev(
        &self,
        _layer: usize,
        _pos: usize,
        _seq_len: usize,
        _x_in_out: &mut [f32],
        _attn_out: &[f32],
        _dim: usize,
        _q_dim: usize,
        _kv_dim: usize,
        _ffn_dim: usize,
        _head_dim: usize,
        _n_heads: usize,
        _n_kv_heads: usize,
        _theta_base: f32,
        _rms_norm_eps: f32,
        _post_norm_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        None
    }
    fn mamba2_conv1d_step(
        &self,
        weight: &[f32],
        x: &[f32],
        conv_state: &mut [f32],
        x_conv: &mut [f32],
        conv_kernel: usize,
    ) -> Result<(), BackendError> {
        self.backend.mamba2_conv1d_step(weight, x, conv_state, x_conv, conv_kernel)
    }
    #[allow(non_snake_case)]
    fn mamba2_ssm_step(
        &self,
        _A: &[f32],
        _D: &[f32],
        _C: &[f32],
        _dt: &[f32],
        _B: &[f32],
        _x_conv: &[f32],
        _h: &mut [f32],
        _z: Option<&[f32]>,
        _out: &mut [f32],
        _state_size: usize,
        _n_groups: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::CudaUnavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_sampler_picks_argmax() {
        let mut state = 1u64;
        let tok = sample_token(&[-1.0, 0.5, 3.2, 1.1], SamplingParams::default(), &mut state);
        assert_eq!(tok, 2);
    }

    #[test]
    fn top_p_sampler_is_deterministic_for_seed() {
        let logits = [0.2f32, 1.0, 1.5, 0.8];
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            seed: 12345,
        };
        let mut s1 = params.seed;
        let mut s2 = params.seed;
        assert_eq!(
            sample_token(&logits, params, &mut s1),
            sample_token(&logits, params, &mut s2)
        );
    }

    #[test]
    fn fused_resident_path_returns_none_for_cpu() {
        use airtier_backend::CpuBackend;

        let backend = CpuBackend::new();
        let mut x = vec![1.0f32; 16];
        let attn_out = vec![0.0f32; 16];
        let result = backend.fused_layer_forward_dev(
            0, 0, 1, &mut x, &attn_out, 16, 16, 16, 16, 8, 2, 2,
            10_000.0, 1e-5, 1e-8,
        );
        assert!(result.is_none(), "CPU fused path should return None");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fused_resident_path_returns_none_when_no_resident_layers() {
        use airtier_backend::cuda::CudaBackend;

        // CUDA backend with no resident layers: fused path should return None.
        if let Ok(backend) = CudaBackend::new(1024 * 1024 * 1024) {
            let mut x = vec![1.0f32; 16];
            let attn_out = vec![0.0f32; 16];
            let result = backend.fused_layer_forward_dev(
                0, 0, 1, &mut x, &attn_out, 16, 16, 16, 16, 8, 2, 2,
                10_000.0, 1e-5, 1e-8,
            );
            assert!(
                result.is_none() || result.map(|r| r.is_ok()).unwrap_or(false),
                "CUDA fused path with no resident layers should return None or Ok"
            );
        }
    }

    #[test]
    #[ignore]
    fn attention_long_context_microbench() {
        let len = 262_144usize;
        let layers = 8usize;
        let dim = 256usize;
        let mut cache = PagedKvCache::new(layers, dim, len, 256, KvPrecision::Q8_0);
        let mut block_table: Vec<usize> = Vec::new();
        let k = vec![0.01f32; dim];
        let v = vec![0.02f32; dim];
        for t in 0..len {
            cache.write_kv(&mut block_table, 0, t, &k, &v).unwrap();
        }
        let q = vec![0.03f32; MQA_HEADS * dim];
        let mut out = vec![0.0f32; MQA_HEADS * dim];
        for &ctx in &[4096usize, 32768, 65536, 131072, 262144] {
            let seq_len = ctx.min(len);
            mqa_attention_impl(&cache, &block_table, 0, &q, seq_len, &mut out).unwrap();
            let t0 = std::time::Instant::now();
            let reps = if seq_len >= 65536 { 2 } else { 4 };
            for _ in 0..reps {
                mqa_attention_impl(&cache, &block_table, 0, &q, seq_len, &mut out).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            eprintln!(
                "attn layer0 ctx={} : {:.2} ms  (x8 layers ~ {:.1} ms)",
                seq_len,
                ms,
                ms * 8.0
            );
        }
    }
}

// Free helper function (not associated with any impl block).
fn tensor_f32_from_gguf(
    gguf: &GgufFile,
    name: &str,
) -> Result<Vec<f32>, EngineError> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let raw = gguf
        .tensor_bytes(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let (block_elems, block_bytes) = info.ggml_type.block_layout();
    let num_blocks = raw.len() / block_bytes as usize;
    let mut out = vec![0.0f32; num_blocks * block_elems as usize];
    airtier_backend::dequantize_row(info.ggml_type, &raw, &mut out).map_err(map_dequant_err)?;
    Ok(out)
}

/// Map a backend dequantization error to the engine's error type, preserving the
/// `UnsupportedType` variant that callers match on.
fn map_dequant_err(e: BackendError) -> EngineError {
    match e {
        BackendError::UnsupportedType(t) => EngineError::UnsupportedType(t),
        other => EngineError::Backend(other.to_string()),
    }
}
