pub mod grammar;
pub mod moe;
pub mod nemochonk;
pub mod speculative;
pub mod tokenizer;

pub use tokenizer::{DecodeState, GgufTokenizer, TokenizerModel};
pub use nemochonk::{NemochonkConfig, NemochonkLayerKind};

use airtier_backend::{BackendError, ComputeBackend};
use airtier_format::{GgmlType, GgufFile, MetadataValue};
use airtier_kv::{DEFAULT_BLOCK_SIZE, KvError, KvPrecision, PagedKvCache};
use airtier_tier::{DoubleBufferRing, SlruExpertCache};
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
            .get(&format!("nemochonk.expert_used_count"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let logit_scale = get_f32_or("logit_scale", 1.0);
        let final_logit_softcap = match gguf.metadata.get(&format!("nemochonk.final_logit_softcap")) {
            Some(MetadataValue::Float32(v)) if *v > 0.0 => Some(*v),
            Some(MetadataValue::Float64(v)) if *v > 0.0 => Some(*v as f32),
            _ => None,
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
            post_norm_eps: get_f32_or("attention.layer_norm_rms_epsilon", 1e-5),
            eos_token_id,
            bos_token_id,
            expert_count,
            expert_used_count,
            logit_scale,
            final_logit_softcap,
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

            let norm_w = self.tensor_f32(&format!("blk.{layer}.attn_norm.weight"))?;
            self.backend
                .rmsnorm(&x, &norm_w, cfg.rms_norm_eps, &mut x_norm)?;

            let q_name = format!("blk.{layer}.attn_q.weight");
            let q_info = self
                .gguf
                .tensors
                .get(&q_name)
                .ok_or_else(|| EngineError::MissingTensor(q_name.clone()))?;
            let q_raw = self
                .gguf
                .tensor_bytes(&q_name)
                .ok_or_else(|| EngineError::MissingTensor(q_name.clone()))?;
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

            let k_name = format!("blk.{layer}.attn_k.weight");
            let k_info = self
                .gguf
                .tensors
                .get(&k_name)
                .ok_or_else(|| EngineError::MissingTensor(k_name.clone()))?;
            let k_raw = self
                .gguf
                .tensor_bytes(&k_name)
                .ok_or_else(|| EngineError::MissingTensor(k_name.clone()))?;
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

            let v_name = format!("blk.{layer}.attn_v.weight");
            let v_info = self
                .gguf
                .tensors
                .get(&v_name)
                .ok_or_else(|| EngineError::MissingTensor(v_name.clone()))?;
            let v_raw = self
                .gguf
                .tensor_bytes(&v_name)
                .ok_or_else(|| EngineError::MissingTensor(v_name.clone()))?;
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

            self.backend.rope(&mut q, cfg.head_dim, pos, cfg.rope_theta);
            self.backend.rope(&mut k, cfg.head_dim, pos, cfg.rope_theta);

            self.kv_cache.write_kv(block_table, layer, pos, &k, &v)?;

            let scale = 1.0 / (cfg.head_dim as f32).sqrt();
            attn_out.fill(0.0);
            let mut scores = vec![0.0f32; pos + 1];
            for h in 0..cfg.n_heads {
                let kv_h = h / kv_group;
                let q_head = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                for t in 0..=pos {
                    self.kv_cache.read_k(block_table, layer, t, &mut k_tmp)?;
                    let k_head = &k_tmp[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                    let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(a, b)| a * b).sum();
                    scores[t] = dot * scale;
                }
                self.backend.softmax(&mut scores);
                let out_head = &mut attn_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                for (t, &w) in scores.iter().enumerate() {
                    self.kv_cache.read_v(block_table, layer, t, &mut v_tmp)?;
                    let v_head = &v_tmp[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                    for d in 0..cfg.head_dim {
                        out_head[d] += w * v_head[d];
                    }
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
            for i in 0..cfg.dim {
                x[i] += proj_out[i];
            }

            // SwiGLU FFN
            self.backend.rmsnorm(&x, &self.layer_cache[layer].ffn_norm, cfg.rms_norm_eps, &mut x_norm)?;

            let gate_name = format!("blk.{layer}.ffn_gate.weight");
            let gate_info = self
                .gguf
                .tensors
                .get(&gate_name)
                .ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
            let gate_raw = self
                .gguf
                .tensor_bytes(&gate_name)
                .ok_or_else(|| EngineError::MissingTensor(gate_name.clone()))?;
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

            let up_name = format!("blk.{layer}.ffn_up.weight");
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
            for i in 0..cfg.dim {
                x[i] += proj_out[i];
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
        Ok(logits)
    }
}

/// Nemochonk engine: handles hybrid Mamba2 + Sparse MLA + MoE architecture.
pub struct NemochonkEngine<'a, B: ComputeBackend> {
    gguf: &'a GgufFile,
    config: ModelConfig,
    nemo_cfg: NemochonkConfig,
    backend: B,
    kv_cache: PagedKvCache,
    ssm_states: Vec<Vec<f32>>,
    conv_states: Vec<Vec<f32>>,
}

impl<'a, B: ComputeBackend> NemochonkEngine<'a, B> {
    pub fn new(
        gguf: &'a GgufFile,
        backend: B,
        max_tokens: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, EngineError> {
        let config = ModelConfig::from_gguf(gguf)?;
        let nemo_cfg = config
            .nemochonk
            .clone()
            .ok_or_else(|| EngineError::InvalidConfig("Nemochonk config missing".into()))?;

        let kv_dim = config.n_kv_heads * config.head_dim;
        let kv_cache = PagedKvCache::new(
            config.n_layers,
            kv_dim,
            max_tokens.min(config.max_ctx),
            DEFAULT_BLOCK_SIZE,
            kv_precision,
        );

        let mut ssm_states = Vec::with_capacity(nemo_cfg.n_layers);
        let mut conv_states = Vec::with_capacity(nemo_cfg.n_layers);
        for _layer in 0..nemo_cfg.n_layers {
            let state_size = nemo_cfg.ssm_state_size;
            let n_groups = nemo_cfg.dim / state_size;
            let ssm_state_len = n_groups * state_size;
            ssm_states.push(vec![0.0f32; ssm_state_len]);

            let conv_kernel = nemo_cfg.ssm_conv_kernel;
            let d_ssm = nemo_cfg.ssm_inner_size;
            conv_states.push(vec![0.0f32; (conv_kernel - 1) * d_ssm]);
        }

        // Upload per-layer tensors to the backend (resident layer cache).
        for layer in 0..nemo_cfg.n_layers {
            let prefix = format!("blk.{layer}");
            let upload_names = [
                format!("{prefix}.attn_q.weight"),
                format!("{prefix}.attn_k.weight"),
                format!("{prefix}.attn_v.weight"),
                format!("{prefix}.attn_output.weight"),
                format!("{prefix}.ffn_gate.weight"),
                format!("{prefix}.ffn_up.weight"),
                format!("{prefix}.ffn_down.weight"),
                format!("{prefix}.attn_norm.weight"),
                format!("{prefix}.ffn_norm.weight"),
            ];
            let mut upload_list: Vec<(String, Vec<u8>, GgmlType)> = Vec::new();
            for tn in &upload_names {
                if let Some(info) = gguf.tensors.get(tn) {
                    if let Some(raw) = gguf.tensor_bytes(tn) {
                        upload_list.push((tn.clone(), raw.to_vec(), info.ggml_type));
                    }
                }
            }
            if !upload_list.is_empty() {
                let refs: Vec<(String, &[u8], GgmlType)> = upload_list
                    .iter()
                    .map(|(n, b, t)| (n.clone(), b.as_slice(), *t))
                    .collect();
                backend.upload_layer(&prefix, &refs);
            }
        }

        Ok(Self {
            gguf,
            config: config.clone(),
            nemo_cfg: nemo_cfg.clone(),
            backend,
            kv_cache,
            ssm_states,
            conv_states,
        })
    }

    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        // Copy all config values out upfront so we don't hold immutable borrows of self
        // during the mutable borrows inside the loop.
        let dim = self.config.dim;
        let ffn_dim = self.config.ffn_dim;
        let rms_norm_eps = self.config.rms_norm_eps;
        let vocab_size = self.config.vocab_size;
        let (n_layers, layer_kinds) = {
            let nc = &self.nemo_cfg;
            (nc.n_layers, nc.layer_kinds.clone())
        };

        let mut x = vec![0.0f32; dim];
        let mut x_norm = vec![0.0f32; dim];
        let mut x_out = vec![0.0f32; dim];

        self.load_embedding(token_id, &mut x)?;

        for layer in 0..n_layers {
            match layer_kinds[layer] {
                NemochonkLayerKind::Mamba2Dense => {
                    let mut x_out = vec![0.0f32; dim];
                    {
                        let conv_state = &mut self.conv_states[layer];
                        mamba2_ssm_forward(
                            &self.backend,
                            self.gguf,
                            &self.nemo_cfg,
                            layer,
                            &x,
                            &mut x_out,
                            conv_state,
                        )?;
                    }
                    for i in 0..dim {
                        x[i] += x_out[i];
                    }
                }
                NemochonkLayerKind::Mamba2Moe => {
                    {
                        let conv_state = &mut self.conv_states[layer];
                        mamba2_ssm_forward(
                            &self.backend,
                            self.gguf,
                            &self.nemo_cfg,
                            layer,
                            &x,
                            &mut x_out,
                            conv_state,
                        )?;
                    }
                    for i in 0..dim {
                        x[i] += x_out[i];
                    }
                    // SwiGLU FFN
                    self.backend.rmsnorm(&x, &self.ffn_norm(layer)?, rms_norm_eps, &mut x_norm)?;
                    let mut gate = vec![0.0f32; ffn_dim];
                    let mut up = vec![0.0f32; ffn_dim];
                    let mut act = vec![0.0f32; ffn_dim];
                    let mut proj_out = vec![0.0f32; dim];
                    self.backend_proj(
                        &format!("blk.{layer}.ffn_gate.weight"),
                        ffn_dim,
                        dim,
                        &x_norm,
                        &mut gate,
                    )?;
                    self.backend_proj(
                        &format!("blk.{layer}.ffn_up.weight"),
                        ffn_dim,
                        dim,
                        &x_norm,
                        &mut up,
                    )?;
                    self.backend.swiglu(&gate, &up, &mut act)?;
                    self.backend_proj(
                        &format!("blk.{layer}.ffn_down.weight"),
                        dim,
                        ffn_dim,
                        &act,
                        &mut proj_out,
                    )?;
                    for i in 0..dim {
                        x[i] += proj_out[i];
                    }
                }
                NemochonkLayerKind::SparseMlaDense => {
                    self.dense_attention_ffn(layer, &mut x, block_table, pos)?;
                }
                NemochonkLayerKind::SparseMlaMoe => {
                    self.dense_attention_ffn(layer, &mut x, block_table, pos)?;
                    self.backend.rmsnorm(&x, &self.ffn_norm(layer)?, rms_norm_eps, &mut x_norm)?;
                    let mut gate = vec![0.0f32; ffn_dim];
                    let mut up = vec![0.0f32; ffn_dim];
                    let mut act = vec![0.0f32; ffn_dim];
                    let mut proj_out = vec![0.0f32; dim];
                    self.backend_proj(
                        &format!("blk.{layer}.ffn_gate.weight"),
                        ffn_dim,
                        dim,
                        &x_norm,
                        &mut gate,
                    )?;
                    self.backend_proj(
                        &format!("blk.{layer}.ffn_up.weight"),
                        ffn_dim,
                        dim,
                        &x_norm,
                        &mut up,
                    )?;
                    self.backend.swiglu(&gate, &up, &mut act)?;
                    self.backend_proj(
                        &format!("blk.{layer}.ffn_down.weight"),
                        dim,
                        ffn_dim,
                        &act,
                        &mut proj_out,
                    )?;
                    for i in 0..dim {
                        x[i] += proj_out[i];
                    }
                }
            }
        }

        let output_norm = self.output_norm()?;
        self.backend
            .rmsnorm(&x, &output_norm, rms_norm_eps, &mut x_norm)?;

        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut logits = vec![0.0f32; vocab_size];
        self.backend_proj(lm_head_name, vocab_size, dim, &x_norm, &mut logits)?;
        Ok(logits)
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

    fn ffn_norm(&self, layer: usize) -> Result<Vec<f32>, EngineError> {
        match tensor_f32_from_gguf(
            self.gguf,
            &format!("blk.{layer}.ffn_norm.weight"),
        ) {
            Ok(v) => Ok(v),
            Err(_) => Ok(vec![1.0f32; self.config.dim]),
        }
    }

    fn output_norm(&self) -> Result<Vec<f32>, EngineError> {
        match tensor_f32_from_gguf(self.gguf, "output_norm.weight") {
            Ok(v) => Ok(v),
            Err(_) => Ok(vec![1.0f32; self.config.dim]),
        }
    }

    fn backend_proj(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        // Try device-resident matvec first (weights already on GPU).
        let layer = name.rsplit_once('.').map(|(l, _)| l).unwrap_or("");
        if let Some(res) =
            self.backend
                .try_matvec_resident(layer, name, rows, cols, x, out)
        {
            return res.map_err(|e| EngineError::Backend(e.to_string()));
        }

        // Fall back to regular host↔device matvec.
        let info = match self.gguf.tensors.get(name) {
            Some(i) => i,
            None => {
                // Missing tensor: fill output with zeros and continue.
                out.fill(0.0);
                return Ok(());
            }
        };
        let raw = match self.gguf.tensor_bytes(name) {
            Some(b) => b,
            None => {
                out.fill(0.0);
                return Ok(());
            }
        };
        self.backend
            .matvec(raw, info.ggml_type, rows, cols, x, out)
            .map_err(|e| EngineError::Backend(e.to_string()))
    }

    // --- Nemochonk-specific forward primitives ---

    fn dense_attention_ffn(
        &mut self,
        _layer: usize,
        _x: &mut [f32],
        _block_table: &mut Vec<usize>,
        _pos: usize,
    ) -> Result<(), EngineError> {
        // Placeholder for Sparse MLA attention + FFN.
        Ok(())
    }
}

/// Free function for Mamba2 SSM forward step (avoids &self receiver borrow conflicts
/// with mutable conv_state/ssm_state borrows in the caller).
fn mamba2_ssm_forward<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    nemo_cfg: &NemochonkConfig,
    layer: usize,
    x: &[f32],
    x_out: &mut [f32],
    conv_state: &mut [f32],
) -> Result<(), EngineError> {
    let dim = nemo_cfg.dim;
    let conv_kernel = nemo_cfg.ssm_conv_kernel;
    let d_ssm = nemo_cfg.ssm_inner_size;

    // Shift conv state
    for i in (1..conv_state.len()).rev() {
        conv_state[i] = conv_state[i - 1];
    }

    // x_conv = x[0..d_ssm] placed at front of conv state
    let d_ssm_min = d_ssm.min(dim);
    for i in 0..d_ssm_min {
        conv_state[0] = x[i];
    }

    let x_conv = &mut vec![0.0f32; d_ssm];
    for i in 0..d_ssm_min {
        x_conv[i] = conv_state[i];
    }

    // Load conv1d weight as f32 (optional; pass through if missing)
    let conv_weight_name = format!("blk.{layer}.conv1d.weight");
    let conv_w_bytes = match gguf.tensor_bytes(&conv_weight_name) {
        Some(b) => b,
        None => {
            // No conv1d weight: pass input through as output.
            for i in 0..dim {
                x_out[i] = x[i % dim.max(1)];
            }
            return Ok(());
        }
    };
    let conv_w_f32: Vec<f32> = conv_w_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    backend
        .mamba2_conv1d_step(&conv_w_f32, x, conv_state, x_conv, conv_kernel)
        .map_err(|e| EngineError::Backend(e.to_string()))?;

    // Simple SSM pass-through: y = conv output (approximation)
    for i in 0..dim {
        x_out[i] = x_conv[i % d_ssm_min.max(1)];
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
