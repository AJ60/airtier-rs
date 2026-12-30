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

        let mut ssm_states = Vec::with_capacity(nemo_cfg.n_layers);
        let mut conv_states = Vec::with_capacity(nemo_cfg.n_layers);
        for (layer, &kind) in nemo_cfg.layer_kinds.iter().enumerate() {
            if matches!(
                kind,
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::Mamba2Moe
            ) {
                ssm_states.push(vec![0.0f32; n_ssm_heads * ssm_k_dim * ssm_v_dim]);
                let conv_ch = gguf
                    .tensors
                    .get(&format!("blk.{layer}.ssm_conv1d.weight"))
                    .map(|t| t.dims[1] as usize)
                    .unwrap_or(nemo_cfg.ssm_inner_size);
                conv_states.push(vec![0.0f32; conv_kernel.saturating_sub(1) * conv_ch]);
            } else {
                ssm_states.push(Vec::new());
                conv_states.push(Vec::new());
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
        })
    }

    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let dim = self.config.dim;
        let rms_norm_eps = self.config.rms_norm_eps;
        let gdp_norm_eps = match self
            .gguf
            .metadata
            .get("nemochonk.attention.layer_norm_epsilon")
        {
            Some(MetadataValue::Float32(v)) => *v,
            Some(MetadataValue::Float64(v)) => *v as f32,
            _ => 1e-6,
        };
        let vocab_size = self.config.vocab_size;
        let n_hc = self.nemo_cfg.hyper_connection_count.max(1);
        let n_layers = self.nemo_cfg.n_layers;
        let layer_kinds = self.nemo_cfg.layer_kinds.clone();

        // Initialize multi-stream hyper-connection residual state by replicating embedding.
        let mut emb = vec![0.0f32; dim];
        self.load_embedding(token_id, &mut emb)?;
        let mut hc_streams = vec![emb.clone(); n_hc];
        let mut x = vec![0.0f32; dim];
        let mut x_norm = vec![0.0f32; dim];
        let mut sub_out = vec![0.0f32; dim];

        for layer in 0..n_layers {
            // In shortcut MoE blocks, the routed expert input reads the block streams
            // BEFORE the sequence mixer writes back (official Nemotron Shortcut spec).
            let mut moe_norm_pre = Vec::new();
            if matches!(
                layer_kinds[layer],
                NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe
            ) {
                let mut moe_in = vec![0.0f32; dim];
                let hc_moe_read_name = format!("blk.{layer}.hc_moe_read.weight");
                if self.gguf.tensors.contains_key(&hc_moe_read_name) {
                    let hc_moe_read =
                        tensor_f32_or_uniform(self.gguf, &hc_moe_read_name, n_hc);
                    hc_read_streams(&hc_streams, &hc_moe_read, &mut moe_in);
                } else {
                    let hc_attn_read = tensor_f32_or_uniform(
                        self.gguf,
                        &format!("blk.{layer}.hc_attn_read.weight"),
                        n_hc,
                    );
                    hc_read_streams(&hc_streams, &hc_attn_read, &mut moe_in);
                }
                let pre_exp_norm =
                    self.norm_or_ones(&format!("blk.{layer}.ffn_pre_exp_norm.weight"), dim);
                moe_norm_pre = vec![0.0f32; dim];
                self.backend
                    .rmsnorm(&moe_in, &pre_exp_norm, rms_norm_eps, &mut moe_norm_pre)?;
            }

            // --- Sublayer 1: Sequence mixer (Gated DeltaProduct SSM or NoPE MQA Attention) ---
            let hc_attn_read = tensor_f32_or_uniform(
                self.gguf,
                &format!("blk.{layer}.hc_attn_read.weight"),
                n_hc,
            );
            hc_read_streams(&hc_streams, &hc_attn_read, &mut x);
            let attn_norm = self.norm_or_ones(&format!("blk.{layer}.attn_norm.weight"), dim);
            self.backend
                .rmsnorm(&x, &attn_norm, rms_norm_eps, &mut x_norm)?;

            match layer_kinds[layer] {
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::Mamba2Moe => {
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
                        gdp_norm_eps,
                    )?;
                }
                NemochonkLayerKind::SparseMlaDense | NemochonkLayerKind::SparseMlaMoe => {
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
                }
            }

            let hc_attn_mix = tensor_f32_or_eye(
                self.gguf,
                &format!("blk.{layer}.hc_attn_mix.weight"),
                n_hc,
            );
            let hc_attn_write = tensor_f32_or_uniform(
                self.gguf,
                &format!("blk.{layer}.hc_attn_write.weight"),
                n_hc,
            );
            hc_mix_and_write(&mut hc_streams, &hc_attn_mix, &hc_attn_write, &sub_out);

            // --- Sublayer 2: FFN (Dense ReLU² or Latent MoE + Shared Expert) ---
            let hc_ffn_read = tensor_f32_or_uniform(
                self.gguf,
                &format!("blk.{layer}.hc_ffn_read.weight"),
                n_hc,
            );
            hc_read_streams(&hc_streams, &hc_ffn_read, &mut x);
            let ffn_norm = self.norm_or_ones(&format!("blk.{layer}.ffn_norm.weight"), dim);
            self.backend
                .rmsnorm(&x, &ffn_norm, rms_norm_eps, &mut x_norm)?;

            match layer_kinds[layer] {
                NemochonkLayerKind::Mamba2Dense | NemochonkLayerKind::SparseMlaDense => {
                    let up_name = format!("blk.{layer}.ffn_up.weight");
                    let dn_name = format!("blk.{layer}.ffn_down.weight");
                    if let Some(up_info) = self.gguf.tensors.get(&up_name) {
                        let ffn_len = up_info.dims[1] as usize;
                        let mut h = vec![0.0f32; ffn_len];
                        self.backend_proj(&up_name, ffn_len, dim, &x_norm, &mut h)?;
                        relu2_inplace(&mut h);
                        self.backend_proj(&dn_name, dim, ffn_len, &h, &mut sub_out)?;
                    } else {
                        // Sequence-mixer-only layer (neither dense FFN nor MoE).
                        continue;
                    }
                }
                NemochonkLayerKind::Mamba2Moe | NemochonkLayerKind::SparseMlaMoe => {
                    self.latent_moe_forward(layer, &moe_norm_pre, &x_norm, &mut sub_out)?;
                }
            }

            let hc_ffn_mix = tensor_f32_or_eye(
                self.gguf,
                &format!("blk.{layer}.hc_ffn_mix.weight"),
                n_hc,
            );
            let hc_ffn_write = tensor_f32_or_uniform(
                self.gguf,
                &format!("blk.{layer}.hc_ffn_write.weight"),
                n_hc,
            );
            hc_mix_and_write(&mut hc_streams, &hc_ffn_mix, &hc_ffn_write, &sub_out);

            if debug_nemo() && (layer <= 3 || layer == n_layers - 1) {
                let s0_max = hc_streams[0].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let s0_rms = (hc_streams[0].iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
                let sub_rms = (sub_out.iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
                eprintln!("[nemo pos={pos} L{layer:02} {:?}] sub_rms={sub_rms:.4} s0_rms={s0_rms:.4} s0_max={s0_max:.4}", layer_kinds[layer]);
            }
        }

        // Collapse final hyper-connection streams and project logits.
        let hc_head_read =
            tensor_f32_or_uniform(self.gguf, "hc_head_read.weight", n_hc);
        hc_read_streams(&hc_streams, &hc_head_read, &mut x);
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

    fn latent_moe_forward(
        &self,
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

        // 1. Router logits -> sigmoid -> bias-shifted top-k selection -> normalized weights.
        let gate_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let mut router_raw = vec![0.0f32; n_exp];
        self.backend_proj(&gate_name, n_exp, dim, moe_norm, &mut router_raw)?;
        let probs: Vec<f32> = router_raw
            .iter()
            .map(|&v| 1.0 / (1.0 + (-v).exp()))
            .collect();
        let bias = tensor_f32_from_gguf(self.gguf, &format!("blk.{layer}.exp_probs_b.bias"))
            .unwrap_or_else(|_| vec![0.0f32; n_exp]);
        let mut scored: Vec<(usize, f32)> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, p + bias.get(i).copied().unwrap_or(0.0)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);

        let mut weights: Vec<(usize, f32)> = scored
            .into_iter()
            .map(|(idx, _)| (idx, probs[idx]))
            .collect();
        let w_sum: f32 = weights.iter().map(|&(_, w)| w).sum::<f32>().max(1e-6);
        let w_scale = self.nemo_cfg.expert_weights_scale;
        for (_, w) in &mut weights {
            *w = (*w / w_sum) * w_scale;
        }

        // 2. Project down into latent space (`dim -> latent_dim`).
        let lat_dn_name = format!("blk.{layer}.ffn_latent_down.weight");
        let lat_up_name = format!("blk.{layer}.ffn_latent_up.weight");
        let mut latent_in = vec![0.0f32; latent_dim];
        self.backend_proj(&lat_dn_name, latent_dim, dim, moe_norm, &mut latent_in)?;

        // 3. Overlap CPU parallel routed experts WITH GPU/backend shared expert!
        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
        let dn_name = format!("blk.{layer}.ffn_down_exps.weight");
        let sh_up_name = format!("blk.{layer}.ffn_up_shexp.weight");
        let sh_dn_name = format!("blk.{layer}.ffn_down_shexp.weight");
        let sh_len = self
            .gguf
            .tensors
            .get(&sh_up_name)
            .map(|t| t.dims[1] as usize)
            .unwrap_or(0);

        let expert_outs = std::thread::scope(|scope| -> Result<Vec<(f32, Vec<f32>)>, EngineError> {
            let h_routed = scope.spawn(|| {
                let (Some(ui), Some(di), Some(ub), Some(db)) = (
                    self.gguf.tensors.get(&up_name),
                    self.gguf.tensors.get(&dn_name),
                    self.gguf.tensor_bytes(&up_name),
                    self.gguf.tensor_bytes(&dn_name),
                ) else {
                    return Vec::new();
                };
                let exp_ffn = ui.dims[1] as usize;
                let us = ub.len() / n_exp;
                let ds = db.len() / n_exp;
                weights
                    .par_iter()
                    .map_init(
                        || vec![0.0f32; exp_ffn],
                        |h, &(eid, w)| {
                            let mut eo = vec![0.0f32; latent_dim];
                            let u_s = &ub[eid * us..(eid + 1) * us];
                            let d_s = &db[eid * ds..(eid + 1) * ds];
                            let _ = airtier_backend::matvec_serial(
                                u_s,
                                ui.ggml_type,
                                exp_ffn,
                                latent_dim,
                                &latent_in,
                                h,
                            );
                            relu2_inplace(h);
                            let _ = airtier_backend::matvec_serial(
                                d_s,
                                di.ggml_type,
                                latent_dim,
                                exp_ffn,
                                h,
                                &mut eo,
                            );
                            (w, eo)
                        },
                    )
                    .collect()
            });

            if sh_len > 0 {
                let mut h_sh = vec![0.0f32; sh_len];
                self.backend_proj(&sh_up_name, sh_len, dim, shexp_norm, &mut h_sh)?;
                relu2_inplace(&mut h_sh);
                self.backend_proj(&sh_dn_name, dim, sh_len, &h_sh, out)?;
            } else {
                out.fill(0.0);
            }

            Ok(h_routed.join().unwrap_or_default())
        })?;

        let mut routed_lat = vec![0.0f32; latent_dim];
        for (w, eo) in expert_outs {
            for i in 0..latent_dim {
                routed_lat[i] += w * eo[i];
            }
        }

        // 5. RMSNorm routed latent output and project back up (`latent_dim -> dim`).
        let r_norm =
            self.norm_or_ones(&format!("blk.{layer}.ffn_routed_norm.weight"), latent_dim);
        let mut routed_normed = vec![0.0f32; latent_dim];
        self.backend
            .rmsnorm(&routed_lat, &r_norm, rms_eps, &mut routed_normed)?;
        let mut routed_out = vec![0.0f32; dim];
        self.backend_proj(&lat_up_name, dim, latent_dim, &routed_normed, &mut routed_out)?;
        for i in 0..dim {
            out[i] += routed_out[i];
        }
        Ok(())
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

    fn norm_or_ones(&self, name: &str, len: usize) -> Vec<f32> {
        tensor_f32_from_gguf(self.gguf, name).unwrap_or_else(|_| vec![1.0f32; len])
    }

    fn output_norm(&self) -> Result<Vec<f32>, EngineError> {
        Ok(self.norm_or_ones("output_norm.weight", self.config.dim))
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
fn relu2_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        let r = *x;
        if r <= 0.0 {
            *x = 0.0;
        } else if r >= 96.0 {
            *x = 256.0;
        } else {
            let c = 16.0 * (r / 16.0).tanh();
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
    rms_norm_eps: f32,
) -> Result<(), EngineError> {
    let dim = nemo_cfg.dim;
    let n_heads = nemo_cfg.ssm_time_step_rank.max(1);
    let k_dim = nemo_cfg.ssm_state_size.max(128);
    let inner_dim = nemo_cfg.ssm_inner_size;
    let v_dim = (inner_dim / n_heads).max(1);
    let conv_k = nemo_cfg.ssm_conv_kernel.max(1);

    let proj = |suffix: &str, rows: usize, dst: &mut [f32]| -> Result<(), EngineError> {
        let tn = format!("blk.{layer}.{suffix}");
        let info = gguf
            .tensors
            .get(&tn)
            .ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        let raw = gguf
            .tensor_bytes(&tn)
            .ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        backend
            .matvec(raw, info.ggml_type, rows, dim, x_norm, dst)
            .map_err(|e| EngineError::Backend(e.to_string()))
    };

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

    let mut qkv = vec![0.0f32; conv_ch];
    proj("attn_q.weight", q_len, &mut qkv[0..q_len])?;
    proj("attn_k.weight", k_len, &mut qkv[q_len..q_len + k_len])?;
    proj("attn_v.weight", v_len, &mut qkv[q_len + k_len..conv_ch])?;

    // Causal depthwise conv1d + SiLU over concatenated [q, k, v].
    let mut qkv_conv = vec![0.0f32; conv_ch];
    let conv_w = tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_conv1d.weight"))
        .unwrap_or_else(|_| vec![0.0f32; conv_k * conv_ch]);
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

    let order = (k_len / (n_heads * k_dim)).max(1);
    let beta_len = n_heads * order;
    let mut alpha_raw = vec![0.0f32; n_heads];
    let mut beta_raw = vec![0.0f32; beta_len];
    proj("ssm_alpha.weight", n_heads, &mut alpha_raw)?;
    proj("ssm_beta.weight", beta_len, &mut beta_raw)?;
    let ssm_a = tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_a.weight"))
        .unwrap_or_else(|_| vec![-1.0f32; n_heads]);
    let ssm_dt = tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_dt.bias"))
        .unwrap_or_else(|_| vec![0.0f32; n_heads]);

    let q_all = &qkv_conv[0..q_len];
    let k_all = &qkv_conv[q_len..q_len + k_len];
    let v_all = &qkv_conv[q_len + k_len..conv_ch];
    let q_scale = 1.0f32 / (k_dim as f32).sqrt();

    let mut y = vec![0.0f32; inner_dim];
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
                for sv in state.iter_mut() {
                    *sv *= g;
                }

                // Rank-`order` Gated DeltaProduct Householder updates (householder-major layout).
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

                    // delta_v = vj - S^T k_hat; S += beta * k_hat * delta_v^T
                    for vi in 0..v_dim {
                        let mut sk = 0.0f32;
                        for ki in 0..k_dim {
                            sk += state[ki * v_dim + vi] * (kj[ki] * inv_k);
                        }
                        let dv = beta * (vj[vi] - sk);
                        for ki in 0..k_dim {
                            state[ki * v_dim + vi] += (kj[ki] * inv_k) * dv;
                        }
                    }
                }

                // Readout y_h = S^T q_hat
                let q_off = h * k_dim;
                if q_off + k_dim <= q_all.len() {
                    let qh = &q_all[q_off..q_off + k_dim];
                    let q_norm = qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                    let qs = q_scale / q_norm;
                    for vi in 0..v_dim {
                        let mut acc = 0.0f32;
                        for ki in 0..k_dim {
                            acc += state[ki * v_dim + vi] * (qh[ki] * qs);
                        }
                        yh[vi] = acc;
                    }
                }
            });
    }

    // RMSNormGated(norm_before_gate=False, group_size = inner_dim / n_heads = 64, eps = 1e-6).
    let ssm_norm = tensor_f32_from_gguf(gguf, &format!("blk.{layer}.ssm_norm.weight"))
        .unwrap_or_else(|_| vec![1.0f32; inner_dim]);
    let mut gate = vec![0.0f32; inner_dim];
    proj("attn_gate.weight", inner_dim, &mut gate)?;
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
    backend
        .matvec(ob, oi.ggml_type, dim, inner_dim, &y_norm, x_out)
        .map_err(|e| EngineError::Backend(e.to_string()))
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
    proj("attn_q.weight", q_dim, dim, x_norm, &mut q)?;
    proj("attn_k.weight", kv_dim, dim, x_norm, &mut k)?;
    proj("attn_v.weight", kv_dim, dim, x_norm, &mut v)?;

    // NoPE: position information only enters NemoChonk through the GDP mixers.
    kv_cache.write_kv(block_table, kv_layer, pos, &k, &v)?;

    let seq_len = pos + 1;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut attn_out = vec![0.0f32; q_dim];
    let mut scores = vec![0.0f32; seq_len];
    let mut k_buf = vec![0.0f32; kv_dim];
    let mut v_buf = vec![0.0f32; kv_dim];

    for h in 0..n_heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for t in 0..seq_len {
            kv_cache.read_k(block_table, kv_layer, t, &mut k_buf)?;
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += qh[i] * k_buf[i];
            }
            scores[t] = dot * scale;
        }
        backend.softmax(&mut scores);
        let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in 0..seq_len {
            let w = scores[t];
            if w > 1e-7 {
                kv_cache.read_v(block_table, kv_layer, t, &mut v_buf)?;
                for i in 0..head_dim {
                    oh[i] += w * v_buf[i];
                }
            }
        }
    }

    proj("attn_output.weight", dim, q_dim, &attn_out, out)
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
