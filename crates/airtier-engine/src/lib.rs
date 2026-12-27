pub mod grammar;
pub mod moe;
pub mod nemochonk;
pub mod speculative;

use airtier_backend::{BackendError, ComputeBackend};
use airtier_format::{GgmlType, GgufFile, MetadataValue};
use airtier_kv::{DEFAULT_BLOCK_SIZE, KvError, KvPrecision, PagedKvCache};
use airtier_tier::{DoubleBufferRing, SlruExpertCache};
use half::f16;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("missing GGUF metadata key: {0}")]
    MissingMetadata(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
    #[error("kv cache error: {0}")]
    Kv(#[from] KvError),
    #[error("unsupported weight dtype for embedding/norm: {0:?}")]
    UnsupportedType(GgmlType),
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
}

impl ModelConfig {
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
                .ok_or(EngineError::MissingMetadata(key))
        };

        let get_f32_or = |suffix: &str, default: f32| -> f32 {
            let key = format!("{arch}.{suffix}");
            match gguf.metadata.get(&key) {
                Some(MetadataValue::Float32(v)) => *v,
                Some(MetadataValue::Float64(v)) => *v as f32,
                _ => default,
            }
        };

        let n_layers = get_u64("block_count")?;
        let dim = get_u64("embedding_length")?;
        let ffn_dim = get_u64("feed_forward_length")?;
        let n_heads = get_u64("attention.head_count")?;
        let n_kv_heads = gguf
            .metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(n_heads);
        let head_dim = gguf
            .metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(dim / n_heads);
        let max_ctx = gguf
            .metadata
            .get(&format!("{arch}.context_length"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(4096);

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
        let final_logit_softcap = match gguf.metadata.get(&format!("{arch}.final_logit_softcapping")) {
            Some(MetadataValue::Float32(v)) if *v > 0.0 => Some(*v),
            Some(MetadataValue::Float64(v)) if *v > 0.0 => Some(*v as f32),
            _ => None,
        };

        Ok(Self {
            architecture: arch.clone(),
            n_layers,
            dim,
            ffn_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_ctx,
            rope_theta: get_f32_or("rope.freq_base", 10_000.0),
            rms_norm_eps: get_f32_or("attention.layer_norm_rms_epsilon", 1e-5),
            eos_token_id,
            bos_token_id,
            expert_count,
            expert_used_count,
            logit_scale,
            final_logit_softcap,
        })
    }
}

/// Lightweight vocabulary loader directly from GGUF metadata (no C++ tokenizer dependency).
pub struct GgufTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    space_marker: char,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl GgufTokenizer {
    pub fn from_gguf(gguf: &GgufFile, config: &ModelConfig) -> Self {
        let mut tokens = Vec::new();
        let mut token_to_id = HashMap::new();
        if let Some(MetadataValue::Array(items)) = gguf.metadata.get("tokenizer.ggml.tokens") {
            tokens.reserve(items.len());
            for (idx, item) in items.iter().enumerate() {
                if let MetadataValue::String(s) = item {
                    token_to_id.entry(s.clone()).or_insert(idx as u32);
                    tokens.push(s.clone());
                } else {
                    tokens.push(String::new());
                }
            }
        }
        let space_marker = if token_to_id.contains_key("Ġthe") || token_to_id.contains_key("Ġis") {
            'Ġ'
        } else {
            '▁'
        };
        Self {
            tokens,
            token_to_id,
            space_marker,
            bos_token_id: config.bos_token_id,
            eos_token_id: config.eos_token_id,
        }
    }

    /// Greedy longest-match tokenizer using GGUF vocabulary entries (supports SentencePiece & GPT-2/BPE).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos && self.space_marker == '▁' {
            ids.push(self.bos_token_id);
        }
        let normalized = text
            .replace(' ', &self.space_marker.to_string())
            .replace('\n', "Ċ");
        let bytes = normalized.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut best_id = None;
            let mut best_len = 0;
            let max_end = (i + 32).min(bytes.len());
            for end in (i + 1..=max_end).rev() {
                if let Ok(slice) = std::str::from_utf8(&bytes[i..end]) {
                    if let Some(&id) = self.token_to_id.get(slice) {
                        best_id = Some(id);
                        best_len = end - i;
                        break;
                    }
                }
            }
            if let Some(id) = best_id {
                ids.push(id);
                i += best_len;
            } else {
                // Skip one UTF-8 scalar if no vocab piece matched.
                let ch_len = normalized[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                i += ch_len;
            }
        }
        ids
    }

    pub fn decode_token(&self, id: u32) -> String {
        self.tokens
            .get(id as usize)
            .map(|s| {
                s.replace('▁', " ")
                    .replace('Ġ', " ")
                    .replace('Ċ', "\n")
            })
            .unwrap_or_default()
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
            temperature: 0.0, // Greedy by default for parity testing
            top_p: 0.95,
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
    let slice = &probs[..cutoff];
    let norm: f32 = slice.iter().map(|(_, p)| *p).sum();

    // Xorshift64* PRNG for zero-dependency deterministic sampling
    *rng_state ^= *rng_state >> 12;
    *rng_state ^= *rng_state << 25;
    *rng_state ^= *rng_state >> 27;
    let r = ((*rng_state).wrapping_mul(0x2545F4914F6CDD1D) as f64) / (u64::MAX as f64);
    let target = (r as f32) * norm;

    let mut acc = 0.0f32;
    for &(id, p) in slice {
        acc += p;
        if acc >= target {
            return id as u32;
        }
    }
    slice.last().map(|&(id, _)| id as u32).unwrap_or(0)
}

/// Dense Llama/Qwen2.5/Qwen3 inference engine backed by zero-copy GGUF mmap + paged KV cache.
pub struct TransformerEngine<'a, B: ComputeBackend> {
    pub gguf: &'a GgufFile,
    pub config: ModelConfig,
    pub backend: B,
    pub kv_cache: PagedKvCache,
    pub expert_cache: SlruExpertCache,
    pub staging_ring: DoubleBufferRing,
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
        Ok(Self {
            gguf,
            config,
            backend,
            kv_cache,
            expert_cache: SlruExpertCache::new(expert_cap),
            staging_ring: DoubleBufferRing::new(),
        })
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, EngineError> {
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let raw = self
            .gguf
            .tensor_bytes(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        match info.ggml_type {
            GgmlType::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            GgmlType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => Err(EngineError::UnsupportedType(other)),
        }
    }

    fn load_embedding(&self, token_id: u32, dst: &mut [f32]) -> Result<(), EngineError> {
        let name = "token_embd.weight";
        let info = self
            .gguf
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.into()))?;
        let raw = self
            .gguf
            .tensor_bytes(name)
            .ok_or_else(|| EngineError::MissingTensor(name.into()))?;
        let row = token_id as usize;
        let (be, bb) = info.ggml_type.block_layout();
        let row_bytes = (self.config.dim as u64 / be * bb) as usize;
        let slice = &raw[row * row_bytes..(row + 1) * row_bytes];
        match info.ggml_type {
            GgmlType::F32 => {
                for (o, c) in dst.iter_mut().zip(slice.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            GgmlType::F16 => {
                for (o, c) in dst.iter_mut().zip(slice.chunks_exact(2)) {
                    *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
            GgmlType::Q8_0 => airtier_backend::dequant_q8_0_row(slice, dst),
            GgmlType::Q4K => airtier_backend::dequant_q4_k_row(slice, dst),
            GgmlType::Q6K => airtier_backend::dequant_q6_k_row(slice, dst),
            other => return Err(EngineError::UnsupportedType(other)),
        }
        Ok(())
    }

    fn proj(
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
        self.backend.matvec(raw, info.ggml_type, rows, cols, x, out)?;
        Ok(())
    }

    /// Run a single token step at `pos`, updating the paged KV cache and returning logits.
    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let cfg = self.config.clone();
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_group = cfg.n_heads / cfg.n_kv_heads;

        let mut x = vec![0.0f32; cfg.dim];
        let mut x_norm = vec![0.0f32; cfg.dim];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj_out = vec![0.0f32; cfg.dim];
        let mut gate = vec![0.0f32; cfg.ffn_dim];
        let mut up = vec![0.0f32; cfg.ffn_dim];
        let mut act = vec![0.0f32; cfg.ffn_dim];
        let mut k_tmp = vec![0.0f32; kv_dim];
        let mut v_tmp = vec![0.0f32; kv_dim];

        self.load_embedding(token_id, &mut x)?;

        for layer in 0..cfg.n_layers {
            let slot = self.staging_ring.start_prefetch(layer);
            self.staging_ring.mark_ready(slot, layer);
            let _ = self.staging_ring.advance();

            let norm_w = self.tensor_f32(&format!("blk.{layer}.attn_norm.weight"))?;
            self.backend.rmsnorm(&x, &norm_w, cfg.rms_norm_eps, &mut x_norm)?;

            self.proj(&format!("blk.{layer}.attn_q.weight"), q_dim, cfg.dim, &x_norm, &mut q)?;
            self.proj(&format!("blk.{layer}.attn_k.weight"), kv_dim, cfg.dim, &x_norm, &mut k)?;
            self.proj(&format!("blk.{layer}.attn_v.weight"), kv_dim, cfg.dim, &x_norm, &mut v)?;

            // Optional per-head Q/K RMSNorm (used by Qwen3, Muse-Glimmer).
            if let Ok(qn) = self.tensor_f32(&format!("blk.{layer}.attn_q_norm.weight")) {
                let mut tmp = vec![0.0f32; cfg.head_dim];
                for head in q.chunks_exact_mut(cfg.head_dim) {
                    self.backend.rmsnorm(head, &qn, cfg.rms_norm_eps, &mut tmp)?;
                    head.copy_from_slice(&tmp);
                }
            }
            if let Ok(kn) = self.tensor_f32(&format!("blk.{layer}.attn_k_norm.weight")) {
                let mut tmp = vec![0.0f32; cfg.head_dim];
                for head in k.chunks_exact_mut(cfg.head_dim) {
                    self.backend.rmsnorm(head, &kn, cfg.rms_norm_eps, &mut tmp)?;
                    head.copy_from_slice(&tmp);
                }
            }

            self.backend.rope(&mut q, cfg.head_dim, pos, cfg.rope_theta);
            self.backend.rope(&mut k, cfg.head_dim, pos, cfg.rope_theta);

            self.kv_cache.write_kv(block_table, layer, pos, &k, &v)?;

            // Grouped-Query Attention (GQA) over cached positions 0..=pos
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

            // Optional sigmoid attention gate (used by Muse-Glimmer).
            let attn_gate_name = format!("blk.{layer}.attn_gate.weight");
            if self.gguf.tensors.contains_key(&attn_gate_name) {
                let mut ag = vec![0.0f32; q_dim];
                self.proj(&attn_gate_name, q_dim, cfg.dim, &x_norm, &mut ag)?;
                for i in 0..q_dim {
                    attn_out[i] *= 1.0 / (1.0 + (-ag[i]).exp());
                }
            }

            self.proj(&format!("blk.{layer}.attn_output.weight"), cfg.dim, q_dim, &attn_out, &mut proj_out)?;
            if let Ok(pan) = self.tensor_f32(&format!("blk.{layer}.post_attention_norm.weight")) {
                let mut tmp = vec![0.0f32; cfg.dim];
                self.backend.rmsnorm(&proj_out, &pan, cfg.rms_norm_eps, &mut tmp)?;
                proj_out.copy_from_slice(&tmp);
            }
            for i in 0..cfg.dim {
                x[i] += proj_out[i];
            }

            // SwiGLU FFN (or sparse MoE router + top-k expert cache tracking)
            let ffn_norm_w = self.tensor_f32(&format!("blk.{layer}.ffn_norm.weight"))?;
            self.backend.rmsnorm(&x, &ffn_norm_w, cfg.rms_norm_eps, &mut x_norm)?;
            let gate_inp_name = format!("blk.{layer}.ffn_gate_inp.weight");
            if cfg.expert_count > 0 && self.gguf.tensors.contains_key(&gate_inp_name) {
                let mut router_logits = vec![0.0f32; cfg.expert_count];
                self.proj(&gate_inp_name, cfg.expert_count, cfg.dim, &x_norm, &mut router_logits)?;
                let picked = moe::select_top_k_experts(&router_logits, cfg.expert_used_count.max(1));
                let mut moe_out = vec![0.0f32; cfg.dim];
                let gate_exps_name = format!("blk.{layer}.ffn_gate_exps.weight");
                let up_exps_name = format!("blk.{layer}.ffn_up_exps.weight");
                let down_exps_name = format!("blk.{layer}.ffn_down_exps.weight");
                for (exp_id, weight) in picked {
                    let _ = self.expert_cache.access(airtier_tier::ExpertKey {
                        layer,
                        expert: exp_id,
                    });
                    if let (Some(g_info), Some(u_info), Some(d_info)) = (
                        self.gguf.tensors.get(&gate_exps_name),
                        self.gguf.tensors.get(&up_exps_name),
                        self.gguf.tensors.get(&down_exps_name),
                    ) {
                        let g_bytes = self.gguf.tensor_bytes(&gate_exps_name).unwrap();
                        let u_bytes = self.gguf.tensor_bytes(&up_exps_name).unwrap();
                        let d_bytes = self.gguf.tensor_bytes(&down_exps_name).unwrap();
                        let g_stride = g_bytes.len() / cfg.expert_count;
                        let u_stride = u_bytes.len() / cfg.expert_count;
                        let d_stride = d_bytes.len() / cfg.expert_count;
                        self.backend.matvec(
                            &g_bytes[exp_id * g_stride..(exp_id + 1) * g_stride],
                            g_info.ggml_type,
                            cfg.ffn_dim,
                            cfg.dim,
                            &x_norm,
                            &mut gate,
                        )?;
                        self.backend.matvec(
                            &u_bytes[exp_id * u_stride..(exp_id + 1) * u_stride],
                            u_info.ggml_type,
                            cfg.ffn_dim,
                            cfg.dim,
                            &x_norm,
                            &mut up,
                        )?;
                        self.backend.swiglu(&gate, &up, &mut act)?;
                        self.backend.matvec(
                            &d_bytes[exp_id * d_stride..(exp_id + 1) * d_stride],
                            d_info.ggml_type,
                            cfg.dim,
                            cfg.ffn_dim,
                            &act,
                            &mut proj_out,
                        )?;
                        for i in 0..cfg.dim {
                            moe_out[i] += weight * proj_out[i];
                        }
                    }
                }
                for i in 0..cfg.dim {
                    x[i] += moe_out[i];
                }
            } else {
                self.proj(&format!("blk.{layer}.ffn_gate.weight"), cfg.ffn_dim, cfg.dim, &x_norm, &mut gate)?;
                self.proj(&format!("blk.{layer}.ffn_up.weight"), cfg.ffn_dim, cfg.dim, &x_norm, &mut up)?;
                self.backend.swiglu(&gate, &up, &mut act)?;
                self.proj(&format!("blk.{layer}.ffn_down.weight"), cfg.dim, cfg.ffn_dim, &act, &mut proj_out)?;
                if let Ok(pfn) = self.tensor_f32(&format!("blk.{layer}.post_ffw_norm.weight")) {
                    let mut tmp = vec![0.0f32; cfg.dim];
                    self.backend.rmsnorm(&proj_out, &pfn, cfg.rms_norm_eps, &mut tmp)?;
                    proj_out.copy_from_slice(&tmp);
                }
                for i in 0..cfg.dim {
                    x[i] += proj_out[i];
                }
            }
        }

        let out_norm_w = self.tensor_f32("output_norm.weight")?;
        self.backend.rmsnorm(&x, &out_norm_w, cfg.rms_norm_eps, &mut x_norm)?;

        let lm_head_name = if self.gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.proj(lm_head_name, cfg.vocab_size, cfg.dim, &x_norm, &mut logits)?;
        if (cfg.logit_scale - 1.0).abs() > 1e-6 {
            for l in &mut logits {
                *l *= cfg.logit_scale;
            }
        }
        if let Some(cap) = cfg.final_logit_softcap {
            for l in &mut logits {
                *l = (*l / cap).tanh() * cap;
            }
        }
        Ok(logits)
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
        assert_eq!(sample_token(&logits, params, &mut s1), sample_token(&logits, params, &mut s2));
    }
}
