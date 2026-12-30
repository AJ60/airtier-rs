//! Exact `qwen35` (Qwen3.5 / Ternary-Bonsai-2.5) hybrid Gated-DeltaNet + partial-RoPE GQA engine.
//!
//! Reference: `llama.cpp-prism/src/models/qwen35.cpp`, `delta-net-base.cpp`, `llama-graph.cpp`.
//! Supports `prism.hadamard` v1 explicit-sign block Walsh-Hadamard transforms (including
//! `gdn_v_grouped` permutation for `.ssm_out.` and inverse lookup for `token_embd.weight`).
//! Keeps the compact full-attention `PagedKvCache` strictly in Tier 2 System RAM so available
//! GPU VRAM remains reserved for hot `Q2_0` / quantized weights.

use std::collections::{HashMap, HashSet};

use airtier_backend::{dequantize_row, iq_quants, matvec_q8k_parallel, ComputeBackend};
use airtier_format::{GgmlType, GgufFile, MetadataValue};
use airtier_kv::{KvPrecision, PagedKvCache, DEFAULT_BLOCK_SIZE};
use rayon::prelude::*;

use crate::{EngineError, EngineSnapshot, ForwardEngine, ModelConfig};

/// `prism.hadamard` v1 metadata & transforms.
#[derive(Debug, Clone)]
pub struct PrismHadamard {
    pub block_size: usize,
    pub signs_by_width: HashMap<usize, Vec<f32>>,
    pub forward_weights: HashSet<String>,
    pub inverse_weights: HashSet<String>,
    pub gdn_v_grouped: bool,
}

impl PrismHadamard {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Option<Self>, EngineError> {
        let Some(block_size) = gguf
            .metadata
            .get("prism.hadamard.block_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
        else {
            return Ok(None);
        };
        if block_size == 0 || !block_size.is_power_of_two() {
            return Err(EngineError::InvalidConfig(format!(
                "invalid prism.hadamard.block_size={block_size}"
            )));
        }

        let mut signs_by_width = HashMap::new();
        if let (Some(MetadataValue::Array(widths)), Some(MetadataValue::Array(values))) = (
            gguf.metadata.get("prism.hadamard.sign_widths"),
            gguf.metadata.get("prism.hadamard.sign_values"),
        ) {
            let mut off = 0usize;
            for wv in widths {
                let w = wv.as_u64().ok_or_else(|| {
                    EngineError::InvalidConfig("prism.hadamard.sign_widths entry not integer".into())
                })? as usize;
                if off + w > values.len() {
                    return Err(EngineError::InvalidConfig(format!(
                        "prism.hadamard.sign_values truncated at offset {off}+{w} > {}",
                        values.len()
                    )));
                }
                let mut sv = Vec::with_capacity(w);
                for item in &values[off..off + w] {
                    let s = match item {
                        MetadataValue::Int32(x) => *x as f32,
                        MetadataValue::Int8(x) => *x as f32,
                        MetadataValue::Int16(x) => *x as f32,
                        MetadataValue::Int64(x) => *x as f32,
                        MetadataValue::Uint32(x) => *x as f32,
                        MetadataValue::Float32(x) => *x,
                        other => {
                            return Err(EngineError::InvalidConfig(format!(
                                "unexpected prism.hadamard.sign_values element: {other:?}"
                            )))
                        }
                    };
                    sv.push(s);
                }
                signs_by_width.insert(w, sv);
                off += w;
            }
        }

        let str_set = |key: &str| -> HashSet<String> {
            match gguf.metadata.get(key) {
                Some(MetadataValue::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect(),
                _ => HashSet::new(),
            }
        };
        let forward_weights = str_set("prism.hadamard.weight_names");
        let inverse_weights = str_set("prism.hadamard.inverse_weight_names");
        let gdn_v_grouped = gguf
            .metadata
            .get("prism.hadamard.gdn_v_grouped")
            .and_then(|v| match v {
                MetadataValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);

        Ok(Some(Self {
            block_size,
            signs_by_width,
            forward_weights,
            inverse_weights,
            gdn_v_grouped,
        }))
    }

    #[inline]
    pub fn fwht_inplace(buf: &mut [f32], block_size: usize) {
        let scale = 1.0f32 / (block_size as f32).sqrt();
        for blk in buf.chunks_exact_mut(block_size) {
            let mut h = 1usize;
            while h < block_size {
                let step = h * 2;
                let mut i = 0usize;
                while i < block_size {
                    for j in i..i + h {
                        let u = blk[j];
                        let v = blk[j + h];
                        blk[j] = u + v;
                        blk[j + h] = u - v;
                    }
                    i += step;
                }
                h = step;
            }
            for v in blk.iter_mut() {
                *v *= scale;
            }
        }
    }

    /// Forward input rotation matching `llm_graph_context::build_lora_mm`:
    /// optional `[hd, nk, rep] -> [hd, rep, nk]` permute, then `* signs`, then `FWHT / sqrt(B)`.
    #[inline]
    pub fn apply_forward(
        &self,
        weight_name: &str,
        src: &[f32],
        dst: &mut [f32],
        gdn_geom: Option<(usize, usize, usize)>,
    ) {
        debug_assert_eq!(src.len(), dst.len());
        if !self.forward_weights.contains(weight_name) {
            dst.copy_from_slice(src);
            return;
        }
        if self.gdn_v_grouped && weight_name.contains(".ssm_out.") {
            if let Some((hd, nk, rep)) = gdn_geom {
                if rep > 1 && hd * nk * rep == src.len() {
                    // Tiled [hd, nk, rep] -> grouped [hd, rep, nk]
                    // src[(r * nk + k) * hd + d] -> dst[(k * rep + r) * hd + d]
                    for k in 0..nk {
                        for r in 0..rep {
                            let s_off = (r * nk + k) * hd;
                            let d_off = (k * rep + r) * hd;
                            dst[d_off..d_off + hd].copy_from_slice(&src[s_off..s_off + hd]);
                        }
                    }
                } else {
                    dst.copy_from_slice(src);
                }
            } else {
                dst.copy_from_slice(src);
            }
        } else {
            dst.copy_from_slice(src);
        }
        if let Some(signs) = self.signs_by_width.get(&dst.len()) {
            for (v, &s) in dst.iter_mut().zip(signs.iter()) {
                *v *= s;
            }
        }
        Self::fwht_inplace(dst, self.block_size);
    }

    /// Inverse lookup transform matching `llm_graph_context::build_embd_rows`:
    /// `h = signs * (H z)`.
    #[inline]
    pub fn apply_inverse(&self, weight_name: &str, buf: &mut [f32]) {
        if !self.inverse_weights.contains(weight_name) {
            return;
        }
        Self::fwht_inplace(buf, self.block_size);
        if let Some(signs) = self.signs_by_width.get(&buf.len()) {
            for (v, &s) in buf.iter_mut().zip(signs.iter()) {
                *v *= s;
            }
        }
    }
}

/// Qwen3.5 hyperparameters parsed from GGUF metadata.
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub base: ModelConfig,
    pub n_rot: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_head_dim: usize,
    pub ssm_n_k_heads: usize,
    pub ssm_n_v_heads: usize,
    pub ssm_inner_size: usize,
    pub ssm_conv_dim: usize,
    pub is_recr: Vec<bool>,
    pub kv_layer_map: Vec<Option<usize>>,
    pub n_full_attn_layers: usize,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let mut base = ModelConfig::from_gguf(gguf)?;
        let get_u64 = |key: &str| -> Result<usize, EngineError> {
            gguf.metadata
                .get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| EngineError::MissingMetadata(key.into()))
        };
        let nextn = gguf
            .metadata
            .get("qwen35.nextn_predict_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if nextn >= base.n_layers {
            return Err(EngineError::InvalidConfig(format!(
                "qwen35.nextn_predict_layers ({nextn}) >= block_count ({})",
                base.n_layers
            )));
        }
        let n_main = base.n_layers - nextn;
        base.n_layers = n_main;

        let n_rot = gguf
            .metadata
            .get("qwen35.rope.dimension_count")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(base.head_dim);
        let ssm_conv_kernel = get_u64("qwen35.ssm.conv_kernel")?;
        let ssm_head_dim = get_u64("qwen35.ssm.state_size")?;
        let ssm_n_k_heads = get_u64("qwen35.ssm.group_count")?;
        let ssm_n_v_heads = get_u64("qwen35.ssm.time_step_rank")?;
        let ssm_inner_size = get_u64("qwen35.ssm.inner_size")?;
        if ssm_n_k_heads == 0 || ssm_n_v_heads % ssm_n_k_heads != 0 {
            return Err(EngineError::InvalidConfig(format!(
                "bad GDN head counts: n_k={ssm_n_k_heads} n_v={ssm_n_v_heads}"
            )));
        }
        if ssm_inner_size != ssm_n_v_heads * ssm_head_dim {
            return Err(EngineError::InvalidConfig(format!(
                "ssm_inner_size ({ssm_inner_size}) != n_v*head_dim ({})",
                ssm_n_v_heads * ssm_head_dim
            )));
        }
        let ssm_conv_dim = 2 * ssm_n_k_heads * ssm_head_dim + ssm_inner_size;

        let is_recr: Vec<bool> = match gguf.metadata.get("qwen35.attention.recurrent_layers") {
            Some(MetadataValue::Array(arr)) if arr.len() >= n_main => arr[..n_main]
                .iter()
                .map(|v| match v {
                    MetadataValue::Bool(b) => *b,
                    other => other.as_u64().unwrap_or(0) != 0,
                })
                .collect(),
            _ => {
                let interval = gguf
                    .metadata
                    .get("qwen35.full_attention_interval")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4) as usize;
                (0..n_main)
                    .map(|i| interval > 0 && (i + 1) % interval != 0)
                    .collect()
            }
        };

        let mut kv_layer_map = Vec::with_capacity(n_main);
        let mut n_full_attn_layers = 0usize;
        for &r in &is_recr {
            if r {
                kv_layer_map.push(None);
            } else {
                kv_layer_map.push(Some(n_full_attn_layers));
                n_full_attn_layers += 1;
            }
        }

        Ok(Self {
            base,
            n_rot,
            ssm_conv_kernel,
            ssm_head_dim,
            ssm_n_k_heads,
            ssm_n_v_heads,
            ssm_inner_size,
            ssm_conv_dim,
            is_recr,
            kv_layer_map,
            n_full_attn_layers,
        })
    }
}

struct Qwen35LayerCache {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    // GDN-only
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_conv_w: Vec<f32>,
    ssm_norm: Vec<f32>,
    // Full-attn-only
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
}

fn load_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let bytes = gguf
        .tensor_bytes(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let n = info.dims.iter().product::<u64>() as usize;
    let mut out = vec![0.0f32; n];
    if info.ggml_type == GgmlType::F32 {
        for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        return Ok(out);
    }
    dequantize_row(info.ggml_type, bytes, &mut out)?;
    Ok(out)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Partial NeoX RoPE rotating only the first `n_rot` dims of each head (`[0..half]` paired with `[half..n_rot]`).
#[inline]
fn rope_neox_partial_inplace(vec: &mut [f32], head_dim: usize, n_rot: usize, pos: usize, theta: f32) {
    let rot = n_rot.min(head_dim);
    let half = rot / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f32;
    for head in vec.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f32) / (rot as f32));
            let angle = pos_f * freq;
            let (s, c) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
}

/// Inference engine for `qwen35` (Qwen3.5 / Ternary-Bonsai-2.5) hybrid models.
pub struct Qwen35Engine<'a, B: ComputeBackend> {
    gguf: &'a GgufFile,
    pub backend: B,
    pub qcfg: Qwen35Config,
    hadamard: Option<PrismHadamard>,
    output_norm: Vec<f32>,
    layers: Vec<Qwen35LayerCache>,
    /// Compact RAM-resident KV cache containing ONLY the full-attention layers (`16` instead of `64`).
    pub kv_cache: PagedKvCache,
    /// Per-layer Gated DeltaNet recurrent state `[head][v_idx * head_dim + k_idx]`, row-major for contiguous dot/axpy.
    ssm_states: Vec<Vec<f32>>,
    /// Per-layer causal conv1d ring history `[chan * (K-1) + t]`, oldest first.
    conv_states: Vec<Vec<f32>>,
    // Pre-allocated scratch buffers
    x: Vec<f32>,
    x_norm: Vec<f32>,
    x_had: Vec<f32>,
    sub_out: Vec<f32>,
    qkv: Vec<f32>,
    z: Vec<f32>,
    conv_out: Vec<f32>,
    alpha_raw: Vec<f32>,
    beta_raw: Vec<f32>,
    y_gdn: Vec<f32>,
    y_had: Vec<f32>,
    qg: Vec<f32>,
    q_full: Vec<f32>,
    k_full: Vec<f32>,
    v_full: Vec<f32>,
    gate_full: Vec<f32>,
    attn_out: Vec<f32>,
    k_tmp: Vec<f32>,
    v_tmp: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_had: Vec<f32>,
    logits: Vec<f32>,
    prof: bool,
}

fn get_tensor<'b>(gguf: &'b GgufFile, name: &str) -> Result<(&'b [u8], GgmlType), EngineError> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let data = gguf
        .tensor_bytes(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    Ok((data, info.ggml_type))
}

#[inline]
fn hadamard_fwd(
    had: &Option<PrismHadamard>,
    name: &str,
    src: &[f32],
    dst: &mut [f32],
    gdn_geom: Option<(usize, usize, usize)>,
) {
    if let Some(h) = had {
        h.apply_forward(name, src, dst, gdn_geom);
    } else {
        dst.copy_from_slice(src);
    }
}

impl<'a, B: ComputeBackend> Qwen35Engine<'a, B> {
    pub fn new(
        gguf: &'a GgufFile,
        backend: B,
        max_ctx: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, EngineError> {
        let qcfg = Qwen35Config::from_gguf(gguf)?;
        let hadamard = PrismHadamard::from_gguf(gguf)?;
        let cfg = &qcfg.base;

        let output_norm = load_f32_tensor(gguf, "output_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut ssm_states = Vec::with_capacity(cfg.n_layers);
        let mut conv_states = Vec::with_capacity(cfg.n_layers);

        for l in 0..cfg.n_layers {
            let attn_norm = load_f32_tensor(gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let post_attention_norm =
                load_f32_tensor(gguf, &format!("blk.{l}.post_attention_norm.weight"))?;
            if qcfg.is_recr[l] {
                let ssm_a = load_f32_tensor(gguf, &format!("blk.{l}.ssm_a"))?;
                let ssm_dt = load_f32_tensor(gguf, &format!("blk.{l}.ssm_dt.bias"))?;
                let ssm_conv_w = load_f32_tensor(gguf, &format!("blk.{l}.ssm_conv1d.weight"))?;
                let ssm_norm = load_f32_tensor(gguf, &format!("blk.{l}.ssm_norm.weight"))?;
                layers.push(Qwen35LayerCache {
                    attn_norm,
                    post_attention_norm,
                    ssm_a,
                    ssm_dt,
                    ssm_conv_w,
                    ssm_norm,
                    attn_q_norm: Vec::new(),
                    attn_k_norm: Vec::new(),
                });
                let st_len = qcfg.ssm_n_v_heads * qcfg.ssm_head_dim * qcfg.ssm_head_dim;
                ssm_states.push(vec![0.0f32; st_len]);
                conv_states.push(vec![0.0f32; qcfg.ssm_conv_dim * (qcfg.ssm_conv_kernel - 1)]);
            } else {
                let attn_q_norm = load_f32_tensor(gguf, &format!("blk.{l}.attn_q_norm.weight"))?;
                let attn_k_norm = load_f32_tensor(gguf, &format!("blk.{l}.attn_k_norm.weight"))?;
                layers.push(Qwen35LayerCache {
                    attn_norm,
                    post_attention_norm,
                    ssm_a: Vec::new(),
                    ssm_dt: Vec::new(),
                    ssm_conv_w: Vec::new(),
                    ssm_norm: Vec::new(),
                    attn_q_norm,
                    attn_k_norm,
                });
                ssm_states.push(Vec::new());
                conv_states.push(Vec::new());
            }
        }

        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_cache = PagedKvCache::new(
            qcfg.n_full_attn_layers.max(1),
            kv_dim,
            max_ctx + DEFAULT_BLOCK_SIZE,
            DEFAULT_BLOCK_SIZE,
            kv_precision,
        );

        let eng = Self {
            gguf,
            backend,
            hadamard,
            output_norm,
            layers,
            kv_cache,
            ssm_states,
            conv_states,
            x: vec![0.0f32; cfg.dim],
            x_norm: vec![0.0f32; cfg.dim],
            x_had: vec![0.0f32; cfg.dim],
            sub_out: vec![0.0f32; cfg.dim],
            qkv: vec![0.0f32; qcfg.ssm_conv_dim],
            z: vec![0.0f32; qcfg.ssm_inner_size],
            conv_out: vec![0.0f32; qcfg.ssm_conv_dim],
            alpha_raw: vec![0.0f32; qcfg.ssm_n_v_heads],
            beta_raw: vec![0.0f32; qcfg.ssm_n_v_heads],
            y_gdn: vec![0.0f32; qcfg.ssm_inner_size],
            y_had: vec![0.0f32; qcfg.ssm_inner_size.max(q_dim)],
            qg: vec![0.0f32; q_dim * 2],
            q_full: vec![0.0f32; q_dim],
            k_full: vec![0.0f32; kv_dim],
            v_full: vec![0.0f32; kv_dim],
            gate_full: vec![0.0f32; q_dim],
            attn_out: vec![0.0f32; q_dim],
            k_tmp: vec![0.0f32; kv_dim],
            v_tmp: vec![0.0f32; kv_dim],
            ffn_gate: vec![0.0f32; cfg.ffn_dim],
            ffn_up: vec![0.0f32; cfg.ffn_dim],
            ffn_act: vec![0.0f32; cfg.ffn_dim],
            ffn_had: vec![0.0f32; cfg.ffn_dim],
            logits: vec![0.0f32; cfg.vocab_size],
            prof: std::env::var("AIRTIER_Q35_PROF").is_ok(),
            qcfg,
        };
        eng.prepin_vram();
        Ok(eng)
    }

    /// Pre-pin contiguous trunk projections into GPU VRAM up to the backend budget so
    /// startup reports exact resident MiB and CPU-tier layers use `Q8_K` AVX2 cleanly.
    fn prepin_vram(&self) {
        if self.backend.remaining_vram_bytes() == 0 {
            return;
        }
        for l in 0..self.qcfg.base.n_layers {
            let names: Vec<String> = if self.qcfg.is_recr[l] {
                vec![
                    format!("blk.{l}.attn_qkv.weight"),
                    format!("blk.{l}.attn_gate.weight"),
                    format!("blk.{l}.ssm_out.weight"),
                    format!("blk.{l}.ffn_gate.weight"),
                    format!("blk.{l}.ffn_up.weight"),
                    format!("blk.{l}.ffn_down.weight"),
                ]
            } else {
                vec![
                    format!("blk.{l}.attn_q.weight"),
                    format!("blk.{l}.attn_k.weight"),
                    format!("blk.{l}.attn_v.weight"),
                    format!("blk.{l}.attn_output.weight"),
                    format!("blk.{l}.ffn_gate.weight"),
                    format!("blk.{l}.ffn_up.weight"),
                    format!("blk.{l}.ffn_down.weight"),
                ]
            };
            for n in &names {
                if let Some(bytes) = self.gguf.tensor_bytes(n) {
                    if !self.backend.cache_weight_if_fits(bytes) {
                        return;
                    }
                }
            }
        }
        if let Some(bytes) = self.gguf.tensor_bytes("output.weight") {
            let _ = self.backend.cache_weight_if_fits(bytes);
        }
    }

    pub fn reset_session(&mut self) {
        for s in &mut self.ssm_states {
            s.fill(0.0);
        }
        for c in &mut self.conv_states {
            c.fill(0.0);
        }
    }

    pub fn release_kv_blocks(&mut self, block_table: &mut Vec<usize>) {
        for b in block_table.drain(..) {
            self.kv_cache.release_block(b);
        }
    }

    pub fn kv_stats(&self) -> (usize, usize, usize, usize) {
        (
            self.kv_cache.prefix_hits,
            self.kv_cache.prefix_misses,
            self.kv_cache.allocated_blocks(),
            self.kv_cache.active_leases(),
        )
    }

    fn embed_token(&mut self, token_id: u32) -> Result<(), EngineError> {
        let info = self
            .gguf
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
        let data = self
            .gguf
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;
        let dim = self.qcfg.base.dim;
        let (bs, bb) = info.ggml_type.block_layout();
        if dim as u64 % bs != 0 {
            return Err(EngineError::UnsupportedType(info.ggml_type));
        }
        let row_bytes = ((dim as u64 / bs) * bb) as usize;
        let off = (token_id as usize)
            .checked_mul(row_bytes)
            .ok_or_else(|| EngineError::InvalidConfig("token_id overflow".into()))?;
        if off + row_bytes > data.len() {
            return Err(EngineError::InvalidConfig(format!(
                "token_id {token_id} out of range for token_embd.weight"
            )));
        }
        dequantize_row(info.ggml_type, &data[off..off + row_bytes], &mut self.x)?;
        if let Some(ref had) = self.hadamard {
            had.apply_inverse("token_embd.weight", &mut self.x);
        }
        Ok(())
    }

    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let prof = self.prof;
        let t_tok = std::time::Instant::now();
        let mut t_qkv_ns = 0u128;
        let mut t_gdn_ns = 0u128;
        let mut t_attn_ns = 0u128;
        let mut t_ffn_ns = 0u128;
        let mut t_had_ns = 0u128;
        let mut t_norm_ns = 0u128;
        self.embed_token(token_id)?;

        let dim = self.qcfg.base.dim;
        let ffn_dim = self.qcfg.base.ffn_dim;
        let n_heads = self.qcfg.base.n_heads;
        let n_kv_heads = self.qcfg.base.n_kv_heads;
        let head_dim = self.qcfg.base.head_dim;
        let n_rot = self.qcfg.n_rot;
        let rope_theta = self.qcfg.base.rope_theta;
        let eps = self.qcfg.base.rms_norm_eps;
        let kv_group = n_heads / n_kv_heads;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let g_hd = self.qcfg.ssm_head_dim;
        let g_nk = self.qcfg.ssm_n_k_heads;
        let g_nv = self.qcfg.ssm_n_v_heads;
        let g_rep = g_nv / g_nk;
        let g_k = self.qcfg.ssm_conv_kernel;
        let g_hist = g_k - 1;
        let g_cdim = self.qcfg.ssm_conv_dim;
        let g_inner = self.qcfg.ssm_inner_size;
        let g_geom = Some((g_hd, g_nk, g_rep));

        for l in 0..self.qcfg.base.n_layers {
            let tn = std::time::Instant::now();
            self.backend
                .rmsnorm(&self.x, &self.layers[l].attn_norm, eps, &mut self.x_norm)?;
            if prof { t_norm_ns += tn.elapsed().as_nanos(); }

            if self.qcfg.is_recr[l] {
                let qkv_name = format!("blk.{l}.attn_qkv.weight");
                let gate_name = format!("blk.{l}.attn_gate.weight");
                let alpha_name = format!("blk.{l}.ssm_alpha.weight");
                let beta_name = format!("blk.{l}.ssm_beta.weight");
                let ssm_out_name = format!("blk.{l}.ssm_out.weight");

                let th = std::time::Instant::now();
                hadamard_fwd(&self.hadamard, &qkv_name, &self.x_norm, &mut self.x_had, None);
                if prof { t_had_ns += th.elapsed().as_nanos(); }
                let (w_qkv, ty_qkv) = get_tensor(self.gguf, &qkv_name)?;
                let (w_gate, ty_gate) = get_tensor(self.gguf, &gate_name)?;
                let (w_alpha, ty_alpha) = get_tensor(self.gguf, &alpha_name)?;
                let (w_beta, ty_beta) = get_tensor(self.gguf, &beta_name)?;

                let tq = std::time::Instant::now();
                let same_had = self
                    .hadamard
                    .as_ref()
                    .map(|h| {
                        h.forward_weights.contains(&qkv_name)
                            == h.forward_weights.contains(&gate_name)
                    })
                    .unwrap_or(true);
                if same_had {
                    if let Some(res) = self.backend.try_matvec_cached(w_qkv, ty_qkv, g_cdim, dim, &self.x_had, &mut self.qkv) {
                        res?;
                        if let Some(r2) = self.backend.try_matvec_cached(w_gate, ty_gate, g_inner, dim, &self.x_had, &mut self.z) {
                            r2?;
                        } else {
                            let y = iq_quants::quantize_row_q8_k(&self.x_had);
                            matvec_q8k_parallel(w_gate, ty_gate, g_inner, dim, &self.x_had, &y, &mut self.z)?;
                        }
                    } else {
                        let y = iq_quants::quantize_row_q8_k(&self.x_had);
                        matvec_q8k_parallel(w_qkv, ty_qkv, g_cdim, dim, &self.x_had, &y, &mut self.qkv)?;
                        if let Some(r2) = self.backend.try_matvec_cached(w_gate, ty_gate, g_inner, dim, &self.x_had, &mut self.z) {
                            r2?;
                        } else {
                            matvec_q8k_parallel(w_gate, ty_gate, g_inner, dim, &self.x_had, &y, &mut self.z)?;
                        }
                    }
                } else {
                    if let Some(res) = self.backend.try_matvec_cached(w_qkv, ty_qkv, g_cdim, dim, &self.x_had, &mut self.qkv) {
                        res?;
                    } else {
                        let y = iq_quants::quantize_row_q8_k(&self.x_had);
                        matvec_q8k_parallel(w_qkv, ty_qkv, g_cdim, dim, &self.x_had, &y, &mut self.qkv)?;
                    }
                    let mut z_in = vec![0.0f32; dim];
                    hadamard_fwd(&self.hadamard, &gate_name, &self.x_norm, &mut z_in, None);
                    if let Some(res) = self.backend.try_matvec_cached(w_gate, ty_gate, g_inner, dim, &z_in, &mut self.z) {
                        res?;
                    } else {
                        let y = iq_quants::quantize_row_q8_k(&z_in);
                        matvec_q8k_parallel(w_gate, ty_gate, g_inner, dim, &z_in, &y, &mut self.z)?;
                    }
                }

                // `ssm_alpha` and `ssm_beta` are small F32 projections on the unrotated `x_norm`.
                self.backend
                    .matvec(w_alpha, ty_alpha, g_nv, dim, &self.x_norm, &mut self.alpha_raw)?;
                self.backend
                    .matvec(w_beta, ty_beta, g_nv, dim, &self.x_norm, &mut self.beta_raw)?;
                if prof { t_qkv_ns += tq.elapsed().as_nanos(); }
                let tg = std::time::Instant::now();

                // Causal depthwise conv1d + SiLU over [conv_history, qkv]
                let conv_w = &self.layers[l].ssm_conv_w;
                let conv_st = &mut self.conv_states[l];
                let qkv_cur = &self.qkv;
                let conv_out = &mut self.conv_out;
                conv_out
                    .par_iter_mut()
                    .zip(conv_st.par_chunks_exact_mut(g_hist))
                    .enumerate()
                    .for_each(|(c, (out_c, hist))| {
                        let cw = &conv_w[c * g_k..(c + 1) * g_k];
                        let mut acc = 0.0f32;
                        for k in 0..g_hist {
                            acc += hist[k] * cw[k];
                        }
                        let cur = qkv_cur[c];
                        acc += cur * cw[g_hist];
                        *out_c = silu(acc);
                        for k in 0..g_hist - 1 {
                            hist[k] = hist[k + 1];
                        }
                        if g_hist > 0 {
                            hist[g_hist - 1] = cur;
                        }
                    });

                // Joint view offsets: Q = [0 .. g_nk*g_hd], K = [g_nk*g_hd .. 2*g_nk*g_hd], V = [2*g_nk*g_hd ..]
                let k_off = g_nk * g_hd;
                let v_off = 2 * g_nk * g_hd;

                // Per-head L2-normalize Q and K (scale Q by 1/sqrt(head_dim) per delta-net-base.cpp:319)
                let q_scale = 1.0f32 / (g_hd as f32).sqrt();
                for kh in 0..g_nk {
                    let qs = &mut self.conv_out[kh * g_hd..(kh + 1) * g_hd];
                    let qn = (qs.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    let qs_fac = q_scale / qn;
                    for v in qs.iter_mut() {
                        *v *= qs_fac;
                    }
                    let ks = &mut self.conv_out[k_off + kh * g_hd..k_off + (kh + 1) * g_hd];
                    let kn = (ks.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    let ks_fac = 1.0 / kn;
                    for v in ks.iter_mut() {
                        *v *= ks_fac;
                    }
                }

                // Parallel single-pass Gated DeltaNet rank-1 update + gated RMSNorm (`kh = h % g_nk` matches `ggml_repeat_4d`).
                let q_all = &self.conv_out[0..k_off];
                let k_all = &self.conv_out[k_off..v_off];
                let v_all = &self.conv_out[v_off..v_off + g_inner];
                let z_all = &self.z;
                let ssm_a = &self.layers[l].ssm_a;
                let ssm_dt = &self.layers[l].ssm_dt;
                let ssm_norm = &self.layers[l].ssm_norm;
                let alpha_raw = &self.alpha_raw;
                let beta_raw = &self.beta_raw;
                let st_all = &mut self.ssm_states[l];
                let y_out = &mut self.y_gdn;

                st_all
                    .par_chunks_exact_mut(g_hd * g_hd)
                    .zip(y_out.par_chunks_exact_mut(g_hd))
                    .enumerate()
                    .for_each(|(h, (st, yh))| {
                        let kh = h % g_nk;
                        let qh = &q_all[kh * g_hd..(kh + 1) * g_hd];
                        let kh_v = &k_all[kh * g_hd..(kh + 1) * g_hd];
                        let vh = &v_all[h * g_hd..(h + 1) * g_hd];
                        let zh = &z_all[h * g_hd..(h + 1) * g_hd];

                        let g_exp = (ssm_a[h] * softplus(alpha_raw[h] + ssm_dt[h])).exp();
                        let beta = sigmoid(beta_raw[h]);

                        // Single pass over each row j of S[j][0..g_hd]: decay, dot(S,k), rank-1 update, dot(S,q).
                        let mut sum_sq = 0.0f32;
                        for j in 0..g_hd {
                            let row = &mut st[j * g_hd..(j + 1) * g_hd];
                            let mut sk = 0.0f32;
                            for i in 0..g_hd {
                                let v = row[i] * g_exp;
                                row[i] = v;
                                sk += v * kh_v[i];
                            }
                            let delta = beta * (vh[j] - sk);
                            let mut o = 0.0f32;
                            for i in 0..g_hd {
                                let v = row[i] + kh_v[i] * delta;
                                row[i] = v;
                                o += v * qh[i];
                            }
                            yh[j] = o;
                            sum_sq += o * o;
                        }
                        let inv_rms = 1.0f32 / (sum_sq / (g_hd as f32) + eps).sqrt();
                        for j in 0..g_hd {
                            yh[j] = yh[j] * inv_rms * ssm_norm[j] * silu(zh[j]);
                        }
                    });
                if prof { t_gdn_ns += tg.elapsed().as_nanos(); }

                let th = std::time::Instant::now();
                hadamard_fwd(
                    &self.hadamard,
                    &ssm_out_name,
                    &self.y_gdn,
                    &mut self.y_had[..g_inner],
                    g_geom,
                );
                if prof { t_had_ns += th.elapsed().as_nanos(); }
                let tq = std::time::Instant::now();
                let (w_out, ty_out) = get_tensor(self.gguf, &ssm_out_name)?;
                if let Some(res) = self.backend.try_matvec_cached(
                    w_out,
                    ty_out,
                    dim,
                    g_inner,
                    &self.y_had[..g_inner],
                    &mut self.sub_out,
                ) {
                    res?;
                } else {
                    let y = iq_quants::quantize_row_q8_k(&self.y_had[..g_inner]);
                    matvec_q8k_parallel(
                        w_out,
                        ty_out,
                        dim,
                        g_inner,
                        &self.y_had[..g_inner],
                        &y,
                        &mut self.sub_out,
                    )?;
                }
                if prof { t_qkv_ns += tq.elapsed().as_nanos(); }
            } else {
                let ta = std::time::Instant::now();
                let q_name = format!("blk.{l}.attn_q.weight");
                let k_name = format!("blk.{l}.attn_k.weight");
                let v_name = format!("blk.{l}.attn_v.weight");
                let o_name = format!("blk.{l}.attn_output.weight");

                hadamard_fwd(&self.hadamard, &q_name, &self.x_norm, &mut self.x_had, None);
                let (w_q, ty_q) = get_tensor(self.gguf, &q_name)?;
                let (w_k, ty_k) = get_tensor(self.gguf, &k_name)?;
                let (w_v, ty_v) = get_tensor(self.gguf, &v_name)?;
                if let Some(res) = self.backend.try_matvec_cached(w_q, ty_q, q_dim * 2, dim, &self.x_had, &mut self.qg) {
                    res?;
                    if let Some(r2) = self.backend.try_matvec_cached(w_k, ty_k, kv_dim, dim, &self.x_had, &mut self.k_full) {
                        r2?;
                    } else {
                        let y = iq_quants::quantize_row_q8_k(&self.x_had);
                        matvec_q8k_parallel(w_k, ty_k, kv_dim, dim, &self.x_had, &y, &mut self.k_full)?;
                    }
                    if let Some(r3) = self.backend.try_matvec_cached(w_v, ty_v, kv_dim, dim, &self.x_had, &mut self.v_full) {
                        r3?;
                    } else {
                        let y = iq_quants::quantize_row_q8_k(&self.x_had);
                        matvec_q8k_parallel(w_v, ty_v, kv_dim, dim, &self.x_had, &y, &mut self.v_full)?;
                    }
                } else {
                    let y = iq_quants::quantize_row_q8_k(&self.x_had);
                    matvec_q8k_parallel(w_q, ty_q, q_dim * 2, dim, &self.x_had, &y, &mut self.qg)?;
                    if let Some(r2) = self.backend.try_matvec_cached(w_k, ty_k, kv_dim, dim, &self.x_had, &mut self.k_full) {
                        r2?;
                    } else {
                        matvec_q8k_parallel(w_k, ty_k, kv_dim, dim, &self.x_had, &y, &mut self.k_full)?;
                    }
                    if let Some(r3) = self.backend.try_matvec_cached(w_v, ty_v, kv_dim, dim, &self.x_had, &mut self.v_full) {
                        r3?;
                    } else {
                        matvec_q8k_parallel(w_v, ty_v, kv_dim, dim, &self.x_had, &y, &mut self.v_full)?;
                    }
                }

                // Split interleaved per-head [head_dim Q, head_dim gate] from `attn_q`.
                for h in 0..n_heads {
                    let s = h * head_dim * 2;
                    let d = h * head_dim;
                    self.q_full[d..d + head_dim].copy_from_slice(&self.qg[s..s + head_dim]);
                    self.gate_full[d..d + head_dim]
                        .copy_from_slice(&self.qg[s + head_dim..s + head_dim * 2]);
                }

                // Per-head Q/K RMSNorm.
                let qn = &self.layers[l].attn_q_norm;
                for h in 0..n_heads {
                    let hs = &mut self.q_full[h * head_dim..(h + 1) * head_dim];
                    let rms = (hs.iter().map(|v| v * v).sum::<f32>() / (head_dim as f32) + eps).sqrt();
                    let inv = 1.0 / rms;
                    for (v, &w) in hs.iter_mut().zip(qn.iter()) {
                        *v = *v * inv * w;
                    }
                }
                let kn = &self.layers[l].attn_k_norm;
                for h in 0..n_kv_heads {
                    let hs = &mut self.k_full[h * head_dim..(h + 1) * head_dim];
                    let rms = (hs.iter().map(|v| v * v).sum::<f32>() / (head_dim as f32) + eps).sqrt();
                    let inv = 1.0 / rms;
                    for (v, &w) in hs.iter_mut().zip(kn.iter()) {
                        *v = *v * inv * w;
                    }
                }

                // Partial NeoX RoPE on first `n_rot` dims.
                rope_neox_partial_inplace(&mut self.q_full, head_dim, n_rot, pos, rope_theta);
                rope_neox_partial_inplace(&mut self.k_full, head_dim, n_rot, pos, rope_theta);

                let kv_idx = self.qcfg.kv_layer_map[l].expect("full attention layer must have kv index");
                self.kv_cache
                    .write_kv(block_table, kv_idx, pos, &self.k_full, &self.v_full)?;

                // Single-decode GQA reading each cached K/V row once per token position.
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let att_len = pos + 1;
                let mut scores = vec![0.0f32; n_heads * att_len];
                for t in 0..att_len {
                    self.kv_cache.read_k(block_table, kv_idx, t, &mut self.k_tmp)?;
                    for h in 0..n_heads {
                        let kv_h = h / kv_group;
                        let qh = &self.q_full[h * head_dim..(h + 1) * head_dim];
                        let kh = &self.k_tmp[kv_h * head_dim..(kv_h + 1) * head_dim];
                        let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum();
                        scores[h * att_len + t] = dot * scale;
                    }
                }
                for h in 0..n_heads {
                    self.backend
                        .softmax(&mut scores[h * att_len..(h + 1) * att_len]);
                }
                self.attn_out.fill(0.0);
                for t in 0..att_len {
                    self.kv_cache.read_v(block_table, kv_idx, t, &mut self.v_tmp)?;
                    for h in 0..n_heads {
                        let w = scores[h * att_len + t];
                        if w > 0.0 {
                            let kv_h = h / kv_group;
                            let vh = &self.v_tmp[kv_h * head_dim..(kv_h + 1) * head_dim];
                            let oh = &mut self.attn_out[h * head_dim..(h + 1) * head_dim];
                            for (o, &v) in oh.iter_mut().zip(vh.iter()) {
                                *o += w * v;
                            }
                        }
                    }
                }
                // Output gate: attn_out *= sigmoid(gate)
                for (o, &g) in self.attn_out.iter_mut().zip(self.gate_full.iter()) {
                    *o *= sigmoid(g);
                }

                hadamard_fwd(&self.hadamard, &o_name, &self.attn_out, &mut self.y_had[..q_dim], None);
                let (w_o, ty_o) = get_tensor(self.gguf, &o_name)?;
                if let Some(res) = self.backend.try_matvec_cached(
                    w_o,
                    ty_o,
                    dim,
                    q_dim,
                    &self.y_had[..q_dim],
                    &mut self.sub_out,
                ) {
                    res?;
                } else {
                    let y = iq_quants::quantize_row_q8_k(&self.y_had[..q_dim]);
                    matvec_q8k_parallel(
                        w_o,
                        ty_o,
                        dim,
                        q_dim,
                        &self.y_had[..q_dim],
                        &y,
                        &mut self.sub_out,
                    )?;
                }
                if prof { t_attn_ns += ta.elapsed().as_nanos(); }
            }

            // Residual after attention / GDN
            for (x, &s) in self.x.iter_mut().zip(self.sub_out.iter()) {
                *x += s;
            }

            // Post-attention RMSNorm + SwiGLU FFN
            self.backend.rmsnorm(
                &self.x,
                &self.layers[l].post_attention_norm,
                eps,
                &mut self.x_norm,
            )?;
            let tf = std::time::Instant::now();
            let fg_name = format!("blk.{l}.ffn_gate.weight");
            let fu_name = format!("blk.{l}.ffn_up.weight");
            let fd_name = format!("blk.{l}.ffn_down.weight");
            hadamard_fwd(&self.hadamard, &fg_name, &self.x_norm, &mut self.x_had, None);
            let (w_fg, ty_fg) = get_tensor(self.gguf, &fg_name)?;
            let (w_fu, ty_fu) = get_tensor(self.gguf, &fu_name)?;
            if let Some(res) = self.backend.try_matvec_cached(w_fg, ty_fg, ffn_dim, dim, &self.x_had, &mut self.ffn_gate) {
                res?;
                if let Some(r2) = self.backend.try_matvec_cached(w_fu, ty_fu, ffn_dim, dim, &self.x_had, &mut self.ffn_up) {
                    r2?;
                } else {
                    let y = iq_quants::quantize_row_q8_k(&self.x_had);
                    matvec_q8k_parallel(w_fu, ty_fu, ffn_dim, dim, &self.x_had, &y, &mut self.ffn_up)?;
                }
            } else {
                let y = iq_quants::quantize_row_q8_k(&self.x_had);
                matvec_q8k_parallel(w_fg, ty_fg, ffn_dim, dim, &self.x_had, &y, &mut self.ffn_gate)?;
                if let Some(r2) = self.backend.try_matvec_cached(w_fu, ty_fu, ffn_dim, dim, &self.x_had, &mut self.ffn_up) {
                    r2?;
                } else {
                    matvec_q8k_parallel(w_fu, ty_fu, ffn_dim, dim, &self.x_had, &y, &mut self.ffn_up)?;
                }
            }
            self.backend
                .swiglu(&self.ffn_gate, &self.ffn_up, &mut self.ffn_act)?;

            hadamard_fwd(&self.hadamard, &fd_name, &self.ffn_act, &mut self.ffn_had, None);
            let (w_fd, ty_fd) = get_tensor(self.gguf, &fd_name)?;
            if let Some(res) = self.backend.try_matvec_cached(w_fd, ty_fd, dim, ffn_dim, &self.ffn_had, &mut self.sub_out) {
                res?;
            } else {
                let y = iq_quants::quantize_row_q8_k(&self.ffn_had);
                matvec_q8k_parallel(w_fd, ty_fd, dim, ffn_dim, &self.ffn_had, &y, &mut self.sub_out)?;
            }
            if prof { t_ffn_ns += tf.elapsed().as_nanos(); }
            for (x, &s) in self.x.iter_mut().zip(self.sub_out.iter()) {
                *x += s;
            }
        }

        // Final norm + LM head
        let tl = std::time::Instant::now();
        self.backend
            .rmsnorm(&self.x, &self.output_norm, eps, &mut self.x_norm)?;
        hadamard_fwd(&self.hadamard, "output.weight", &self.x_norm, &mut self.x_had, None);
        let (w_lm, ty_lm) = get_tensor(self.gguf, "output.weight")?;
        if let Some(res) = self.backend.try_matvec_cached(
            w_lm,
            ty_lm,
            self.qcfg.base.vocab_size,
            dim,
            &self.x_had,
            &mut self.logits,
        ) {
            res?;
        } else {
            let y = iq_quants::quantize_row_q8_k(&self.x_had);
            matvec_q8k_parallel(
                w_lm,
                ty_lm,
                self.qcfg.base.vocab_size,
                dim,
                &self.x_had,
                &y,
                &mut self.logits,
            )?;
        }
        if prof {
            let t_lm_ms = tl.elapsed().as_secs_f64() * 1000.0;
            let tot_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[q35-prof pos={pos}] tot={tot_ms:.1}ms | gdn_mv={:.1}ms gdn_rec={:.1}ms attn={:.1}ms ffn={:.1}ms lm={t_lm_ms:.1}ms had={:.1}ms norm={:.1}ms",
                t_qkv_ns as f64 / 1e6,
                t_gdn_ns as f64 / 1e6,
                t_attn_ns as f64 / 1e6,
                t_ffn_ns as f64 / 1e6,
                t_had_ns as f64 / 1e6,
                t_norm_ns as f64 / 1e6,
            );
        }

        Ok(self.logits.clone())
    }
}

impl<'a, B: ComputeBackend> ForwardEngine for Qwen35Engine<'a, B> {
    fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        Qwen35Engine::forward_token(self, block_table, token_id, pos)
    }
    fn config(&self) -> &ModelConfig {
        &self.qcfg.base
    }
    fn kv_allocated_blocks(&self) -> usize {
        self.kv_cache.allocated_blocks()
    }
    fn snapshot_state(&self) -> Option<EngineSnapshot> {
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
    }
    fn reset_session(&mut self) {
        Qwen35Engine::reset_session(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prism_hadamard_roundtrip() {
        let block = 1024usize;
        let width = 5120usize;
        let signs: Vec<f32> = (0..width).map(|i| if (i * 7 + 3) % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let mut signs_by_width = HashMap::new();
        signs_by_width.insert(width, signs);
        let mut fwd = HashSet::new();
        fwd.insert("blk.0.attn_qkv.weight".into());
        let mut inv = HashSet::new();
        inv.insert("token_embd.weight".into());
        let h = PrismHadamard {
            block_size: block,
            signs_by_width,
            forward_weights: fwd,
            inverse_weights: inv,
            gdn_v_grouped: true,
        };
        let x: Vec<f32> = (0..width).map(|i| ((i as f32) * 0.013).sin()).collect();
        let mut y = vec![0.0f32; width];
        h.apply_forward("blk.0.attn_qkv.weight", &x, &mut y, None);
        h.apply_inverse("token_embd.weight", &mut y);
        let max_err = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "roundtrip max_err={max_err}");
    }

    #[test]
    fn gdn_v_grouped_permute_exact() {
        let (hd, nk, rep) = (2usize, 3usize, 2usize);
        let n = hd * nk * rep;
        let mut signs_by_width = HashMap::new();
        signs_by_width.insert(n, vec![1.0f32; n]);
        let mut fwd = HashSet::new();
        fwd.insert("blk.0.ssm_out.weight".into());
        let h = PrismHadamard {
            block_size: 1,
            signs_by_width,
            forward_weights: fwd,
            inverse_weights: HashSet::new(),
            gdn_v_grouped: true,
        };
        // Tiled input ordered by (r, k, d):
        let src: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let mut dst = vec![0.0f32; n];
        h.apply_forward("blk.0.ssm_out.weight", &src, &mut dst, Some((hd, nk, rep)));
        // Grouped output ordered by (k, r, d):
        // k=0: (r=0,k=0)=[0,1], (r=1,k=0)=[6,7]
        // k=1: (r=0,k=1)=[2,3], (r=1,k=1)=[8,9]
        // k=2: (r=0,k=2)=[4,5], (r=1,k=2)=[10,11]
        assert_eq!(dst, vec![0.0, 1.0, 6.0, 7.0, 2.0, 3.0, 8.0, 9.0, 4.0, 5.0, 10.0, 11.0]);
    }
}
