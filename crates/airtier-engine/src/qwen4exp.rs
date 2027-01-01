//! Config and forward-pass engine for `qwen4exp` (Qwen4-Exp / Qwen4-35B-A3B / Qwen3.8-Flash-Next).
//!
//! Reference implementation: `ggml-org/llama.cpp/src/models/qwen4exp.cpp` and `delta-net-base.cpp`.
//! Key architectural components:
//! - Hyper-Connections (HC): `n_hc` parallel residual streams `[dim, n_hc]`, grouped RMSNorm,
//!   fused `hc_*_down_inject` (`[hc_dim, low_rank + n_hc]`), `lo_inject /= n_hc`,
//!   `gate = up @ silu(lo)`, `mixed = mean_c(xn[c] * sigmoid(gate[c]))`,
//!   `combine: res[c] += cur * (2 * sigmoid(inject[c]))`.
//! - Per-Layer Embeddings (PLE): host n-gram hash (`xor_j ctx[j] * mult[j]`, EOS resets window),
//!   gated value injection (`sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))`), grouped RMSNorm,
//!   dilated causal depthwise conv1d (`dil = ple_ngram_size`) + SiLU.
//! - Fused Gated-DeltaNet (GDN): `attn_qkv_gate`, `ssm_beta_alpha`, causal conv1d + SiLU,
//!   L2-normed Q/K (`eps = 1e-6`), `repeat_interleave(n_v_heads / n_k_heads)`,
//!   **sigmoid** output gate (not SiLU!) with RMSNorm.
//! - Full / Qwen Sparse Attention (QSA): `[q | gate]` interleaved per head, per-head Q/K RMSNorm,
//!   partial NeoX RoPE (`rope_dim = 64`), exact causal attention for `seq_len <= indexer_top_k`,
//!   pooled-key lightning indexer top-K selection when `seq_len > indexer_top_k`.
//! - 256-expert SwiGLU MoE + sigmoid-gated SwiGLU shared expert (`ffn_gate_inp_shexp`).
//! - Output head: final HC mixer (`hc_head_*`) replaces `output_norm`.

use crate::{rope_neox_inplace, EngineError, EngineSnapshot, ForwardEngine, ModelConfig};
use airtier_backend::{iq_quants, ComputeBackend, CpuBackend};
use airtier_format::{GgmlType, GgufFile, MetadataValue};
use airtier_kv::{KvPrecision, PagedKvCache};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4ExpConfig {
    pub n_layers: usize,
    pub nextn_predict_layers: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub n_hc: usize,
    pub hc_low_rank: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub expert_weights_scale: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    pub indexer_heads: usize,
    pub indexer_key_len: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<usize>,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_dim: usize,
    pub ple_eos_token_id: u64,
    pub ple_image_token_id: u64,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub recurrent_layers: Vec<bool>,
}

impl Qwen4ExpConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Option<Self> {
        let arch = gguf.metadata.get("general.architecture")?.as_str()?;
        if arch != "qwen4exp" {
            return None;
        }
        let u = |k: &str| {
            gguf.metadata
                .get(&format!("qwen4exp.{k}"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize
        };
        let u64_val = |k: &str| {
            gguf.metadata
                .get(&format!("qwen4exp.{k}"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
        };
        let f = |k: &str, d: f32| match gguf.metadata.get(&format!("qwen4exp.{k}")) {
            Some(MetadataValue::Float32(v)) => *v,
            Some(MetadataValue::Float64(v)) => *v as f32,
            _ => d,
        };
        let u64_arr = |k: &str| -> Vec<u64> {
            match gguf.metadata.get(&format!("qwen4exp.{k}")) {
                Some(MetadataValue::Array(arr)) => {
                    arr.iter().filter_map(|v| v.as_u64()).collect()
                }
                _ => Vec::new(),
            }
        };
        let n_layers = u("block_count");
        let nextn_predict_layers = u("nextn_predict_layers");
        let n_main = n_layers.saturating_sub(nextn_predict_layers);

        let recurrent_layers: Vec<bool> = match gguf.metadata.get("qwen4exp.attention.recurrent_layers") {
            Some(MetadataValue::Array(arr)) if arr.len() >= n_main => arr[..n_main]
                .iter()
                .map(|v| match v {
                    MetadataValue::Bool(b) => *b,
                    other => other.as_u64().unwrap_or(0) != 0,
                })
                .collect(),
            _ => {
                let interval = u("full_attention_interval").max(1);
                (0..n_main).map(|i| (i + 1) % interval != 0).collect()
            }
        };

        let compress_ratios: Vec<usize> = match gguf.metadata.get("qwen4exp.attention.compress_ratios") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect(),
            _ => Vec::new(),
        };

        let ple_layers: Vec<usize> = match gguf.metadata.get("qwen4exp.ple.layers") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect(),
            _ => Vec::new(),
        };

        Some(Self {
            n_layers: n_main,
            nextn_predict_layers,
            dim: u("embedding_length"),
            n_heads: u("attention.head_count"),
            n_kv_heads: u("attention.head_count_kv"),
            head_dim: u("attention.key_length"),
            rope_dim: u("rope.dimension_count"),
            rope_theta: f("rope.freq_base", 10_000_000.0),
            rms_norm_eps: f("attention.layer_norm_rms_epsilon", 1e-6),
            n_hc: u("hyper_connection.count"),
            hc_low_rank: u("hyper_connection.low_rank"),
            expert_count: u("expert_count"),
            expert_used_count: u("expert_used_count"),
            expert_ffn_dim: u("expert_feed_forward_length"),
            shared_ffn_dim: u("expert_shared_feed_forward_length"),
            expert_weights_scale: f("expert_weights_scale", 1.0),
            ssm_conv_kernel: u("ssm.conv_kernel"),
            ssm_group_count: u("ssm.group_count"),
            ssm_inner_size: u("ssm.inner_size"),
            ssm_state_size: u("ssm.state_size"),
            ssm_time_step_rank: u("ssm.time_step_rank"),
            indexer_heads: u("attention.indexer.head_count"),
            indexer_key_len: u("attention.indexer.key_length"),
            indexer_top_k: u("attention.indexer.top_k"),
            compress_ratios,
            ple_layers,
            ple_ngram_size: u("ple.ngram_size"),
            ple_heads_per_ngram: u("ple.heads_per_ngram"),
            ple_conv_kernel: u("ple.conv_kernel"),
            ple_dim: u("embedding_length_per_layer_input"),
            ple_eos_token_id: u64_val("ple.eos_token_id"),
            ple_image_token_id: u64_val("ple.image_token_id"),
            ple_layer_multipliers: u64_arr("ple.layer_multipliers"),
            ple_head_offsets: u64_arr("ple.head_offsets"),
            ple_head_vocab_sizes: u64_arr("ple.head_vocab_sizes"),
            recurrent_layers,
        })
    }

    pub fn n_recurrent(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| r).count()
    }

    pub fn n_full_attn(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| !r).count()
    }

    pub fn is_ple(&self, layer: usize) -> bool {
        self.ple_layers.contains(&layer)
    }

    pub fn ple_n_heads(&self) -> usize {
        if self.ple_layers.is_empty() || self.ple_ngram_size < 2 {
            0
        } else {
            (self.ple_ngram_size - 1) * self.ple_heads_per_ngram
        }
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

#[inline]
fn softplus(x: f32) -> f32 {
    let sp = x.max(-20.0);
    if sp > 20.0 {
        sp
    } else {
        (1.0 + sp.exp()).ln()
    }
}

/// Exact `llama.cpp` `llm_graph_input_qwen4exp_ple::set_input` n-gram hash for a single token.
///
/// `token_history` holds all tokens strictly *before* the current position (oldest first).
/// Missing predecessors and any EOS token reset all older positions to `eos_token_id`.
pub fn ple_ngram_hash_indices(
    cfg: &Qwen4ExpConfig,
    cur_token: u32,
    token_history: &[u32],
) -> Vec<usize> {
    let n_gram = cfg.ple_ngram_size;
    let per_gram = cfg.ple_heads_per_ngram;
    let n_heads = cfg.ple_n_heads();
    let eos = cfg.ple_eos_token_id as i64;
    if n_heads == 0
        || cfg.ple_layer_multipliers.len() < n_gram
        || cfg.ple_head_offsets.len() < n_heads
        || cfg.ple_head_vocab_sizes.len() < n_heads
    {
        return Vec::new();
    }

    let mut ctx = vec![eos; n_gram];
    ctx[0] = cur_token as i64;
    let mut cut = false;
    for s in 1..n_gram {
        let t = if cut || s > token_history.len() {
            -1
        } else {
            token_history[token_history.len() - s] as i64
        };
        cut = cut || t < 0 || t == eos;
        ctx[s] = if cut { eos } else { t };
    }

    let mut out = vec![0usize; n_heads];
    for n in 2..=n_gram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.ple_layer_multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(cfg.ple_layer_multipliers[j]);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h_i = base + g;
            let vocab = cfg.ple_head_vocab_sizes[h_i].max(1);
            out[h_i] = ((mixed % vocab) + cfg.ple_head_offsets[h_i]) as usize;
        }
    }
    out
}

/// Grouped RMSNorm over `n_hc` streams of width `dim`, scaled by `gamma [dim * n_hc]`.
fn grouped_rmsnorm(x: &[f32], gamma: &[f32], dim: usize, n_hc: usize, eps: f32, out: &mut [f32]) {
    for c in 0..n_hc {
        let s = c * dim;
        let e = s + dim;
        let xs = &x[s..e];
        let gs = &gamma[s..e];
        let ss: f32 = xs.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for i in 0..dim {
            out[s + i] = xs[i] * inv * gs[i];
        }
    }
}

/// Hyper-Connection combine: `res[c] += cur * (2 * sigmoid(inject[c]))`.
fn hc_combine(res_hc: &mut [f32], cur: &[f32], inject: &[f32], dim: usize, n_hc: usize) {
    for c in 0..n_hc {
        let w = 2.0 * sigmoid(inject[c]);
        let dst = &mut res_hc[c * dim..(c + 1) * dim];
        for i in 0..dim {
            dst[i] += cur[i] * w;
        }
    }
}

fn load_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let raw = gguf
        .tensor_bytes(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let (be, bb) = info.ggml_type.block_layout();
    let n_blk = raw.len() / bb as usize;
    let mut out = vec![0.0f32; n_blk * be as usize];
    airtier_backend::dequantize_row(info.ggml_type, raw, &mut out)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    Ok(out)
}

fn fetch_tensor<'a>(gguf: &'a GgufFile, name: &str) -> Result<(&'a [u8], GgmlType), EngineError> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let raw = gguf
        .tensor_bytes(name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    Ok((raw, info.ggml_type))
}

#[derive(Clone, Copy)]
struct TensorSlice<'a> {
    data: &'a [u8],
    ty: GgmlType,
}

fn fetch_slice<'a>(gguf: &'a GgufFile, name: &str) -> Result<TensorSlice<'a>, EngineError> {
    let (data, ty) = fetch_tensor(gguf, name)?;
    Ok(TensorSlice { data, ty })
}

struct Qwen4LayerCache<'a> {
    hc_attn_norm: Vec<f32>,
    hc_ffn_norm: Vec<f32>,
    hc_attn_di: Option<TensorSlice<'a>>,
    hc_attn_d: Option<TensorSlice<'a>>,
    hc_attn_u: TensorSlice<'a>,
    hc_attn_inj: Option<TensorSlice<'a>>,
    hc_ffn_di: Option<TensorSlice<'a>>,
    hc_ffn_d: Option<TensorSlice<'a>>,
    hc_ffn_u: TensorSlice<'a>,
    hc_ffn_inj: Option<TensorSlice<'a>>,
    // GDN
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_conv_w: Vec<f32>,
    ssm_norm: Vec<f32>,
    attn_qkv_gate: Option<TensorSlice<'a>>,
    ssm_beta_alpha: Option<TensorSlice<'a>>,
    ssm_out: Option<TensorSlice<'a>>,
    // QSA full attention
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
    attn_q: Option<TensorSlice<'a>>,
    attn_k: Option<TensorSlice<'a>>,
    attn_v: Option<TensorSlice<'a>>,
    attn_o: Option<TensorSlice<'a>>,
    idx_k_proj: Option<TensorSlice<'a>>,
    idx_q_proj: Option<TensorSlice<'a>>,
    // MoE
    gate_inp: TensorSlice<'a>,
    gate_exps: TensorSlice<'a>,
    up_exps: TensorSlice<'a>,
    down_exps: TensorSlice<'a>,
    sh_gate: Option<TensorSlice<'a>>,
    sh_up: Option<TensorSlice<'a>>,
    sh_down: Option<TensorSlice<'a>>,
    sh_gate_inp: Option<TensorSlice<'a>>,
    // PLE (optional, usually blk.1)
    ple_conv_w: Vec<f32>,
    ple_norm_conv: Vec<f32>,
    ple_norm_key: Vec<f32>,
    ple_norm_query: Vec<f32>,
    ple_key: Option<TensorSlice<'a>>,
    ple_value: Option<TensorSlice<'a>>,
}

/// Pure-Rust hybrid inference engine for `qwen4exp` (Qwen4-35B-A3B / Qwen3.8-Flash-Next).
pub struct Qwen4ExpEngine<'a, B: ComputeBackend> {
    config: ModelConfig,
    qcfg: Qwen4ExpConfig,
    backend: B,
    cpu: CpuBackend,
    kv_cache: PagedKvCache,
    attn_layer_map: Vec<Option<usize>>,
    layer_cache: Vec<Qwen4LayerCache<'a>>,
    tok_embd: TensorSlice<'a>,
    ple_table: Option<TensorSlice<'a>>,
    // Direct unbuffered SSD handle for multi-GiB engram tables (e.g. shard 2 `per_layer_token_embd.weight`
    // 10.73 GiB) so random 72-byte row lookups NEVER pollute the OS page cache or evict shard 1's 19.1 GiB experts!
    ple_direct: Option<(std::fs::File, u64, u64, GgmlType)>,
    hc_head_norm: Vec<f32>,
    hc_head_down: TensorSlice<'a>,
    hc_head_up: TensorSlice<'a>,
    lm_head: TensorSlice<'a>,
    // Recurrent GDN state per layer (empty for full-attn layers).
    ssm_states: Vec<Vec<f32>>,
    conv_states: Vec<Vec<f32>>,
    // Flat raw & incrementally cached pooled indexer keys per full-attn layer
    // (eliminates 1.28M per-token heap allocs and O(seq_len) re-pooling at 128K!).
    idx_raw_k: Vec<Vec<f32>>,
    idx_pooled_k: Vec<Vec<f32>>,
    // Incremental RAM mirror of active short-context KV window (< indexer_top_k) to avoid
    // O(pos^2) repeated dequantization from compressed PagedKvCache on every decode step.
    k_hist_ram: Vec<Vec<f32>>,
    v_hist_ram: Vec<Vec<f32>>,
    // PLE dilated causal conv history & token history.
    ple_conv_state: Vec<f32>,
    token_history: Vec<u32>,
    // Reusable scratch buffers for zero-alloc decode.
    sc_r_logits: Vec<f32>,
    sc_exp_inter: Vec<f32>,
    sc_exp_outs: Vec<f32>,
    sc_sh_out: Vec<f32>,
    sc_gpu_flat: Vec<f32>,
    sc_q8k_cur: iq_quants::Q8KRow,
    sc_q8k_exp: Vec<iq_quants::Q8KRow>,
    sc_hc_xn: Vec<f32>,
    sc_hc_lo: Vec<f32>,
    sc_hc_gate: Vec<f32>,
    sc_hc_mixed: Vec<f32>,
    // Hot-expert VRAM pinning state (populated after trunk warms up on token 0).
    exp_heat: Vec<Vec<u32>>,
    exp_pinned: Vec<Vec<bool>>,
    exp_pinned_list: Vec<Vec<usize>>,
    exp_swaps_this_tok: usize,
    exp_min_pinned_heat: u32,
    exp_pin_hits: u64,
    exp_pin_total: u64,
    exp_pinned_count: usize,
    tokens_seen: usize,
    // Per-token MoE sub-timings (ns) for AIRTIER_PROFILE_Q4 diagnostics.
    prof_cpu_gu_ns: u128,
    prof_cpu_quant_ns: u128,
    prof_cpu_dn_ns: u128,
    prof_gpu_moe_ns: u128,
    prof_moe_pre_ns: u128,
    prof_moe_join_ns: u128,
    prof_moe_post_ns: u128,
}

/// Opt-in (`AIRTIER_PLE_DIRECT=1`) unbuffered random-access I/O (`FILE_FLAG_NO_BUFFERING |
/// FILE_FLAG_RANDOM_ACCESS` on Windows) for multi-GiB `per_layer_token_embd.weight` engram shards
/// (e.g. shard 2, 10.73 GiB). Default is OFF because on 32 GiB hosts shard 1 (19.11 GiB) fits
/// alongside hot PLE pages in the OS page cache (`0.7 ms/tok` vs `4.9–10.6 ms/tok` serial Q1 NVMe).
fn open_ple_direct(gguf: &GgufFile) -> Option<(std::fs::File, u64, u64, GgmlType)> {
    if std::env::var("AIRTIER_PLE_DIRECT").as_deref() != Ok("1") {
        return None;
    }
    let (path, off, byte_len) = gguf.tensor_shard_file_offset("per_layer_token_embd.weight")?;
    // Only bypass OS page cache for large (>1 GiB) engram tables.
    if byte_len < 1024 * 1024 * 1024 {
        return None;
    }
    let ty = gguf.tensors.get("per_layer_token_embd.weight")?.ggml_type;
    #[cfg(windows)]
    let file = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
            .open(&path)
            .ok()?
    };
    #[cfg(not(windows))]
    let file = std::fs::File::open(&path).ok()?;
    Some((file, off, byte_len, ty))
}

impl<'a, B: ComputeBackend> Qwen4ExpEngine<'a, B> {
    pub fn new(
        gguf: &'a GgufFile,
        backend: B,
        max_tokens: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, EngineError> {
        let qcfg = Qwen4ExpConfig::from_gguf(gguf)
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture=qwen4exp".to_string()))?;
        let config = ModelConfig::from_gguf(gguf)?;
        let n_layers = qcfg.n_layers;
        let dim = qcfg.dim;
        let hc_dim = dim * qcfg.n_hc;

        let mut attn_layer_map = vec![None; n_layers];
        let mut n_attn = 0usize;
        for l in 0..n_layers {
            if !qcfg.recurrent_layers[l] {
                attn_layer_map[l] = Some(n_attn);
                n_attn += 1;
            }
        }
        let kv_dim = qcfg.n_kv_heads * qcfg.head_dim;
        let kv_cache = crate::configure_kv_cache_from_env(
            PagedKvCache::new(
                n_attn.max(1),
                kv_dim,
                max_tokens + 64,
                airtier_kv::DEFAULT_BLOCK_SIZE,
                kv_precision,
            ),
            gguf,
        );

        let hc_head_norm = load_f32_tensor(gguf, "output_hc_norm.weight")
            .or_else(|_| load_f32_tensor(gguf, "hc_head_norm.weight"))?;
        let (hd_name, hu_name) = if gguf.tensors.contains_key("output_hc_down.weight") {
            ("output_hc_down.weight", "output_hc_up.weight")
        } else {
            ("hc_head_down.weight", "hc_head_up.weight")
        };
        let hc_head_down = fetch_slice(gguf, hd_name)?;
        let hc_head_up = fetch_slice(gguf, hu_name)?;
        let tok_embd = fetch_slice(gguf, "token_embd.weight")?;
        let ple_table = fetch_slice(gguf, "per_layer_token_embd.weight").ok();
        let ple_direct = open_ple_direct(gguf);
        let lm_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = fetch_slice(gguf, lm_name)?;

        let mut layer_cache = Vec::with_capacity(n_layers);
        let mut ssm_states = Vec::with_capacity(n_layers);
        let mut conv_states = Vec::with_capacity(n_layers);
        let idx_raw_k = vec![Vec::new(); n_layers];
        let idx_pooled_k = vec![Vec::new(); n_layers];

        let head_k = qcfg.ssm_state_size;
        let head_v = qcfg.ssm_state_size;
        let n_k = qcfg.ssm_group_count;
        let n_v = qcfg.ssm_time_step_rank;
        let conv_ch = head_k * n_k * 2 + head_v * n_v;
        let conv_hist = qcfg.ssm_conv_kernel.saturating_sub(1);

        for l in 0..n_layers {
            let hc_attn_norm = load_f32_tensor(gguf, &format!("blk.{l}.hc_attn_norm.weight"))?;
            let hc_ffn_norm = load_f32_tensor(gguf, &format!("blk.{l}.hc_ffn_norm.weight"))?;
            let hc_attn_di = fetch_slice(gguf, &format!("blk.{l}.hc_attn_down_inject.weight")).ok();
            let hc_attn_d = fetch_slice(gguf, &format!("blk.{l}.hc_attn_down.weight")).ok();
            let hc_attn_u = fetch_slice(gguf, &format!("blk.{l}.hc_attn_up.weight"))?;
            let hc_attn_inj = fetch_slice(gguf, &format!("blk.{l}.hc_attn_inject.weight")).ok();
            let hc_ffn_di = fetch_slice(gguf, &format!("blk.{l}.hc_ffn_down_inject.weight")).ok();
            let hc_ffn_d = fetch_slice(gguf, &format!("blk.{l}.hc_ffn_down.weight")).ok();
            let hc_ffn_u = fetch_slice(gguf, &format!("blk.{l}.hc_ffn_up.weight"))?;
            let hc_ffn_inj = fetch_slice(gguf, &format!("blk.{l}.hc_ffn_inject.weight")).ok();
            let is_recr = qcfg.recurrent_layers[l];
            let (ssm_a, ssm_dt, ssm_conv_w, ssm_norm, attn_qkv_gate, ssm_beta_alpha, ssm_out) =
                if is_recr {
                    (
                        load_f32_tensor(gguf, &format!("blk.{l}.ssm_a"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.ssm_dt.bias"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.ssm_conv1d.weight"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.ssm_norm.weight"))?,
                        Some(fetch_slice(gguf, &format!("blk.{l}.attn_qkv_gate.weight"))?),
                        Some(fetch_slice(gguf, &format!("blk.{l}.ssm_beta_alpha.weight"))?),
                        Some(fetch_slice(gguf, &format!("blk.{l}.ssm_out.weight"))?),
                    )
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None, None, None)
                };
            let (attn_q_norm, attn_k_norm, idx_q_norm, idx_k_norm, attn_q, attn_k, attn_v, attn_o, idx_k_proj, idx_q_proj) =
                if !is_recr {
                    (
                        load_f32_tensor(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.indexer.q_norm.weight"))
                            .unwrap_or_else(|_| vec![1.0f32; qcfg.indexer_key_len]),
                        load_f32_tensor(gguf, &format!("blk.{l}.indexer.k_norm.weight"))
                            .unwrap_or_else(|_| vec![1.0f32; qcfg.indexer_key_len]),
                        Some(fetch_slice(gguf, &format!("blk.{l}.attn_q.weight"))?),
                        Some(fetch_slice(gguf, &format!("blk.{l}.attn_k.weight"))?),
                        Some(fetch_slice(gguf, &format!("blk.{l}.attn_v.weight"))?),
                        Some(fetch_slice(gguf, &format!("blk.{l}.attn_output.weight"))?),
                        fetch_slice(gguf, &format!("blk.{l}.indexer.k_proj.weight")).ok(),
                        fetch_slice(gguf, &format!("blk.{l}.indexer.q_proj.weight")).ok(),
                    )
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None, None, None, None, None, None)
                };
            let gate_inp = fetch_slice(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;
            let gate_exps = fetch_slice(gguf, &format!("blk.{l}.ffn_gate_exps.weight"))?;
            let up_exps = fetch_slice(gguf, &format!("blk.{l}.ffn_up_exps.weight"))?;
            let down_exps = fetch_slice(gguf, &format!("blk.{l}.ffn_down_exps.weight"))?;
            let sh_gate = fetch_slice(gguf, &format!("blk.{l}.ffn_gate_shexp.weight")).ok();
            let sh_up = fetch_slice(gguf, &format!("blk.{l}.ffn_up_shexp.weight")).ok();
            let sh_down = fetch_slice(gguf, &format!("blk.{l}.ffn_down_shexp.weight")).ok();
            let sh_gate_inp = fetch_slice(gguf, &format!("blk.{l}.ffn_gate_inp_shexp.weight")).ok();
            let (ple_conv_w, ple_norm_conv, ple_norm_key, ple_norm_query, ple_key, ple_value) =
                if qcfg.is_ple(l) {
                    (
                        load_f32_tensor(gguf, &format!("blk.{l}.ple_conv1d.weight"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.ple_norm_conv.weight"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.ple_norm_key.weight"))?,
                        load_f32_tensor(gguf, &format!("blk.{l}.ple_norm_query.weight"))?,
                        Some(fetch_slice(gguf, &format!("blk.{l}.ple_key.weight"))?),
                        Some(fetch_slice(gguf, &format!("blk.{l}.ple_value.weight"))?),
                    )
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None, None)
                };
            layer_cache.push(Qwen4LayerCache {
                hc_attn_norm,
                hc_ffn_norm,
                hc_attn_di,
                hc_attn_d,
                hc_attn_u,
                hc_attn_inj,
                hc_ffn_di,
                hc_ffn_d,
                hc_ffn_u,
                hc_ffn_inj,
                ssm_a,
                ssm_dt,
                ssm_conv_w,
                ssm_norm,
                attn_qkv_gate,
                ssm_beta_alpha,
                ssm_out,
                attn_q_norm,
                attn_k_norm,
                idx_q_norm,
                idx_k_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_o,
                idx_k_proj,
                idx_q_proj,
                gate_inp,
                gate_exps,
                up_exps,
                down_exps,
                sh_gate,
                sh_up,
                sh_down,
                sh_gate_inp,
                ple_conv_w,
                ple_norm_conv,
                ple_norm_key,
                ple_norm_query,
                ple_key,
                ple_value,
            });
            if is_recr {
                ssm_states.push(vec![0.0f32; n_v * head_k * head_v]);
                conv_states.push(vec![0.0f32; conv_hist * conv_ch]);
            } else {
                ssm_states.push(Vec::new());
                conv_states.push(Vec::new());
            }
        }

        let ple_hist_len = qcfg.ple_conv_kernel.saturating_sub(1) * qcfg.ple_ngram_size;
        let ple_conv_state = if !qcfg.ple_layers.is_empty() {
            vec![0.0f32; ple_hist_len * hc_dim]
        } else {
            Vec::new()
        };

        let n_exp = qcfg.expert_count;
        let top_k = qcfg.expert_used_count;
        let exp_ffn = qcfg.expert_ffn_dim;
        let hc_lr = qcfg.hc_low_rank;
        let n_hc = qcfg.n_hc;
        let n_kv_layers = attn_layer_map.iter().filter(|x| x.is_some()).count();
        Ok(Self {
            config,
            qcfg,
            backend,
            cpu: CpuBackend::new(),
            kv_cache,
            attn_layer_map,
            layer_cache,
            tok_embd,
            ple_table,
            ple_direct,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            lm_head,
            ssm_states,
            conv_states,
            idx_raw_k,
            idx_pooled_k,
            k_hist_ram: (0..n_kv_layers).map(|_| Vec::new()).collect(),
            v_hist_ram: (0..n_kv_layers).map(|_| Vec::new()).collect(),
            ple_conv_state,
            token_history: Vec::new(),
            sc_r_logits: vec![0.0f32; n_exp],
            sc_exp_inter: vec![0.0f32; top_k * exp_ffn],
            sc_exp_outs: vec![0.0f32; top_k * dim],
            sc_sh_out: vec![0.0f32; dim],
            sc_gpu_flat: vec![0.0f32; top_k * dim],
            sc_q8k_cur: iq_quants::Q8KRow::with_capacity_cols(dim),
            sc_q8k_exp: (0..top_k)
                .map(|_| iq_quants::Q8KRow::with_capacity_cols(exp_ffn))
                .collect(),
            sc_hc_xn: vec![0.0f32; hc_dim],
            sc_hc_lo: vec![0.0f32; hc_lr + n_hc],
            sc_hc_gate: vec![0.0f32; hc_dim],
            sc_hc_mixed: vec![0.0f32; dim],
            exp_heat: vec![vec![0u32; n_exp]; n_layers],
            exp_pinned: vec![vec![false; n_exp]; n_layers],
            exp_pinned_list: vec![Vec::new(); n_layers],
            exp_swaps_this_tok: 0,
            exp_min_pinned_heat: 0,
            exp_pin_hits: 0,
            exp_pin_total: 0,
            exp_pinned_count: 0,
            tokens_seen: 0,
            prof_cpu_gu_ns: 0,
            prof_cpu_quant_ns: 0,
            prof_cpu_dn_ns: 0,
            prof_gpu_moe_ns: 0,
            prof_moe_pre_ns: 0,
            prof_moe_join_ns: 0,
            prof_moe_post_ns: 0,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn qwen4_config(&self) -> &Qwen4ExpConfig {
        &self.qcfg
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    fn load_token_embd(&self, token_id: u32, out: &mut [f32]) -> Result<(), EngineError> {
        let (raw, ty) = (self.tok_embd.data, self.tok_embd.ty);
        let dim = self.qcfg.dim;
        let (be, bb) = ty.block_layout();
        let row_bytes = (dim as u64 / be * bb) as usize;
        let off = token_id as usize * row_bytes;
        if off + row_bytes > raw.len() {
            return Err(EngineError::Backend(format!("token_id {token_id} out of range")));
        }
        airtier_backend::dequantize_row(ty, &raw[off..off + row_bytes], &mut out[..dim])
            .map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn gather_ple_embd(&self, cur_token: u32) -> Result<Vec<f32>, EngineError> {
        let n_heads = self.qcfg.ple_n_heads();
        let ple_dim = self.qcfg.ple_dim;
        if n_heads == 0 || ple_dim == 0 {
            return Ok(Vec::new());
        }
        let rows = ple_ngram_hash_indices(&self.qcfg, cur_token, &self.token_history);
        if let Some((ref f, base_off, byte_len, ty)) = self.ple_direct {
            let (be, bb) = ty.block_layout();
            let row_bytes = (ple_dim as u64 / be * bb) as usize;
            let mut emb = vec![0.0f32; n_heads * ple_dim];
            // Dispatch all head lookups in parallel via lock-free positioned reads (`seek_read`
            // on Windows / `read_exact_at` on Unix) so NVMe queue depth scales with `n_heads`
            // instead of stalling sequentially at QD=1.
            let res: Result<(), EngineError> = emb
                .chunks_mut(ple_dim)
                .zip(rows.iter())
                .par_bridge()
                .try_for_each(|(dst, &row_idx)| {
                    #[repr(align(4096))]
                    struct AlignedSector([u8; 8192]);
                    let mut sector = AlignedSector([0u8; 8192]);
                    let rel = (row_idx as u64) * (row_bytes as u64);
                    if rel + row_bytes as u64 > byte_len {
                        return Err(EngineError::Backend(format!("PLE row {row_idx} out of range")));
                    }
                    let abs = base_off + rel;
                    let aligned = abs & !4095u64;
                    let intra = (abs - aligned) as usize;
                    let read_len = if intra + row_bytes <= 4096 { 4096 } else { 8192 };
                    #[cfg(windows)]
                    {
                        use std::os::windows::fs::FileExt;
                        let mut got = 0usize;
                        while got < read_len {
                            let n = f
                                .seek_read(&mut sector.0[got..read_len], aligned + got as u64)
                                .map_err(|e| EngineError::Backend(format!("PLE direct read failed: {e}")))?;
                            if n == 0 {
                                return Err(EngineError::Backend("PLE direct unexpected EOF".to_string()));
                            }
                            got += n;
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        use std::os::unix::fs::FileExt;
                        f.read_exact_at(&mut sector.0[..read_len], aligned)
                            .map_err(|e| EngineError::Backend(format!("PLE direct read failed: {e}")))?;
                    }
                    airtier_backend::dequantize_row(ty, &sector.0[intra..intra + row_bytes], dst)
                        .map_err(|e| EngineError::Backend(e.to_string()))
                });
            res?;
            return Ok(emb);
        }
        let tbl = self
            .ple_table
            .ok_or_else(|| EngineError::MissingTensor("per_layer_token_embd.weight".to_string()))?;
        let (raw, ty) = (tbl.data, tbl.ty);
        let (be, bb) = ty.block_layout();
        let row_bytes = (ple_dim as u64 / be * bb) as usize;
        let mut emb = vec![0.0f32; n_heads * ple_dim];
        for (h, &row_idx) in rows.iter().enumerate() {
            let off = row_idx * row_bytes;
            if off + row_bytes > raw.len() {
                return Err(EngineError::Backend(format!("PLE row {row_idx} out of range")));
            }
            airtier_backend::dequantize_row(
                ty,
                &raw[off..off + row_bytes],
                &mut emb[h * ple_dim..(h + 1) * ple_dim],
            )
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(emb)
    }

    fn hc_mix_cached(
        &mut self,
        res_hc: &[f32],
        norm_w: &[f32],
        di: Option<TensorSlice<'a>>,
        down: Option<TensorSlice<'a>>,
        up: TensorSlice<'a>,
        inj_w: Option<TensorSlice<'a>>,
        mut inj_out: Option<&mut [f32]>,
    ) -> Result<(), EngineError> {
        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let lr = self.qcfg.hc_low_rank;
        let eps = self.qcfg.rms_norm_eps;

        // Fast fused CUDA path: 1 H2D + 1 D2H sync (vs 2 syncs + CPU norms/activations)
        // plus specialized Q6_K cols=256 kernel with 100% warp lane utilization.
        let fused_down = if inj_out.is_some() { di } else { down };
        if let Some(d_w) = fused_down {
            if let Some(res) = self.backend.try_qwen4_hc_mix(
                res_hc,
                norm_w,
                (d_w.data, d_w.ty),
                (up.data, up.ty),
                dim,
                hc,
                lr,
                eps,
                &mut self.sc_hc_mixed,
                inj_out.as_deref_mut(),
            ) {
                return res.map_err(|e| EngineError::Backend(e.to_string()));
            }
        }

        self.hc_mix_fallback(res_hc, norm_w, di, down, up, inj_w, inj_out)
    }

    fn hc_mix_fallback(
        &mut self,
        res_hc: &[f32],
        norm_w: &[f32],
        di: Option<TensorSlice<'a>>,
        down: Option<TensorSlice<'a>>,
        up: TensorSlice<'a>,
        inj_w: Option<TensorSlice<'a>>,
        inj_out: Option<&mut [f32]>,
    ) -> Result<(), EngineError> {
        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let hc_dim = dim * hc;
        let lr = self.qcfg.hc_low_rank;
        let eps = self.qcfg.rms_norm_eps;
        let inv_hc = 1.0 / hc as f32;

        grouped_rmsnorm(res_hc, norm_w, dim, hc, eps, &mut self.sc_hc_xn);

        if let Some(d_di) = di {
            let rows = lr + hc;
            self.backend
                .matvec(d_di.data, d_di.ty, rows, hc_dim, &self.sc_hc_xn, &mut self.sc_hc_lo[..rows])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for v in &mut self.sc_hc_lo[..rows] {
                *v *= inv_hc;
            }
            if let Some(dst) = inj_out {
                dst.copy_from_slice(&self.sc_hc_lo[lr..lr + hc]);
            }
        } else if let Some(d_w) = down {
            self.backend
                .matvec(d_w.data, d_w.ty, lr, hc_dim, &self.sc_hc_xn, &mut self.sc_hc_lo[..lr])
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for v in &mut self.sc_hc_lo[..lr] {
                *v *= inv_hc;
            }
            if let (Some(iw), Some(dst)) = (inj_w, inj_out) {
                self.backend
                    .matvec(iw.data, iw.ty, hc, hc_dim, &self.sc_hc_xn, dst)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                for v in dst.iter_mut() {
                    *v *= inv_hc;
                }
            }
        } else {
            return Err(EngineError::MissingTensor("hc_down".to_string()));
        }

        for v in &mut self.sc_hc_lo[..lr] {
            *v = silu(*v);
        }
        self.backend
            .matvec(up.data, up.ty, hc_dim, lr, &self.sc_hc_lo[..lr], &mut self.sc_hc_gate)
            .map_err(|e| EngineError::Backend(e.to_string()))?;

        self.sc_hc_mixed.fill(0.0);
        for c in 0..hc {
            let s = c * dim;
            for i in 0..dim {
                self.sc_hc_mixed[i] += self.sc_hc_xn[s + i] * sigmoid(self.sc_hc_gate[s + i]);
            }
        }
        for v in &mut self.sc_hc_mixed {
            *v *= inv_hc;
        }
        Ok(())
    }

    fn run_ple(&mut self, layer: usize, emb: &[f32], res_hc: &mut [f32]) -> Result<(), EngineError> {
        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let hc_dim = dim * hc;
        let eps = self.qcfg.rms_norm_eps;
        let lc = &self.layer_cache[layer];

        let pk = lc.ple_key.ok_or_else(|| EngineError::MissingTensor("ple_key".to_string()))?;
        let pv = lc.ple_value.ok_or_else(|| EngineError::MissingTensor("ple_value".to_string()))?;
        let (kb, kt) = (pk.data, pk.ty);
        let (vb, vt) = (pv.data, pv.ty);
        let mut key_raw = vec![0.0f32; hc_dim];
        let mut val = vec![0.0f32; dim];
        self.backend
            .matvec(kb, kt, hc_dim, emb.len(), emb, &mut key_raw)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        self.backend
            .matvec(vb, vt, dim, emb.len(), emb, &mut val)
            .map_err(|e| EngineError::Backend(e.to_string()))?;

        let mut key = vec![0.0f32; hc_dim];
        let mut query = vec![0.0f32; hc_dim];
        grouped_rmsnorm(&key_raw, &lc.ple_norm_key, dim, hc, eps, &mut key);
        grouped_rmsnorm(res_hc, &lc.ple_norm_query, dim, hc, eps, &mut query);

        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let mut gated = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let s = c * dim;
            let mut dot = 0.0f32;
            for i in 0..dim {
                dot += key[s + i] * query[s + i];
            }
            let sc = dot * inv_sqrt_d;
            let mag = sc.abs().max(1e-6).sqrt();
            let g = sigmoid(sc.signum() * mag);
            for i in 0..dim {
                gated[s + i] = val[i] * g;
            }
        }

        let mut normalized = vec![0.0f32; hc_dim];
        grouped_rmsnorm(&gated, &lc.ple_norm_conv, dim, hc, eps, &mut normalized);

        // Dilated causal depthwise conv1d: dil = ple_ngram_size, kern = ple_conv_kernel.
        let kern = self.qcfg.ple_conv_kernel;
        let dil = self.qcfg.ple_ngram_size;
        let hist = kern.saturating_sub(1) * dil;
        let conv_w = &lc.ple_conv_w;
        let mut conv_out = vec![0.0f32; hc_dim];
        for c in 0..hc_dim {
            let w_off = c * kern;
            let mut acc = 0.0f32;
            for k in 0..kern {
                let lag = (kern - 1 - k) * dil;
                let x_val = if lag == 0 {
                    normalized[c]
                } else {
                    let t_idx = hist - lag;
                    self.ple_conv_state[t_idx * hc_dim + c]
                };
                acc += conv_w[w_off + k] * x_val;
            }
            conv_out[c] = silu(acc);
        }
        if hist > 0 {
            self.ple_conv_state.copy_within(hc_dim..hist * hc_dim, 0);
            self.ple_conv_state[(hist - 1) * hc_dim..hist * hc_dim].copy_from_slice(&normalized);
        }

        for i in 0..hc_dim {
            res_hc[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    fn run_gdn(&mut self, layer: usize, cur: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        let dim = self.qcfg.dim;
        let head_k = self.qcfg.ssm_state_size;
        let head_v = self.qcfg.ssm_state_size;
        let n_k = self.qcfg.ssm_group_count;
        let n_v = self.qcfg.ssm_time_step_rank;
        let key_dim = head_k * n_k;
        let value_dim = head_v * n_v;
        let conv_ch = key_dim * 2 + value_dim;
        let conv_k = self.qcfg.ssm_conv_kernel;
        let hist = conv_k.saturating_sub(1);
        let eps = self.qcfg.rms_norm_eps;

        let lc = &self.layer_cache[layer];
        let qkvz_t = lc.attn_qkv_gate.ok_or_else(|| EngineError::MissingTensor("attn_qkv_gate".to_string()))?;
        let ba_t = lc.ssm_beta_alpha.ok_or_else(|| EngineError::MissingTensor("ssm_beta_alpha".to_string()))?;
        let out_t = lc.ssm_out.ok_or_else(|| EngineError::MissingTensor("ssm_out".to_string()))?;
        if let Some(res) = self.backend.try_qwen4_gdn_step(
            (qkvz_t.data, qkvz_t.ty),
            (ba_t.data, ba_t.ty),
            (out_t.data, out_t.ty),
            &lc.ssm_conv_w,
            &lc.ssm_a,
            &lc.ssm_dt,
            &lc.ssm_norm,
            &mut self.ssm_states[layer],
            &mut self.conv_states[layer],
            cur,
            out,
            dim,
            n_k,
            n_v,
            head_k,
            conv_k,
            eps,
        ) {
            return res.map_err(|e| EngineError::Backend(e.to_string()));
        }
        let mut qkvz = vec![0.0f32; conv_ch + value_dim];
        let mut ba = vec![0.0f32; n_v * 2];
        {
            let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                (qkvz_t.data, qkvz_t.ty, conv_ch + value_dim, &mut qkvz),
                (ba_t.data, ba_t.ty, n_v * 2, &mut ba),
            ];
            self.backend
                .matvec_batch_same_x(cur, &mut ops)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        let qkv = &qkvz[..conv_ch];
        let z = &qkvz[conv_ch..];
        let beta_raw = &ba[..n_v];
        let alpha_raw = &ba[n_v..];

        let lc = &self.layer_cache[layer];
        let conv_state = &mut self.conv_states[layer];
        let mut qkv_conv = vec![0.0f32; conv_ch];
        for c in 0..conv_ch {
            let w_off = c * conv_k;
            let mut acc = 0.0f32;
            for t in 0..hist {
                acc += lc.ssm_conv_w[w_off + t] * conv_state[t * conv_ch + c];
            }
            acc += lc.ssm_conv_w[w_off + hist] * qkv[c];
            qkv_conv[c] = silu(acc);
        }
        if hist > 0 {
            conv_state.copy_within(conv_ch..hist * conv_ch, 0);
            conv_state[(hist - 1) * conv_ch..hist * conv_ch].copy_from_slice(qkv);
        }

        let q_all = &qkv_conv[..key_dim];
        let k_all = &qkv_conv[key_dim..2 * key_dim];
        let v_all = &qkv_conv[2 * key_dim..conv_ch];
        let q_scale = 1.0 / (head_k as f32).sqrt();

        let ssm_state = &mut self.ssm_states[layer];
        let mut y = vec![0.0f32; value_dim];
        y.par_chunks_mut(head_v)
            .zip(ssm_state.par_chunks_mut(head_k * head_v))
            .enumerate()
            .for_each(|(h, (yh, state))| {
                // `_LinearAttentionVReorderBase` reorders V heads in GGUF so `kh = h % n_k`
                // matches `ggml_gated_delta_net_ext` / `qwen35.rs`.
                let kh = h % n_k.max(1);
                let qh = &q_all[kh * head_k..(kh + 1) * head_k];
                let kj = &k_all[kh * head_k..(kh + 1) * head_k];
                let vj = &v_all[h * head_v..(h + 1) * head_v];

                let beta = sigmoid(beta_raw[h]);
                let g = (lc.ssm_a[h] * softplus(alpha_raw[h] + lc.ssm_dt[h])).exp();

                let k_inv = 1.0 / kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);
                let q_inv = q_scale / qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);

                let mut sk = vec![0.0f32; head_v];
                for ki in 0..head_k {
                    let kv = kj[ki] * k_inv;
                    let row = &mut state[ki * head_v..(ki + 1) * head_v];
                    for vi in 0..head_v {
                        let sv = row[vi] * g;
                        row[vi] = sv;
                        sk[vi] += sv * kv;
                    }
                }
                for vi in 0..head_v {
                    sk[vi] = beta * (vj[vi] - sk[vi]);
                }
                for ki in 0..head_k {
                    let kv = kj[ki] * k_inv;
                    let row = &mut state[ki * head_v..(ki + 1) * head_v];
                    for vi in 0..head_v {
                        row[vi] += kv * sk[vi];
                    }
                }
                for ki in 0..head_k {
                    let qv = qh[ki] * q_inv;
                    let row = &state[ki * head_v..(ki + 1) * head_v];
                    for vi in 0..head_v {
                        yh[vi] += row[vi] * qv;
                    }
                }
            });

        // Gated RMSNorm with **sigmoid** output gate (not SiLU, per qwen4exp.cpp:801).
        let mut y_norm = vec![0.0f32; value_dim];
        for h in 0..n_v {
            let s = h * head_v;
            let ss: f32 = y[s..s + head_v].iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / head_v as f32 + eps).sqrt();
            for i in 0..head_v {
                y_norm[s + i] = y[s + i] * inv * lc.ssm_norm[i] * sigmoid(z[s + i]);
            }
        }

        let out_t = lc.ssm_out.ok_or_else(|| EngineError::MissingTensor("ssm_out".to_string()))?;
        self.backend
            .matvec(out_t.data, out_t.ty, dim, value_dim, &y_norm, out)
            .map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn run_qsa_attn(
        &mut self,
        layer: usize,
        kv_layer: usize,
        block_table: &mut Vec<usize>,
        pos: usize,
        cur: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        let dim = self.qcfg.dim;
        let n_h = self.qcfg.n_heads;
        let n_kv = self.qcfg.n_kv_heads;
        let hd = self.qcfg.head_dim;
        let q_dim = n_h * hd;
        let kv_dim = n_kv * hd;
        let eps = self.qcfg.rms_norm_eps;
        let rope_dim = self.qcfg.rope_dim;
        let rope_theta = self.qcfg.rope_theta;

        let lc = &self.layer_cache[layer];
        let qt_s = lc.attn_q.ok_or_else(|| EngineError::MissingTensor("attn_q".to_string()))?;
        let kt_s = lc.attn_k.ok_or_else(|| EngineError::MissingTensor("attn_k".to_string()))?;
        let vt_s = lc.attn_v.ok_or_else(|| EngineError::MissingTensor("attn_v".to_string()))?;
        let (qb, qt) = (qt_s.data, qt_s.ty);
        let (kb, kt) = (kt_s.data, kt_s.ty);
        let (vb, vt) = (vt_s.data, vt_s.ty);
        let mut q_full = vec![0.0f32; q_dim * 2];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        {
            let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 3] = [
                (qb, qt, q_dim * 2, &mut q_full),
                (kb, kt, kv_dim, &mut k),
                (vb, vt, kv_dim, &mut v),
            ];
            self.backend
                .matvec_batch_same_x(cur, &mut ops)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }

        // Split interleaved [q | gate] per head.
        let mut q = vec![0.0f32; q_dim];
        let mut gate = vec![0.0f32; q_dim];
        for h in 0..n_h {
            q[h * hd..(h + 1) * hd].copy_from_slice(&q_full[h * 2 * hd..(h * 2 + 1) * hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&q_full[(h * 2 + 1) * hd..(h + 1) * 2 * hd]);
        }

        let lc = &self.layer_cache[layer];
        for h in 0..n_h {
            let s = h * hd;
            let ss: f32 = q[s..s + hd].iter().map(|&x| x * x).sum();
            let inv = 1.0 / (ss / hd as f32 + eps).sqrt();
            for i in 0..hd {
                q[s + i] = q[s + i] * inv * lc.attn_q_norm[i];
            }
            rope_neox_inplace(&mut q[s..s + rope_dim], rope_dim, pos, rope_theta);
        }
        for h in 0..n_kv {
            let s = h * hd;
            let ss: f32 = k[s..s + hd].iter().map(|&x| x * x).sum();
            let inv = 1.0 / (ss / hd as f32 + eps).sqrt();
            for i in 0..hd {
                k[s + i] = k[s + i] * inv * lc.attn_k_norm[i];
            }
            rope_neox_inplace(&mut k[s..s + rope_dim], rope_dim, pos, rope_theta);
        }

        self.kv_cache
            .write_kv(block_table, kv_layer, pos, &k, &v)
            .map_err(|e| EngineError::Backend(e.to_string()))?;

        // Track flat raw indexer keys & incrementally cache completed pooled keys
        // (avoids 1.28M allocs and O(seq_len) re-pooling/RMSNorm/RoPE at 128K!).
        let idx_dim = self.qcfg.indexer_key_len;
        let kpool = self.qcfg.compress_ratios.get(layer).copied().unwrap_or(0);
        if kpool > 1 {
            if let Some(ik) = lc.idx_k_proj {
                let mut k_raw = vec![0.0f32; idx_dim];
                self.backend
                    .matvec(ik.data, ik.ty, idx_dim, dim, cur, &mut k_raw)
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                self.idx_raw_k[layer].extend_from_slice(&k_raw);
                let n_raw = self.idx_raw_k[layer].len() / idx_dim;
                if n_raw % kpool == 0 {
                    let p = (n_raw / kpool) - 1;
                    let mut pk = vec![0.0f32; idx_dim];
                    for m in 0..kpool {
                        let base = (p * kpool + m) * idx_dim;
                        for i in 0..idx_dim {
                            pk[i] += self.idx_raw_k[layer][base + i];
                        }
                    }
                    let inv_k = 1.0 / kpool as f32;
                    let ss: f32 = pk.iter().map(|&x| { let v = x * inv_k; v * v }).sum();
                    let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
                    for i in 0..idx_dim {
                        pk[i] = pk[i] * inv_k * inv * lc.idx_k_norm[i];
                    }
                    rope_neox_inplace(&mut pk[..rope_dim.min(idx_dim)], rope_dim.min(idx_dim), p * kpool, rope_theta);
                    self.idx_pooled_k[layer].extend_from_slice(&pk);
                }
            }
        }

        let seq_len = pos + 1;
        let selected_cells: Option<Vec<usize>> = if kpool > 1 && seq_len > self.qcfg.indexer_top_k {
            let n_pool = seq_len / kpool;
            let n_idx_h = self.qcfg.indexer_heads;
            let iq_s = lc.idx_q_proj.ok_or_else(|| EngineError::MissingTensor("indexer.q_proj".to_string()))?;
            let (iqb, iqt) = (iq_s.data, iq_s.ty);
            let mut iq = vec![0.0f32; n_idx_h * idx_dim];
            self.backend
                .matvec(iqb, iqt, n_idx_h * idx_dim, dim, cur, &mut iq)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for h in 0..n_idx_h {
                let s = h * idx_dim;
                let ss: f32 = iq[s..s + idx_dim].iter().map(|&x| x * x).sum();
                let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
                for i in 0..idx_dim {
                    iq[s + i] = iq[s + i] * inv * lc.idx_q_norm[i];
                }
                rope_neox_inplace(&mut iq[s..s + rope_dim.min(idx_dim)], rope_dim.min(idx_dim), pos, rope_theta);
            }
            // Backfill any pooled blocks created by the fused GPU path before switching to CPU.
            let have_pooled = self.idx_pooled_k[layer].len() / idx_dim;
            for p in have_pooled..n_pool {
                let mut pk = vec![0.0f32; idx_dim];
                for m in 0..kpool {
                    let base = (p * kpool + m) * idx_dim;
                    for i in 0..idx_dim {
                        pk[i] += self.idx_raw_k[layer][base + i];
                    }
                }
                let inv_k = 1.0 / kpool as f32;
                let ss: f32 = pk.iter().map(|&x| { let v = x * inv_k; v * v }).sum();
                let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
                for i in 0..idx_dim {
                    pk[i] = pk[i] * inv_k * inv * lc.idx_k_norm[i];
                }
                rope_neox_inplace(&mut pk[..rope_dim.min(idx_dim)], rope_dim.min(idx_dim), p * kpool, rope_theta);
                self.idx_pooled_k[layer].extend_from_slice(&pk);
            }
            let scale_idx = 1.0 / (idx_dim as f32).sqrt();
            let pooled = &self.idx_pooled_k[layer];
            let mut pool_scores: Vec<(f32, usize)> = (0..n_pool)
                .map(|p| {
                    let pk = &pooled[p * idx_dim..(p + 1) * idx_dim];
                    let mut sc = 0.0f32;
                    for h in 0..n_idx_h {
                        let qh = &iq[h * idx_dim..(h + 1) * idx_dim];
                        let dot: f32 = qh.iter().zip(pk.iter()).map(|(a, b)| a * b).sum();
                        if dot > 0.0 {
                            sc += dot * scale_idx;
                        }
                    }
                    (sc, p)
                })
                .collect();
            let n_top = (self.qcfg.indexer_top_k / kpool).min(n_pool);
            pool_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
            pool_scores.truncate(n_top);
            let mut cells = Vec::with_capacity(n_top * kpool + (seq_len % kpool));
            for (_, p) in pool_scores {
                for m in 0..kpool {
                    cells.push(p * kpool + m);
                }
            }
            for tail in (n_pool * kpool)..seq_len {
                cells.push(tail);
            }
            cells.sort_unstable();
            Some(cells)
        } else {
            None
        };

        let n_cells = selected_cells.as_ref().map(|c| c.len()).unwrap_or(seq_len);
        let repeat = (n_h / n_kv.max(1)).max(1);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn_out = vec![0.0f32; q_dim];
        let mut k_buf = vec![0.0f32; kv_dim];
        let mut v_buf = vec![0.0f32; kv_dim];
        let mut scores = vec![0.0f32; n_cells * n_h];

        for ci in 0..n_cells {
            let t = selected_cells.as_ref().map(|c| c[ci]).unwrap_or(ci);
            self.kv_cache
                .read_k(block_table, kv_layer, t, &mut k_buf)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for h in 0..n_h {
                let kvh = h / repeat;
                let qh = &q[h * hd..(h + 1) * hd];
                let kh = &k_buf[kvh * hd..(kvh + 1) * hd];
                let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum();
                scores[h * n_cells + ci] = dot * scale;
            }
        }
        for h in 0..n_h {
            self.backend.softmax(&mut scores[h * n_cells..(h + 1) * n_cells]);
        }
        for ci in 0..n_cells {
            let t = selected_cells.as_ref().map(|c| c[ci]).unwrap_or(ci);
            self.kv_cache
                .read_v(block_table, kv_layer, t, &mut v_buf)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            for h in 0..n_h {
                let w = scores[h * n_cells + ci];
                if w > 1e-7 {
                    let kvh = h / repeat;
                    let vh = &v_buf[kvh * hd..(kvh + 1) * hd];
                    let oh = &mut attn_out[h * hd..(h + 1) * hd];
                    for i in 0..hd {
                        oh[i] += w * vh[i];
                    }
                }
            }
        }

        // Gate attention output per head with sigmoid(gate).
        for i in 0..q_dim {
            attn_out[i] *= sigmoid(gate[i]);
        }
        let ot_s = lc.attn_o.ok_or_else(|| EngineError::MissingTensor("attn_output".to_string()))?;
        self.backend
            .matvec(ot_s.data, ot_s.ty, dim, q_dim, &attn_out, out)
            .map_err(|e| EngineError::Backend(e.to_string()))
    }

    fn run_moe(
        &mut self,
        layer: usize,
        cur: &[f32],
        out: &mut [f32],
        logits_ready: bool,
    ) -> Result<(), EngineError> {
        let dim = self.qcfg.dim;
        let n_exp = self.qcfg.expert_count;
        let top_k = self.qcfg.expert_used_count;
        let exp_ffn = self.qcfg.expert_ffn_dim;
        let sh_ffn = self.qcfg.shared_ffn_dim;
        let lc = &self.layer_cache[layer];
        let prof_moe = std::env::var_os("AIRTIER_PROFILE_Q4").is_some();
        let t_moe_entry = prof_moe.then(std::time::Instant::now);

        if !logits_ready {
            let rb = lc.gate_inp;
            self.backend
                .matvec(rb.data, rb.ty, n_exp, dim, cur, &mut self.sc_r_logits)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        self.backend.softmax(&mut self.sc_r_logits);

        // Partial top-k selection without allocating/sorting all 256 logits.
        let mut top = [(0usize, f32::NEG_INFINITY); 16];
        let tk = top_k.min(16);
        for (i, &v) in self.sc_r_logits.iter().enumerate() {
            if v > top[tk - 1].1 {
                top[tk - 1] = (i, v);
                let mut j = tk - 1;
                while j > 0 && top[j].1 > top[j - 1].1 {
                    top.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        let w_sum: f32 = top[..tk].iter().map(|&(_, w)| w).sum::<f32>().max(1e-6);
        let w_scale = self.qcfg.expert_weights_scale;
        for item in &mut top[..tk] {
            item.1 = (item.1 / w_sum) * w_scale;
        }

        // Quantize activation once to Q8_K for fast AVX2 integer expert matvecs.
        iq_quants::quantize_row_q8_k_into(cur, &mut self.sc_q8k_cur);

        let gb = lc.gate_exps.data;
        let gt = lc.gate_exps.ty;
        let ub = lc.up_exps.data;
        let ut = lc.up_exps.ty;
        let db = lc.down_exps.data;
        let dt = lc.down_exps.ty;
        let gs = gb.len() / n_exp;
        let us = ub.len() / n_exp;
        let ds = db.len() / n_exp;
        let (_, g_bb) = gt.block_layout();
        let (_, u_bb) = ut.block_layout();
        let (_, d_bb) = dt.block_layout();
        let (g_be, _) = gt.block_layout();
        let (u_be, _) = ut.block_layout();
        let (d_be, _) = dt.block_layout();
        let g_row_bytes = (dim as u64 / g_be * g_bb) as usize;
        let u_row_bytes = (dim as u64 / u_be * u_bb) as usize;
        let d_row_bytes = (exp_ffn as u64 / d_be * d_bb) as usize;

        let q8k_cur = &self.sc_q8k_cur;
        let exp_inter = &mut self.sc_exp_inter[..tk * exp_ffn];
        let exp_outs = &mut self.sc_exp_outs[..tk * dim];
        let q8k_exp = &mut self.sc_q8k_exp[..tk];
        let sh_gate = lc.sh_gate;
        let sh_up = lc.sh_up;
        let sh_down = lc.sh_down;
        let sh_gate_inp = lc.sh_gate_inp;

        // Partition active experts into VRAM-pinned (GPU) vs CPU, promote hot experts once
        // token 0 has finished uploading the 2.01 GiB trunk, and rate-limit LFU eviction so
        // Qwen4 adapts when prompts shift topics instead of freezing the first 631 experts.
        let mut cpu_slots = [0usize; 16];
        let mut gpu_slots = [0usize; 16];
        let mut n_cpu = 0usize;
        let mut n_gpu = 0usize;
        // Always reserve VRAM for `lm_head` before pinning experts (otherwise prefill batch
        // pinning steals `lm_head`'s ~400 MiB and drops decode `lm` from 4.4ms GPU to 80ms CPU).
        let can_pin = self.tokens_seen >= 1 && std::env::var("AIRTIER_Q4_PIN").as_deref() != Ok("0");
        if can_pin {
            let _ = self.backend.cache_weight_if_fits(self.lm_head.data);
        }
        let exp_bytes = gs + us + ds;
        // CudaBackend::new_auto already keeps a 256 MiB OS/driver headroom; retain a small
        // scratch margin here so ~130 extra hot experts fit in VRAM instead of idling.
        const VRAM_RESERVE: usize = 32 * 1024 * 1024;
        // Default 0 avoids linear-scan churn (`pre=0.7-0.9ms` -> `0.2ms`, peaking at 47.0ms/tok / 21.3 tok/s).
        // Set AIRTIER_Q4_SWAP_MARGIN=2 to enable adaptive replacement on long multi-topic prompts.
        let swap_margin: u32 = std::env::var("AIRTIER_Q4_SWAP_MARGIN")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        let max_swaps: usize = std::env::var("AIRTIER_MAX_SWAPS_PER_TOK")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(1);
        let expert_limit: usize = std::env::var("AIRTIER_EXPERT_LIMIT")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(usize::MAX);
        for slot in 0..tk {
            let eid = top[slot].0;
            self.exp_pin_total += 1;
            let h = self.exp_heat[layer][eid].saturating_add(1);
            self.exp_heat[layer][eid] = h;
            let mut pinned = self.exp_pinned[layer][eid];
            if !pinned && can_pin && h >= 2 {
                if self.exp_pinned_count < expert_limit
                    && self.backend.remaining_vram_bytes() >= exp_bytes + VRAM_RESERVE
                {
                    let g_ok = self.backend.cache_weight_if_fits(&gb[eid * gs..(eid + 1) * gs]);
                    let u_ok = g_ok && self.backend.cache_weight_if_fits(&ub[eid * us..(eid + 1) * us]);
                    let d_ok = u_ok && self.backend.cache_weight_if_fits(&db[eid * ds..(eid + 1) * ds]);
                    if d_ok {
                        self.exp_pinned[layer][eid] = true;
                        self.exp_pinned_list[layer].push(eid);
                        self.exp_pinned_count += 1;
                        pinned = true;
                    } else {
                        if g_ok {
                            self.backend.free_weight(&gb[eid * gs..(eid + 1) * gs]);
                        }
                        if u_ok {
                            self.backend.free_weight(&ub[eid * us..(eid + 1) * us]);
                        }
                    }
                } else if swap_margin > 0
                    && self.exp_swaps_this_tok < max_swaps
                    && h >= self.exp_min_pinned_heat.saturating_add(swap_margin)
                {
                    // Find the coldest pinned expert across all layers not active in this layer,
                    // tracking global minimum heat so subsequent misses skip the scan in O(1).
                    let mut victim: Option<(u32, usize, usize, usize)> = None;
                    let mut global_min = u32::MAX;
                    for vl in 0..self.exp_pinned_list.len() {
                        for (idx, &ve) in self.exp_pinned_list[vl].iter().enumerate() {
                            let vh = self.exp_heat[vl][ve];
                            if vh < global_min {
                                global_min = vh;
                            }
                            if vl == layer && top[..tk].iter().any(|&(ae, _)| ae == ve) {
                                continue;
                            }
                            if h >= vh.saturating_add(swap_margin) {
                                match victim {
                                    Some((bh, _, _, _)) if bh <= vh => {}
                                    _ => victim = Some((vh, vl, ve, idx)),
                                }
                            }
                        }
                    }
                    self.exp_min_pinned_heat = if global_min == u32::MAX { 0 } else { global_min };
                    if let Some((_vh, vl, ve, vidx)) = victim {
                        let vlc = &self.layer_cache[vl];
                        let vgb = vlc.gate_exps.data;
                        let vub = vlc.up_exps.data;
                        let vdb = vlc.down_exps.data;
                        let vgs = vgb.len() / n_exp;
                        let vus = vub.len() / n_exp;
                        let vds = vdb.len() / n_exp;
                        self.backend.free_weight(&vgb[ve * vgs..(ve + 1) * vgs]);
                        self.backend.free_weight(&vub[ve * vus..(ve + 1) * vus]);
                        self.backend.free_weight(&vdb[ve * vds..(ve + 1) * vds]);
                        self.exp_pinned[vl][ve] = false;
                        self.exp_pinned_list[vl].swap_remove(vidx);
                        self.exp_pinned_count = self.exp_pinned_count.saturating_sub(1);
                        let g_ok = self.backend.cache_weight_if_fits(&gb[eid * gs..(eid + 1) * gs]);
                        let u_ok = g_ok && self.backend.cache_weight_if_fits(&ub[eid * us..(eid + 1) * us]);
                        let d_ok = u_ok && self.backend.cache_weight_if_fits(&db[eid * ds..(eid + 1) * ds]);
                        if d_ok {
                            self.exp_pinned[layer][eid] = true;
                            self.exp_pinned_list[layer].push(eid);
                            self.exp_pinned_count += 1;
                            self.exp_swaps_this_tok += 1;
                            pinned = true;
                        } else {
                            if g_ok {
                                self.backend.free_weight(&gb[eid * gs..(eid + 1) * gs]);
                            }
                            if u_ok {
                                self.backend.free_weight(&ub[eid * us..(eid + 1) * us]);
                            }
                        }
                    }
                }
            }
            if pinned {
                self.exp_pin_hits += 1;
                gpu_slots[n_gpu] = slot;
                n_gpu += 1;
            } else {
                cpu_slots[n_cpu] = slot;
                n_cpu += 1;
            }
        }
        let cpu_slots = &cpu_slots[..n_cpu];
        let gpu_slots = &gpu_slots[..n_gpu];

        // Launch shared expert + VRAM-pinned routed experts asynchronously BEFORE starting
        // CPU par_iter so zero Rayon workers block inside cudaStreamSynchronize!
        if let (Some(t), Some(te)) = (prof_moe.then(std::time::Instant::now), t_moe_entry) {
            self.prof_moe_pre_ns += t.duration_since(te).as_nanos();
        }
        let t_join = prof_moe.then(std::time::Instant::now);
        let mut gpu_exp_slices = [(&[][..], &[][..], &[][..]); 16];
        for (i, &slot) in gpu_slots.iter().enumerate() {
            let eid = top[slot].0;
            gpu_exp_slices[i] = (
                &gb[eid * gs..(eid + 1) * gs],
                &ub[eid * us..(eid + 1) * us],
                &db[eid * ds..(eid + 1) * ds],
            );
        }
        let gpu_exp_slices = &gpu_exp_slices[..n_gpu];
        let shared_meta = match (sh_gate, sh_up, sh_down) {
            (Some(sg), Some(su), Some(sd)) => Some((sg.data, sg.ty, su.data, su.ty, sd.data, sd.ty, sh_ffn)),
            _ => None,
        };
        let has_shared = shared_meta.is_some();
        let tg0 = prof_moe.then(std::time::Instant::now);
        let gpu_launched = self.backend.try_qwen4_moe_pinned_launch(
            shared_meta,
            gpu_exp_slices,
            gt, ut, dt,
            dim, exp_ffn,
            cur,
        );

        let (cpu_gu_ns, cpu_q_ns, cpu_dn_ns) = if n_cpu == 0 {
            (0u128, 0u128, 0u128)
        } else {
            let t0 = prof_moe.then(std::time::Instant::now);
            // Phase 1: fused gate+up+SiLU split to keep all CPU threads saturated
            // even when 40-50% of experts are pinned on GPU (n_cpu = 2..5).
            let target_chunks = if n_cpu <= 3 { 8 } else if n_cpu <= 5 { 6 } else { 4 };
            let gu_chunk = ((exp_ffn + target_chunks - 1) / target_chunks).max(64);
            let chunks_per_exp = (exp_ffn + gu_chunk - 1) / gu_chunk;
            let inter_ptr = exp_inter.as_mut_ptr() as usize;
            let mut q8_ptrs = [0usize; 16];
            for (i, q) in q8k_exp.iter_mut().enumerate().take(tk) {
                q8_ptrs[i] = q as *mut iq_quants::Q8KRow as usize;
            }

            let n_gu_tasks = n_cpu * chunks_per_exp;
            (0..n_gu_tasks).into_par_iter().for_each(|ti| {
                let ci = ti / chunks_per_exp;
                let c_idx = ti % chunks_per_exp;
                let slot = cpu_slots[ci];
                let eid = top[slot].0;
                let r0 = c_idx * gu_chunk;
                let nr = gu_chunk.min(exp_ffn - r0);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (inter_ptr as *mut f32).add(slot * exp_ffn + r0),
                        nr,
                    )
                };
                let g_slice = &gb[eid * gs + r0 * g_row_bytes..eid * gs + (r0 + nr) * g_row_bytes];
                let u_slice = &ub[eid * us + r0 * u_row_bytes..eid * us + (r0 + nr) * u_row_bytes];
                let mut u_buf = [0.0f32; 512];
                let _ = airtier_backend::matvec_q8k_serial(g_slice, gt, nr, dim, cur, q8k_cur, dst);
                if nr <= u_buf.len() {
                    let u_dst = &mut u_buf[..nr];
                    let _ = airtier_backend::matvec_q8k_serial(u_slice, ut, nr, dim, cur, q8k_cur, u_dst);
                    for i in 0..nr {
                        dst[i] = silu(dst[i]) * u_dst[i];
                    }
                } else {
                    let mut uv = vec![0.0f32; nr];
                    let _ = airtier_backend::matvec_q8k_serial(u_slice, ut, nr, dim, cur, q8k_cur, &mut uv);
                    for i in 0..nr {
                        dst[i] = silu(dst[i]) * uv[i];
                    }
                }
            });

            let t1 = prof_moe.then(std::time::Instant::now);
            // Quantize each CPU expert's intermediate activation to Q8_K once.
            cpu_slots.par_iter().for_each(|&slot| {
                let x_inter = unsafe {
                    std::slice::from_raw_parts(
                        (inter_ptr as *const f32).add(slot * exp_ffn),
                        exp_ffn,
                    )
                };
                let qrow = unsafe { &mut *(q8_ptrs[slot] as *mut iq_quants::Q8KRow) };
                iq_quants::quantize_row_q8_k_into(x_inter, qrow);
            });

            let t2 = prof_moe.then(std::time::Instant::now);
            // Phase 2: down projection split to keep all CPU threads saturated.
            let dn_target = if n_cpu <= 3 { 8 } else if n_cpu <= 5 { 6 } else { 4 };
            let dn_chunk = ((dim + dn_target - 1) / dn_target).max(128);
            let dn_chunks_per_exp = (dim + dn_chunk - 1) / dn_chunk;
            let outs_ptr = exp_outs.as_mut_ptr() as usize;
            let n_dn_tasks = n_cpu * dn_chunks_per_exp;
            (0..n_dn_tasks).into_par_iter().for_each(|ti| {
                let ci = ti / dn_chunks_per_exp;
                let c_idx = ti % dn_chunks_per_exp;
                let slot = cpu_slots[ci];
                let eid = top[slot].0;
                let r0 = c_idx * dn_chunk;
                let nr = dn_chunk.min(dim - r0);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (outs_ptr as *mut f32).add(slot * dim + r0),
                        nr,
                    )
                };
                let x_inter = unsafe {
                    std::slice::from_raw_parts(
                        (inter_ptr as *const f32).add(slot * exp_ffn),
                        exp_ffn,
                    )
                };
                let qrow = unsafe { &*(q8_ptrs[slot] as *const iq_quants::Q8KRow) };
                let d_slice = &db[eid * ds + r0 * d_row_bytes..eid * ds + (r0 + nr) * d_row_bytes];
                let _ = airtier_backend::matvec_q8k_serial(d_slice, dt, nr, exp_ffn, x_inter, qrow, dst);
            });
            let t3 = prof_moe.then(std::time::Instant::now);
            let elapsed = |a: Option<std::time::Instant>, b: Option<std::time::Instant>| -> u128 {
                match (a, b) {
                    (Some(a), Some(b)) => b.duration_since(a).as_nanos(),
                    _ => 0,
                }
            };
            (elapsed(t0, t1), elapsed(t1, t2), elapsed(t2, t3))
        };

        let sh_out = &mut self.sc_sh_out[..dim];
        let gpu_flat = &mut self.sc_gpu_flat[..n_gpu * dim];
        let synced = gpu_launched
            && self.backend.try_qwen4_moe_pinned_sync(
                n_gpu,
                dim,
                if has_shared { Some(sh_out) } else { None },
                gpu_flat,
            );
        if synced {
            if !has_shared {
                sh_out.fill(0.0);
            } else if let Some(sgi) = sh_gate_inp {
                let mut sgv = [0.0f32; 1];
                let _ = self.cpu.matvec(sgi.data, sgi.ty, 1, dim, cur, &mut sgv);
                let g_s = sigmoid(sgv[0]);
                for v in sh_out.iter_mut() {
                    *v *= g_s;
                }
            }
            for (j, &slot) in gpu_slots.iter().enumerate() {
                exp_outs[slot * dim..(slot + 1) * dim]
                    .copy_from_slice(&gpu_flat[j * dim..(j + 1) * dim]);
            }
        } else {
            sh_out.fill(0.0);
            if let (Some(sg), Some(su), Some(sd)) = (sh_gate, sh_up, sh_down) {
                let mut g = vec![0.0f32; sh_ffn];
                let mut u = vec![0.0f32; sh_ffn];
                let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                    (sg.data, sg.ty, sh_ffn, &mut g),
                    (su.data, su.ty, sh_ffn, &mut u),
                ];
                let _ = self.backend.matvec_batch_same_x(cur, &mut ops);
                for i in 0..sh_ffn {
                    g[i] = silu(g[i]) * u[i];
                }
                let _ = self.backend.matvec(sd.data, sd.ty, dim, sh_ffn, &g, sh_out);
                if let Some(sgi) = sh_gate_inp {
                    let mut sgv = [0.0f32; 1];
                    let _ = self.cpu.matvec(sgi.data, sgi.ty, 1, dim, cur, &mut sgv);
                    let g_s = sigmoid(sgv[0]);
                    for v in sh_out.iter_mut() {
                        *v *= g_s;
                    }
                }
            }
            for (j, &(g_slice, u_slice, d_slice)) in gpu_exp_slices.iter().enumerate() {
                let mut g = vec![0.0f32; exp_ffn];
                let mut u = vec![0.0f32; exp_ffn];
                let slot = gpu_slots[j];
                let eo = &mut exp_outs[slot * dim..(slot + 1) * dim];
                let _ = airtier_backend::matvec_q8k_serial(g_slice, gt, exp_ffn, dim, cur, q8k_cur, &mut g);
                let _ = airtier_backend::matvec_q8k_serial(u_slice, ut, exp_ffn, dim, cur, q8k_cur, &mut u);
                for i in 0..exp_ffn {
                    g[i] = silu(g[i]) * u[i];
                }
                let _ = airtier_backend::matvec_serial(d_slice, dt, dim, exp_ffn, &g, eo);
            }
        }
        let tg1 = prof_moe.then(std::time::Instant::now);
        let gpu_moe_ns = match (tg0, tg1) {
            (Some(a), Some(b)) => b.duration_since(a).as_nanos(),
            _ => 0,
        };

        self.prof_cpu_gu_ns += cpu_gu_ns;
        self.prof_cpu_quant_ns += cpu_q_ns;
        self.prof_cpu_dn_ns += cpu_dn_ns;
        self.prof_gpu_moe_ns += gpu_moe_ns;
        let t_post = prof_moe.then(std::time::Instant::now);
        if let (Some(tj), Some(tp)) = (t_join, t_post) {
            self.prof_moe_join_ns += tp.duration_since(tj).as_nanos();
        }
        out.copy_from_slice(sh_out);
        for (slot, &(_, w)) in top[..tk].iter().enumerate() {
            let eo = &exp_outs[slot * dim..(slot + 1) * dim];
            for i in 0..dim {
                out[i] += w * eo[i];
            }
        }
        if let Some(tp) = t_post {
            self.prof_moe_post_ns += tp.elapsed().as_nanos();
        }
        Ok(())
    }

    /// Batched MoE across `nb` tokens at `layer`: evaluates every touched routed expert **once**
    /// across all tokens that select it (`group_routes_by_expert`), dramatically cutting RAM
    /// bandwidth on prefill and `ngram` verify batches.
    fn run_moe_batch(
        &mut self,
        layer: usize,
        curs: &[Vec<f32>],
        router_logits: &mut [Vec<f32>],
        logits_ready: &[bool],
        outs: &mut [Vec<f32>],
    ) -> Result<(), EngineError> {
        let nb = curs.len();
        if nb == 0 {
            return Ok(());
        }
        let dim = self.qcfg.dim;
        let n_exp = self.qcfg.expert_count;
        let top_k = self.qcfg.expert_used_count.min(16);
        let exp_ffn = self.qcfg.expert_ffn_dim;
        let sh_ffn = self.qcfg.shared_ffn_dim;
        let w_scale = self.qcfg.expert_weights_scale;
        let lc = &self.layer_cache[layer];

        let mut routes: Vec<(usize, usize, f32)> = Vec::with_capacity(nb * top_k);
        for t in 0..nb {
            if !logits_ready[t] {
                let rb = lc.gate_inp;
                self.backend
                    .matvec(rb.data, rb.ty, n_exp, dim, &curs[t], &mut router_logits[t])
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
            }
            self.backend.softmax(&mut router_logits[t]);
            let mut top = [(0usize, f32::NEG_INFINITY); 16];
            for (i, &v) in router_logits[t].iter().enumerate() {
                if v > top[top_k - 1].1 {
                    top[top_k - 1] = (i, v);
                    let mut j = top_k - 1;
                    while j > 0 && top[j].1 > top[j - 1].1 {
                        top.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let w_sum: f32 = top[..top_k].iter().map(|&(_, w)| w).sum::<f32>().max(1e-6);
            for &(eid, w) in &top[..top_k] {
                routes.push((t, eid, (w / w_sum) * w_scale));
            }
        }

        let grouped = group_routes_by_expert(&routes);
        let gb = lc.gate_exps.data;
        let gt = lc.gate_exps.ty;
        let ub = lc.up_exps.data;
        let ut = lc.up_exps.ty;
        let db = lc.down_exps.data;
        let dt = lc.down_exps.ty;
        let gs = gb.len() / n_exp;
        let us = ub.len() / n_exp;
        let ds = db.len() / n_exp;
        let sh_gate = lc.sh_gate;
        let sh_up = lc.sh_up;
        let sh_down = lc.sh_down;
        let sh_gate_inp = lc.sh_gate_inp;

        // Update heat and pin hot experts into spare VRAM (same budget/reserve rules as `run_moe`).
        // Always reserve VRAM for `lm_head` before pinning experts (otherwise prefill batch
        // pinning steals `lm_head`'s ~400 MiB and drops decode `lm` from 4.4ms GPU to 80ms CPU).
        let can_pin = self.tokens_seen >= 1 && std::env::var("AIRTIER_Q4_PIN").as_deref() != Ok("0");
        if can_pin {
            let _ = self.backend.cache_weight_if_fits(self.lm_head.data);
        }
        let exp_bytes = gs + us + ds;
        const VRAM_RESERVE: usize = 32 * 1024 * 1024;
        let expert_limit: usize = std::env::var("AIRTIER_EXPERT_LIMIT")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(usize::MAX);
        for (eid, tw) in &grouped {
            let eid = *eid;
            if eid >= n_exp {
                continue;
            }
            let h = self.exp_heat[layer][eid].saturating_add(tw.len() as u32);
            self.exp_heat[layer][eid] = h;
            if !self.exp_pinned[layer][eid]
                && can_pin
                && h >= 2
                && self.exp_pinned_count < expert_limit
                && self.backend.remaining_vram_bytes() >= exp_bytes + VRAM_RESERVE
            {
                let g_ok = self.backend.cache_weight_if_fits(&gb[eid * gs..(eid + 1) * gs]);
                let u_ok = g_ok && self.backend.cache_weight_if_fits(&ub[eid * us..(eid + 1) * us]);
                let d_ok = u_ok && self.backend.cache_weight_if_fits(&db[eid * ds..(eid + 1) * ds]);
                if d_ok {
                    self.exp_pinned[layer][eid] = true;
                    self.exp_pinned_list[layer].push(eid);
                    self.exp_pinned_count += 1;
                } else {
                    if g_ok {
                        self.backend.free_weight(&gb[eid * gs..(eid + 1) * gs]);
                    }
                    if u_ok {
                        self.backend.free_weight(&ub[eid * us..(eid + 1) * us]);
                    }
                }
            }
        }

        // Partition unique experts into VRAM-pinned (GPU) vs cold (CPU grouped).
        let mut cold_experts: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut per_tok_gpu: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nb];
        for (eid, tw) in grouped {
            if eid < n_exp && self.exp_pinned[layer][eid] {
                for &(t, w) in &tw {
                    per_tok_gpu[t].push((eid, w));
                }
            } else {
                cold_experts.push((eid, tw));
            }
        }

        // Pre-quantize each token's activation once to Q8_K.
        let mut q8k_curs: Vec<iq_quants::Q8KRow> = (0..nb)
            .map(|_| iq_quants::Q8KRow::with_capacity_cols(dim))
            .collect();
        for t in 0..nb {
            iq_quants::quantize_row_q8_k_into(&curs[t], &mut q8k_curs[t]);
        }

        for out in outs.iter_mut() {
            out.fill(0.0);
        }

        let shared_meta = match (sh_gate, sh_up, sh_down) {
            (Some(sg), Some(su), Some(sd)) => {
                Some((sg.data, sg.ty, su.data, su.ty, sd.data, sd.ty, sh_ffn))
            }
            _ => None,
        };
        let has_shared = shared_meta.is_some();

        // Kick off token 0's shared + VRAM-pinned experts asynchronously BEFORE CPU cold_experts
        // so GPU compute overlaps with the parallel CPU cold-expert sweep.
        let mut gpu_slices0 = [(&[][..], &[][..], &[][..]); 16];
        let n_gpu0 = per_tok_gpu[0].len().min(16);
        for (i, &(eid, _)) in per_tok_gpu[0].iter().take(n_gpu0).enumerate() {
            gpu_slices0[i] = (
                &gb[eid * gs..(eid + 1) * gs],
                &ub[eid * us..(eid + 1) * us],
                &db[eid * ds..(eid + 1) * ds],
            );
        }
        let gpu_launched0 = self.backend.try_qwen4_moe_pinned_launch(
            shared_meta,
            &gpu_slices0[..n_gpu0],
            gt,
            ut,
            dt,
            dim,
            exp_ffn,
            &curs[0],
        );

        // Evaluate each touched COLD routed expert once in parallel across all routed tokens.
        let partials: Vec<Vec<(usize, f32, Vec<f32>)>> = cold_experts
            .par_iter()
            .map(|(eid, tok_weights)| {
                let g_slice = &gb[*eid * gs..(*eid + 1) * gs];
                let u_slice = &ub[*eid * us..(*eid + 1) * us];
                let d_slice = &db[*eid * ds..(*eid + 1) * ds];
                let mut g = vec![0.0f32; exp_ffn];
                let mut u = vec![0.0f32; exp_ffn];
                let mut qrow = iq_quants::Q8KRow::with_capacity_cols(exp_ffn);
                let mut res = Vec::with_capacity(tok_weights.len());
                for &(t, w) in tok_weights {
                    let _ = airtier_backend::matvec_q8k_serial(
                        g_slice, gt, exp_ffn, dim, &curs[t], &q8k_curs[t], &mut g,
                    );
                    let _ = airtier_backend::matvec_q8k_serial(
                        u_slice, ut, exp_ffn, dim, &curs[t], &q8k_curs[t], &mut u,
                    );
                    for i in 0..exp_ffn {
                        g[i] = silu(g[i]) * u[i];
                    }
                    iq_quants::quantize_row_q8_k_into(&g, &mut qrow);
                    let mut eo = vec![0.0f32; dim];
                    let _ = airtier_backend::matvec_q8k_serial(
                        d_slice, dt, dim, exp_ffn, &g, &qrow, &mut eo,
                    );
                    res.push((t, w, eo));
                }
                res
            })
            .collect();

        // Sync token 0 GPU result and run tokens 1..nb on GPU (shared + pinned experts).
        let sh_out = &mut self.sc_sh_out[..dim];
        for t in 0..nb {
            let n_gpu_t = per_tok_gpu[t].len().min(16);
            let mut gpu_slices = [(&[][..], &[][..], &[][..]); 16];
            for (i, &(eid, _)) in per_tok_gpu[t].iter().take(n_gpu_t).enumerate() {
                gpu_slices[i] = (
                    &gb[eid * gs..(eid + 1) * gs],
                    &ub[eid * us..(eid + 1) * us],
                    &db[eid * ds..(eid + 1) * ds],
                );
            }
            let launched = if t == 0 {
                gpu_launched0
            } else {
                self.backend.try_qwen4_moe_pinned_launch(
                    shared_meta,
                    &gpu_slices[..n_gpu_t],
                    gt,
                    ut,
                    dt,
                    dim,
                    exp_ffn,
                    &curs[t],
                )
            };
            let gpu_flat = &mut self.sc_gpu_flat[..n_gpu_t * dim];
            let synced = launched
                && self.backend.try_qwen4_moe_pinned_sync(
                    n_gpu_t,
                    dim,
                    if has_shared { Some(sh_out) } else { None },
                    gpu_flat,
                );
            if synced {
                if has_shared {
                    let mut g_s = 1.0f32;
                    if let Some(sgi) = sh_gate_inp {
                        let mut sgv = [0.0f32; 1];
                        let _ = self.cpu.matvec(sgi.data, sgi.ty, 1, dim, &curs[t], &mut sgv);
                        g_s = sigmoid(sgv[0]);
                    }
                    let out = &mut outs[t];
                    for i in 0..dim {
                        out[i] += g_s * sh_out[i];
                    }
                }
                let out = &mut outs[t];
                for (j, &(_, w)) in per_tok_gpu[t].iter().take(n_gpu_t).enumerate() {
                    let eo = &gpu_flat[j * dim..(j + 1) * dim];
                    for i in 0..dim {
                        out[i] += w * eo[i];
                    }
                }
            } else {
                // CPU fallback for shared + pinned experts of token t.
                if let (Some(sg), Some(su), Some(sd)) = (sh_gate, sh_up, sh_down) {
                    let mut g = vec![0.0f32; sh_ffn];
                    let mut u = vec![0.0f32; sh_ffn];
                    let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 2] = [
                        (sg.data, sg.ty, sh_ffn, &mut g),
                        (su.data, su.ty, sh_ffn, &mut u),
                    ];
                    let _ = self.backend.matvec_batch_same_x(&curs[t], &mut ops);
                    for i in 0..sh_ffn {
                        g[i] = silu(g[i]) * u[i];
                    }
                    sh_out.fill(0.0);
                    let _ = self.backend.matvec(sd.data, sd.ty, dim, sh_ffn, &g, sh_out);
                    let mut g_s = 1.0f32;
                    if let Some(sgi) = sh_gate_inp {
                        let mut sgv = [0.0f32; 1];
                        let _ = self.cpu.matvec(sgi.data, sgi.ty, 1, dim, &curs[t], &mut sgv);
                        g_s = sigmoid(sgv[0]);
                    }
                    let out = &mut outs[t];
                    for i in 0..dim {
                        out[i] += g_s * sh_out[i];
                    }
                }
                for (j, &(g_slice, u_slice, d_slice)) in gpu_slices[..n_gpu_t].iter().enumerate() {
                    let w = per_tok_gpu[t][j].1;
                    let mut g = vec![0.0f32; exp_ffn];
                    let mut u = vec![0.0f32; exp_ffn];
                    let mut eo = vec![0.0f32; dim];
                    let _ = airtier_backend::matvec_q8k_serial(
                        g_slice, gt, exp_ffn, dim, &curs[t], &q8k_curs[t], &mut g,
                    );
                    let _ = airtier_backend::matvec_q8k_serial(
                        u_slice, ut, exp_ffn, dim, &curs[t], &q8k_curs[t], &mut u,
                    );
                    for i in 0..exp_ffn {
                        g[i] = silu(g[i]) * u[i];
                    }
                    let _ = airtier_backend::matvec_serial(d_slice, dt, dim, exp_ffn, &g, &mut eo);
                    let out = &mut outs[t];
                    for i in 0..dim {
                        out[i] += w * eo[i];
                    }
                }
            }
        }

        for exp_res in partials {
            for (t, w, eo) in exp_res {
                let out = &mut outs[t];
                for i in 0..dim {
                    out[i] += w * eo[i];
                }
            }
        }
        Ok(())
    }

    /// Try the single-sync fused CUDA path for a recurrent layer:
    /// HC-attn mix -> GDN step -> device residual combine -> HC-ffn mix.
    #[allow(clippy::too_many_arguments)]
    fn try_fused_recurrent(
        &mut self,
        layer: usize,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        res_out: Option<&mut [f32]>,
        cur_out: &mut [f32],
        inj_out: &mut [f32],
    ) -> Option<Result<(), EngineError>> {
        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let lr = self.qcfg.hc_low_rank;
        let eps = self.qcfg.rms_norm_eps;
        let head_k = self.qcfg.ssm_state_size;
        let n_k = self.qcfg.ssm_group_count;
        let n_v = self.qcfg.ssm_time_step_rank;
        let conv_k = self.qcfg.ssm_conv_kernel;
        let lc = &self.layer_cache[layer];
        let hc_attn_down = lc.hc_attn_di.or(lc.hc_attn_d)?;
        let hc_ffn_down = lc.hc_ffn_di.or(lc.hc_ffn_d)?;
        let qkvz = lc.attn_qkv_gate?;
        let ba = lc.ssm_beta_alpha?;
        let outw = lc.ssm_out?;
        let mut call = airtier_backend::Qwen4RecurrentLayer {
            hc_attn_norm: &lc.hc_attn_norm,
            hc_attn_down: (hc_attn_down.data, hc_attn_down.ty),
            hc_attn_up: (lc.hc_attn_u.data, lc.hc_attn_u.ty),
            hc_ffn_norm: &lc.hc_ffn_norm,
            hc_ffn_down: (hc_ffn_down.data, hc_ffn_down.ty),
            hc_ffn_up: (lc.hc_ffn_u.data, lc.hc_ffn_u.ty),
            gate_inp: (lc.gate_inp.data, lc.gate_inp.ty),
            n_exp: self.qcfg.expert_count,
            qkvz_w: (qkvz.data, qkvz.ty),
            ba_w: (ba.data, ba.ty),
            out_w: (outw.data, outw.ty),
            conv_w: &lc.ssm_conv_w,
            ssm_a: &lc.ssm_a,
            ssm_dt: &lc.ssm_dt,
            ssm_norm: &lc.ssm_norm,
            ssm_state: &mut self.ssm_states[layer],
            conv_state: &mut self.conv_states[layer],
            dim,
            n_hc: hc,
            lr,
            n_k,
            n_v,
            head_k,
            conv_k,
            eps,
        };
        let res = self.backend.try_qwen4_recurrent_layer_devres(
            &mut call,
            res_in,
            prev_combine,
            res_out,
            cur_out,
            inj_out,
            &mut self.sc_r_logits,
        )?;
        Some(res.map_err(|e| EngineError::Backend(e.to_string())))
    }

    /// Try the single-sync fused CUDA path for a full-attention layer:
    /// HC-attn mix -> QKV/indexer projections -> norm+RoPE -> GPU decode attention
    /// (with sigmoid output gate) -> O projection -> device residual combine ->
    /// HC-ffn mix -> MoE router logits.
    ///
    /// Only used while `seq_len <= indexer_top_k` so the attention set is the
    /// contiguous causal history (pooled indexer top-K falls back to the CPU path).
    #[allow(clippy::too_many_arguments)]
    fn try_fused_full_attn(
        &mut self,
        layer: usize,
        kv_layer: usize,
        block_table: &mut Vec<usize>,
        pos: usize,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        res_out: Option<&mut [f32]>,
        k_out: &mut [f32],
        v_out: &mut [f32],
        idxk_out: &mut [f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
    ) -> Option<Result<(), EngineError>> {
        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let lr = self.qcfg.hc_low_rank;
        let eps = self.qcfg.rms_norm_eps;
        let n_h = self.qcfg.n_heads;
        let n_kv = self.qcfg.n_kv_heads;
        let hd = self.qcfg.head_dim;
        let kv_dim = n_kv * hd;
        let kpool = self.qcfg.compress_ratios.get(layer).copied().unwrap_or(0);
        if pos >= self.qcfg.indexer_top_k || k_out.len() != kv_dim || v_out.len() != kv_dim {
            return None;
        }
        let idx_dim = self.qcfg.indexer_key_len;
        {
            let lc = &self.layer_cache[layer];
            // The fused kernel expects the combined down_inject projection (lr + n_hc rows).
            let hc_attn_down = lc.hc_attn_di?;
            let hc_ffn_down = lc.hc_ffn_di?;
            let attn_q = lc.attn_q?;
            let attn_k = lc.attn_k?;
            let attn_v = lc.attn_v?;
            let attn_o = lc.attn_o?;
            let idx_k_proj = if kpool > 1 {
                lc.idx_k_proj.map(|s| (s.data, s.ty))
            } else {
                None
            };
            let compute_idxk = idx_k_proj.is_some();
            if compute_idxk && idxk_out.len() < idx_dim {
                return None;
            }
            let kv_hist_cap = self.qcfg.indexer_top_k;
            let k_hist = &mut self.k_hist_ram[kv_layer];
            let v_hist = &mut self.v_hist_ram[kv_layer];
            if pos == 0 {
                k_hist.clear();
                v_hist.clear();
            } else if k_hist.len() != pos * kv_dim || v_hist.len() != pos * kv_dim {
                k_hist.resize(pos * kv_dim, 0.0);
                v_hist.resize(pos * kv_dim, 0.0);
                for t in 0..pos {
                    let dst = &mut k_hist[t * kv_dim..(t + 1) * kv_dim];
                    if let Err(e) = self.kv_cache.read_k(block_table, kv_layer, t, dst) {
                        return Some(Err(EngineError::Backend(e.to_string())));
                    }
                    let dst = &mut v_hist[t * kv_dim..(t + 1) * kv_dim];
                    if let Err(e) = self.kv_cache.read_v(block_table, kv_layer, t, dst) {
                        return Some(Err(EngineError::Backend(e.to_string())));
                    }
                }
            }
            let mut call = airtier_backend::Qwen4FullAttnLayer {
                hc_attn_norm: &lc.hc_attn_norm,
                hc_attn_down: (hc_attn_down.data, hc_attn_down.ty),
                hc_attn_up: (lc.hc_attn_u.data, lc.hc_attn_u.ty),
                hc_ffn_norm: &lc.hc_ffn_norm,
                hc_ffn_down: (hc_ffn_down.data, hc_ffn_down.ty),
                hc_ffn_up: (lc.hc_ffn_u.data, lc.hc_ffn_u.ty),
                gate_inp: (lc.gate_inp.data, lc.gate_inp.ty),
                n_exp: self.qcfg.expert_count,
                attn_q: (attn_q.data, attn_q.ty),
                attn_k: (attn_k.data, attn_k.ty),
                attn_v: (attn_v.data, attn_v.ty),
                attn_o: (attn_o.data, attn_o.ty),
                idx_k_proj,
                attn_q_norm: &lc.attn_q_norm,
                attn_k_norm: &lc.attn_k_norm,
                dim,
                n_hc: hc,
                lr,
                n_heads: n_h,
                n_kv_heads: n_kv,
                head_dim: hd,
                rope_dim: self.qcfg.rope_dim,
                rope_theta: self.qcfg.rope_theta,
                pos,
                eps,
                kv_hist_cap,
                idx_dim: if compute_idxk { idx_dim } else { 0 },
            };
            let res = self.backend.try_qwen4_full_attn_layer_devres(
                &mut call,
                res_in,
                prev_combine,
                res_out,
                k_hist,
                v_hist,
                cur_out,
                inj_out,
                &mut self.sc_r_logits,
                k_out,
                v_out,
                idxk_out,
            )?;
            if let Err(e) = res {
                return Some(Err(EngineError::Backend(e.to_string())));
            }
            k_hist.extend_from_slice(k_out);
            v_hist.extend_from_slice(v_out);
            if compute_idxk {
                // Keep raw keys for later QSA pooling once seq_len > indexer_top_k.
                self.idx_raw_k[layer].extend_from_slice(&idxk_out[..idx_dim]);
            }
        }
        if let Err(e) = self.kv_cache.write_kv(block_table, kv_layer, pos, k_out, v_out) {
            return Some(Err(EngineError::Backend(e.to_string())));
        }
        Some(Ok(()))
    }

    pub fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let prof = std::env::var_os("AIRTIER_PROFILE_Q4").is_some();
        let t_all = if prof { Some(std::time::Instant::now()) } else { None };
        let (mut ns_ple, mut ns_hc, mut ns_gdn, mut ns_qsa, mut ns_moe, mut ns_lm) =
            (0u128, 0u128, 0u128, 0u128, 0u128, 0u128);
        self.prof_cpu_gu_ns = 0;
        self.prof_cpu_quant_ns = 0;
        self.prof_cpu_dn_ns = 0;
        self.prof_gpu_moe_ns = 0;
        self.prof_moe_pre_ns = 0;
        self.prof_moe_join_ns = 0;
        self.prof_moe_post_ns = 0;
        self.exp_swaps_this_tok = 0;

        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let hc_dim = dim * hc;
        let n_layers = self.qcfg.n_layers;

        let mut emb = vec![0.0f32; dim];
        self.load_token_embd(token_id, &mut emb)?;
        let tp0 = if prof { Some(std::time::Instant::now()) } else { None };
        let ple_emb = if !self.qcfg.ple_layers.is_empty() {
            self.gather_ple_embd(token_id)?
        } else {
            Vec::new()
        };
        if let Some(t) = tp0 { ns_ple += t.elapsed().as_nanos(); }
        self.token_history.push(token_id);

        let mut res_hc = vec![0.0f32; hc_dim];
        for c in 0..hc {
            res_hc[c * dim..(c + 1) * dim].copy_from_slice(&emb);
        }

        let mut sub_out = vec![0.0f32; dim];
        let mut cur_buf = vec![0.0f32; dim];
        let mut inj_buf = vec![0.0f32; hc];
        let mut prev_inj_buf = vec![0.0f32; hc];
        let mut res_out_buf = vec![0.0f32; hc_dim];
        let kv_dim = self.qcfg.n_kv_heads * self.qcfg.head_dim;
        let mut k_out = vec![0.0f32; kv_dim];
        let mut v_out = vec![0.0f32; kv_dim];
        let mut idxk_out = vec![0.0f32; self.qcfg.indexer_key_len];
        let mut res_on_gpu = false;
        let mut has_prev_combine = false;
        for l in 0..n_layers {
            if self.qcfg.is_ple(l) && !ple_emb.is_empty() {
                if res_on_gpu {
                    self.backend.qwen4_download_devres(&mut res_hc);
                    if has_prev_combine {
                        hc_combine(&mut res_hc, &sub_out, &prev_inj_buf, dim, hc);
                    }
                    res_on_gpu = false;
                    has_prev_combine = false;
                }
                let t = if prof { Some(std::time::Instant::now()) } else { None };
                self.run_ple(l, &ple_emb, &mut res_hc)?;
                if let Some(t) = t { ns_ple += t.elapsed().as_nanos(); }
            }

            let keep_on_gpu = !self.qcfg.ple_layers.iter().any(|&pl| pl > l);
            let res_in = if res_on_gpu { None } else { Some(&res_hc[..]) };
            let prev_combine = if res_on_gpu && has_prev_combine {
                Some((&sub_out[..], &prev_inj_buf[..]))
            } else {
                None
            };
            if self.qcfg.recurrent_layers[l] {
                let t = if prof { Some(std::time::Instant::now()) } else { None };
                let res_out = if keep_on_gpu { None } else { Some(&mut res_out_buf[..]) };
                if let Some(res) = self.try_fused_recurrent(
                    l,
                    res_in,
                    prev_combine,
                    res_out,
                    &mut cur_buf,
                    &mut inj_buf,
                ) {
                    if let Some(t) = t { ns_gdn += t.elapsed().as_nanos(); }
                    res?;
                    if !keep_on_gpu {
                        res_hc.copy_from_slice(&res_out_buf);
                    }
                    sub_out.fill(0.0);
                    let t = if prof { Some(std::time::Instant::now()) } else { None };
                    self.run_moe(l, &cur_buf, &mut sub_out, true)?;
                    if let Some(t) = t { ns_moe += t.elapsed().as_nanos(); }
                    if keep_on_gpu {
                        prev_inj_buf.copy_from_slice(&inj_buf);
                        res_on_gpu = true;
                        has_prev_combine = true;
                    } else {
                        hc_combine(&mut res_hc, &sub_out, &inj_buf, dim, hc);
                        res_on_gpu = false;
                        has_prev_combine = false;
                    }
                    continue;
                }
            } else {
                let kv_layer = self.attn_layer_map[l].unwrap_or(0);
                let t = if prof { Some(std::time::Instant::now()) } else { None };
                let res_out = if keep_on_gpu { None } else { Some(&mut res_out_buf[..]) };
                let fused = self.try_fused_full_attn(
                    l,
                    kv_layer,
                    block_table,
                    pos,
                    res_in,
                    prev_combine,
                    res_out,
                    &mut k_out,
                    &mut v_out,
                    &mut idxk_out,
                    &mut cur_buf,
                    &mut inj_buf,
                );
                if let Some(res) = fused {
                    if let Some(t) = t {
                        ns_qsa += t.elapsed().as_nanos();
                    }
                    res?;
                    if !keep_on_gpu {
                        res_hc.copy_from_slice(&res_out_buf);
                    }
                    sub_out.fill(0.0);
                    let t = if prof { Some(std::time::Instant::now()) } else { None };
                    self.run_moe(l, &cur_buf, &mut sub_out, true)?;
                    if let Some(t) = t {
                        ns_moe += t.elapsed().as_nanos();
                    }
                    if keep_on_gpu {
                        prev_inj_buf.copy_from_slice(&inj_buf);
                        res_on_gpu = true;
                        has_prev_combine = true;
                    } else {
                        hc_combine(&mut res_hc, &sub_out, &inj_buf, dim, hc);
                        res_on_gpu = false;
                        has_prev_combine = false;
                    }
                    continue;
                }
            }

            if res_on_gpu {
                self.backend.qwen4_download_devres(&mut res_hc);
                if has_prev_combine {
                    hc_combine(&mut res_hc, &sub_out, &prev_inj_buf, dim, hc);
                }
                res_on_gpu = false;
                has_prev_combine = false;
            }

            let t = if prof { Some(std::time::Instant::now()) } else { None };
            let (hc_di, hc_d, hc_u, hc_inj, hc_norm) = {
                let lc = &self.layer_cache[l];
                (lc.hc_attn_di, lc.hc_attn_d, lc.hc_attn_u, lc.hc_attn_inj, std::mem::take(&mut self.layer_cache[l].hc_attn_norm))
            };
            let res = self.hc_mix_cached(&res_hc, &hc_norm, hc_di, hc_d, hc_u, hc_inj, Some(&mut inj_buf));
            self.layer_cache[l].hc_attn_norm = hc_norm;
            res?;
            cur_buf.copy_from_slice(&self.sc_hc_mixed);
            if let Some(t) = t { ns_hc += t.elapsed().as_nanos(); }

            sub_out.fill(0.0);
            if self.qcfg.recurrent_layers[l] {
                let t = if prof { Some(std::time::Instant::now()) } else { None };
                self.run_gdn(l, &cur_buf, &mut sub_out)?;
                if let Some(t) = t { ns_gdn += t.elapsed().as_nanos(); }
            } else {
                let t = if prof { Some(std::time::Instant::now()) } else { None };
                let kv_layer = self.attn_layer_map[l].unwrap_or(0);
                self.run_qsa_attn(l, kv_layer, block_table, pos, &cur_buf, &mut sub_out)?;
                if let Some(t) = t { ns_qsa += t.elapsed().as_nanos(); }
            }
            hc_combine(&mut res_hc, &sub_out, &inj_buf, dim, hc);

            let t = if prof { Some(std::time::Instant::now()) } else { None };
            let (hc_di, hc_d, hc_u, hc_inj, hc_norm) = {
                let lc = &self.layer_cache[l];
                (lc.hc_ffn_di, lc.hc_ffn_d, lc.hc_ffn_u, lc.hc_ffn_inj, std::mem::take(&mut self.layer_cache[l].hc_ffn_norm))
            };
            let res = self.hc_mix_cached(&res_hc, &hc_norm, hc_di, hc_d, hc_u, hc_inj, Some(&mut inj_buf));
            self.layer_cache[l].hc_ffn_norm = hc_norm;
            res?;
            cur_buf.copy_from_slice(&self.sc_hc_mixed);
            if let Some(t) = t { ns_hc += t.elapsed().as_nanos(); }

            sub_out.fill(0.0);
            let t = if prof { Some(std::time::Instant::now()) } else { None };
            self.run_moe(l, &cur_buf, &mut sub_out, false)?;
            if let Some(t) = t { ns_moe += t.elapsed().as_nanos(); }
            hc_combine(&mut res_hc, &sub_out, &inj_buf, dim, hc);
        }

        // Final HC mixer replaces output_norm (no separate norm tensor).
        let mut logits = vec![0.0f32; self.config.vocab_size];
        let (fused_opt, fused_t) = {
            let h_norm = std::mem::take(&mut self.hc_head_norm);
            let res_in = if res_on_gpu { None } else { Some(&res_hc[..]) };
            let prev_combine = if res_on_gpu && has_prev_combine {
                Some((&sub_out[..], &inj_buf[..]))
            } else {
                None
            };
            let t = if prof { Some(std::time::Instant::now()) } else { None };
            let r = self.backend.try_qwen4_final_logits_devres(
                res_in,
                prev_combine,
                &h_norm,
                (self.hc_head_down.data, self.hc_head_down.ty),
                (self.hc_head_up.data, self.hc_head_up.ty),
                (self.lm_head.data, self.lm_head.ty),
                dim,
                hc,
                self.qcfg.hc_low_rank,
                self.config.vocab_size,
                self.qcfg.rms_norm_eps,
                &mut logits,
            );
            self.hc_head_norm = h_norm;
            (r, t)
        };
        if let Some(res) = fused_opt {
            if let Some(t) = fused_t { ns_lm += t.elapsed().as_nanos(); }
            res.map_err(|e| EngineError::Backend(e.to_string()))?;
        } else {
            if res_on_gpu {
                self.backend.qwen4_download_devres(&mut res_hc);
                if has_prev_combine {
                    hc_combine(&mut res_hc, &sub_out, &inj_buf, dim, hc);
                }
            }
            let t = if prof { Some(std::time::Instant::now()) } else { None };
            let h_norm = std::mem::take(&mut self.hc_head_norm);
            let res = self.hc_mix_cached(&res_hc, &h_norm, None, Some(self.hc_head_down), self.hc_head_up, None, None);
            self.hc_head_norm = h_norm;
            res?;
            if let Some(t) = t { ns_hc += t.elapsed().as_nanos(); }
            let t = if prof { Some(std::time::Instant::now()) } else { None };
            self.backend
                .matvec(self.lm_head.data, self.lm_head.ty, self.config.vocab_size, dim, &self.sc_hc_mixed, &mut logits)
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            if let Some(t) = t { ns_lm += t.elapsed().as_nanos(); }
        }
        if let Some(t) = t_all {
            let hit_pct = if self.exp_pin_total > 0 {
                100.0 * self.exp_pin_hits as f64 / self.exp_pin_total as f64
            } else {
                0.0
            };
            eprintln!(
                "[q4-prof pos={pos}] tot={:.1}ms ple={:.1} hc={:.1} gdn={:.1} qsa={:.1} moe={:.1} (cpu gu={:.1} q={:.1} dn={:.1} gpu={:.1} pre={:.1} join={:.1} post={:.1}) lm={:.1} pin={} ({:.1}%)",
                t.elapsed().as_secs_f64() * 1e3,
                ns_ple as f64 / 1e6,
                ns_hc as f64 / 1e6,
                ns_gdn as f64 / 1e6,
                ns_qsa as f64 / 1e6,
                ns_moe as f64 / 1e6,
                self.prof_cpu_gu_ns as f64 / 1e6,
                self.prof_cpu_quant_ns as f64 / 1e6,
                self.prof_cpu_dn_ns as f64 / 1e6,
                self.prof_gpu_moe_ns as f64 / 1e6,
                self.prof_moe_pre_ns as f64 / 1e6,
                self.prof_moe_join_ns as f64 / 1e6,
                self.prof_moe_post_ns as f64 / 1e6,
                ns_lm as f64 / 1e6,
                self.exp_pinned_count,
                hit_pct,
            );
        }
        self.tokens_seen += 1;
        Ok(logits)
    }

    /// Batched forward for Qwen4Exp prefill and `ngram` verify rounds: groups MoE routing across
    /// all tokens in each chunk so every touched expert matrix is read from RAM once.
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
        if save_states || token_ids.len() == 1 {
            let mut out_logits = Vec::with_capacity(token_ids.len());
            let mut out_snaps = if save_states {
                Vec::with_capacity(token_ids.len())
            } else {
                Vec::new()
            };
            for (i, &tok) in token_ids.iter().enumerate() {
                let l = self.forward_token(block_table, tok, start_pos + i)?;
                if !last_logits_only || i + 1 == token_ids.len() {
                    out_logits.push(l);
                }
                if save_states {
                    if let Some(s) = ForwardEngine::snapshot_state(self) {
                        out_snaps.push(s);
                    }
                }
            }
            return Ok((out_logits, out_snaps));
        }

        let batch_max: usize = std::env::var("AIRTIER_BATCH_MAX")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(if last_logits_only { 16 } else { 8 });
        let mut out_logits = Vec::with_capacity(if last_logits_only { 1 } else { token_ids.len() });
        let dim = self.qcfg.dim;
        let hc = self.qcfg.n_hc;
        let hc_dim = dim * hc;
        let n_layers = self.qcfg.n_layers;
        let n_exp = self.qcfg.expert_count;
        let kv_dim = self.qcfg.n_kv_heads * self.qcfg.head_dim;

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let chunk_end = (offset + batch_max).min(token_ids.len());
            let chunk = &token_ids[offset..chunk_end];
            let is_last_chunk = chunk_end == token_ids.len();
            let nb = chunk.len();
            let chunk_pos = start_pos + offset;

            if nb == 1 {
                let l = self.forward_token(block_table, chunk[0], chunk_pos)?;
                if !last_logits_only || is_last_chunk {
                    out_logits.push(l);
                }
                offset = chunk_end;
                continue;
            }

            let mut res_hcs: Vec<Vec<f32>> = vec![vec![0.0f32; hc_dim]; nb];
            let mut ple_embs: Vec<Vec<f32>> = Vec::with_capacity(nb);
            let mut emb = vec![0.0f32; dim];
            for t in 0..nb {
                let tok = chunk[t];
                self.load_token_embd(tok, &mut emb)?;
                let ple = if !self.qcfg.ple_layers.is_empty() {
                    self.gather_ple_embd(tok)?
                } else {
                    Vec::new()
                };
                self.token_history.push(tok);
                for c in 0..hc {
                    res_hcs[t][c * dim..(c + 1) * dim].copy_from_slice(&emb);
                }
                ple_embs.push(ple);
            }

            let mut cur_bufs: Vec<Vec<f32>> = vec![vec![0.0f32; dim]; nb];
            let mut inj_bufs: Vec<Vec<f32>> = vec![vec![0.0f32; hc]; nb];
            let mut sub_outs: Vec<Vec<f32>> = vec![vec![0.0f32; dim]; nb];
            let mut router_logits: Vec<Vec<f32>> = vec![vec![0.0f32; n_exp]; nb];
            let mut logits_ready: Vec<bool> = vec![false; nb];
            let mut res_out_buf = vec![0.0f32; hc_dim];
            let mut k_out = vec![0.0f32; kv_dim];
            let mut v_out = vec![0.0f32; kv_dim];
            let mut idxk_out = vec![0.0f32; self.qcfg.indexer_key_len];

            for l in 0..n_layers {
                for t in 0..nb {
                    let pos = chunk_pos + t;
                    if self.qcfg.is_ple(l) && !ple_embs[t].is_empty() {
                        self.run_ple(l, &ple_embs[t], &mut res_hcs[t])?;
                    }
                    if self.qcfg.recurrent_layers[l] {
                        if let Some(res) = self.try_fused_recurrent(
                            l,
                            Some(&res_hcs[t]),
                            None,
                            Some(&mut res_out_buf),
                            &mut cur_bufs[t],
                            &mut inj_bufs[t],
                        ) {
                            res?;
                            res_hcs[t].copy_from_slice(&res_out_buf);
                            router_logits[t].copy_from_slice(&self.sc_r_logits);
                            logits_ready[t] = true;
                            continue;
                        }
                    } else {
                        let kv_layer = self.attn_layer_map[l].unwrap_or(0);
                        if let Some(res) = self.try_fused_full_attn(
                            l,
                            kv_layer,
                            block_table,
                            pos,
                            Some(&res_hcs[t]),
                            None,
                            Some(&mut res_out_buf),
                            &mut k_out,
                            &mut v_out,
                            &mut idxk_out,
                            &mut cur_bufs[t],
                            &mut inj_bufs[t],
                        ) {
                            res?;
                            res_hcs[t].copy_from_slice(&res_out_buf);
                            router_logits[t].copy_from_slice(&self.sc_r_logits);
                            logits_ready[t] = true;
                            continue;
                        }
                    }
                    // CPU fallback for this token at layer l.
                    logits_ready[t] = false;
                    let (hc_di, hc_d, hc_u, hc_inj, hc_norm) = {
                        let lc = &self.layer_cache[l];
                        (
                            lc.hc_attn_di,
                            lc.hc_attn_d,
                            lc.hc_attn_u,
                            lc.hc_attn_inj,
                            std::mem::take(&mut self.layer_cache[l].hc_attn_norm),
                        )
                    };
                    let res = self.hc_mix_cached(&res_hcs[t], &hc_norm, hc_di, hc_d, hc_u, hc_inj, Some(&mut inj_bufs[t]));
                    self.layer_cache[l].hc_attn_norm = hc_norm;
                    res?;
                    cur_bufs[t].copy_from_slice(&self.sc_hc_mixed);
                    sub_outs[t].fill(0.0);
                    if self.qcfg.recurrent_layers[l] {
                        self.run_gdn(l, &cur_bufs[t], &mut sub_outs[t])?;
                    } else {
                        let kv_layer = self.attn_layer_map[l].unwrap_or(0);
                        self.run_qsa_attn(l, kv_layer, block_table, pos, &cur_bufs[t], &mut sub_outs[t])?;
                    }
                    hc_combine(&mut res_hcs[t], &sub_outs[t], &inj_bufs[t], dim, hc);
                    let (hc_di, hc_d, hc_u, hc_inj, hc_norm) = {
                        let lc = &self.layer_cache[l];
                        (
                            lc.hc_ffn_di,
                            lc.hc_ffn_d,
                            lc.hc_ffn_u,
                            lc.hc_ffn_inj,
                            std::mem::take(&mut self.layer_cache[l].hc_ffn_norm),
                        )
                    };
                    let res = self.hc_mix_cached(&res_hcs[t], &hc_norm, hc_di, hc_d, hc_u, hc_inj, Some(&mut inj_bufs[t]));
                    self.layer_cache[l].hc_ffn_norm = hc_norm;
                    res?;
                    cur_bufs[t].copy_from_slice(&self.sc_hc_mixed);
                }

                self.run_moe_batch(l, &cur_bufs, &mut router_logits, &logits_ready, &mut sub_outs)?;
                for t in 0..nb {
                    hc_combine(&mut res_hcs[t], &sub_outs[t], &inj_bufs[t], dim, hc);
                }
            }

            // Compute final logits only for needed tokens (skips all intermediate prefill tokens).
            if !last_logits_only || is_last_chunk {
                let first_t = if last_logits_only { nb - 1 } else { 0 };
                for t in first_t..nb {
                    let mut logits = vec![0.0f32; self.config.vocab_size];
                    let h_norm = std::mem::take(&mut self.hc_head_norm);
                    let fused = self.backend.try_qwen4_final_logits_devres(
                        Some(&res_hcs[t]),
                        None,
                        &h_norm,
                        (self.hc_head_down.data, self.hc_head_down.ty),
                        (self.hc_head_up.data, self.hc_head_up.ty),
                        (self.lm_head.data, self.lm_head.ty),
                        dim,
                        hc,
                        self.qcfg.hc_low_rank,
                        self.config.vocab_size,
                        self.qcfg.rms_norm_eps,
                        &mut logits,
                    );
                    self.hc_head_norm = h_norm;
                    if let Some(res) = fused {
                        res.map_err(|e| EngineError::Backend(e.to_string()))?;
                    } else {
                        let h_norm = std::mem::take(&mut self.hc_head_norm);
                        let res = self.hc_mix_cached(&res_hcs[t], &h_norm, None, Some(self.hc_head_down), self.hc_head_up, None, None);
                        self.hc_head_norm = h_norm;
                        res?;
                        self.backend
                            .matvec(self.lm_head.data, self.lm_head.ty, self.config.vocab_size, dim, &self.sc_hc_mixed, &mut logits)
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                    }
                    out_logits.push(logits);
                }
            }

            self.tokens_seen += nb;
            offset = chunk_end;
        }
        Ok((out_logits, Vec::new()))
    }
}

impl<'a, B: ComputeBackend> ForwardEngine for Qwen4ExpEngine<'a, B> {
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn forward_token(
        &mut self,
        block_table: &mut Vec<usize>,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, EngineError> {
        Qwen4ExpEngine::forward_token(self, block_table, token_id, pos)
    }
    fn forward_tokens_batch(
        &mut self,
        block_table: &mut Vec<usize>,
        token_ids: &[u32],
        start_pos: usize,
        save_states: bool,
        last_logits_only: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<EngineSnapshot>), EngineError> {
        Qwen4ExpEngine::forward_tokens_batch(
            self,
            block_table,
            token_ids,
            start_pos,
            save_states,
            last_logits_only,
        )
    }
    fn kv_allocated_blocks(&self) -> usize {
        self.kv_cache.allocated_blocks()
    }
    fn snapshot_state(&mut self) -> Option<EngineSnapshot> {
        for (ssm, conv) in self.ssm_states.iter_mut().zip(self.conv_states.iter_mut()) {
            if !ssm.is_empty() && !conv.is_empty() {
                self.backend.sync_gdp_state_to_host(ssm, conv);
            }
        }
        let kv_dim = self.qcfg.n_kv_heads * self.qcfg.head_dim;
        let kv_hist_tokens = self
            .k_hist_ram
            .first()
            .map_or(0, |v| if kv_dim > 0 { v.len() / kv_dim } else { 0 });
        let idx_raw_k_lens = self.idx_raw_k.iter().map(|v| v.len()).collect();
        Some(EngineSnapshot {
            ssm_states: self.ssm_states.clone(),
            conv_states: self.conv_states.clone(),
            extra: Some(crate::Qwen4SnapExtra {
                ple_conv_state: self.ple_conv_state.clone(),
                token_history_len: self.token_history.len(),
                kv_hist_tokens,
                idx_raw_k_lens,
            }),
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
        for (ssm, conv) in self.ssm_states.iter().zip(self.conv_states.iter()) {
            if !ssm.is_empty() && !conv.is_empty() {
                self.backend.sync_gdp_state_from_host(ssm, conv);
            }
        }
        if let Some(ex) = &snap.extra {
            if self.ple_conv_state.len() == ex.ple_conv_state.len() {
                self.ple_conv_state.copy_from_slice(&ex.ple_conv_state);
            }
            self.token_history.truncate(ex.token_history_len);
            let kv_dim = self.qcfg.n_kv_heads * self.qcfg.head_dim;
            let keep = ex.kv_hist_tokens * kv_dim;
            for k in &mut self.k_hist_ram {
                if k.len() > keep {
                    k.truncate(keep);
                }
            }
            for v in &mut self.v_hist_ram {
                if v.len() > keep {
                    v.truncate(keep);
                }
            }
            for (l, (dst, &len)) in self.idx_raw_k.iter_mut().zip(ex.idx_raw_k_lens.iter()).enumerate() {
                dst.truncate(len);
                let idx_dim = self.qcfg.indexer_key_len;
                let kpool = self.qcfg.compress_ratios.get(l).copied().unwrap_or(0);
                if kpool > 1 && idx_dim > 0 {
                    let max_pooled = (len / idx_dim) / kpool * idx_dim;
                    self.idx_pooled_k[l].truncate(max_pooled);
                } else {
                    self.idx_pooled_k[l].clear();
                }
            }
        }
    }
}

/// Group `(token_idx, expert_id, weight)` routing decisions by `expert_id` so multi-token
/// prefill batches evaluate each touched cold expert **once** instead of re-faulting per token.
pub fn group_routes_by_expert(routes: &[(usize, usize, f32)]) -> Vec<(usize, Vec<(usize, f32)>)> {
    let mut map: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
        std::collections::BTreeMap::new();
    for &(tok_idx, eid, w) in routes {
        map.entry(eid).or_default().push((tok_idx, w));
    }
    map.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_routes_batches_cold_experts_once() {
        let routes = [
            (0, 12, 0.4),
            (1, 5, 0.6),
            (2, 12, 0.3),
            (3, 5, 0.5),
            (3, 99, 0.2),
        ];
        let grouped = group_routes_by_expert(&routes);
        assert_eq!(grouped.len(), 3);
        assert_eq!(grouped[0], (5, vec![(1, 0.6), (3, 0.5)]));
        assert_eq!(grouped[1], (12, vec![(0, 0.4), (2, 0.3)]));
        assert_eq!(grouped[2], (99, vec![(3, 0.2)]));
    }

    fn sample_cfg() -> Qwen4ExpConfig {
        let recurrent_layers: Vec<bool> = (0..40).map(|i| (i + 1) % 4 != 0).collect();
        Qwen4ExpConfig {
            n_layers: 40,
            nextn_predict_layers: 1,
            dim: 2048,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            n_hc: 4,
            hc_low_rank: 256,
            expert_count: 256,
            expert_used_count: 8,
            expert_ffn_dim: 512,
            shared_ffn_dim: 512,
            expert_weights_scale: 1.0,
            ssm_conv_kernel: 4,
            ssm_group_count: 16,
            ssm_inner_size: 4096,
            ssm_state_size: 128,
            ssm_time_step_rank: 32,
            indexer_heads: 4,
            indexer_key_len: 128,
            indexer_top_k: 2048,
            compress_ratios: vec![0; 41],
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_dim: 128,
            ple_eos_token_id: 248044,
            ple_image_token_id: 248056,
            ple_layer_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            ple_head_offsets: (0..16).map(|i| i * 1000).collect(),
            ple_head_vocab_sizes: vec![1000; 16],
            recurrent_layers,
        }
    }

    #[test]
    fn counts_qwen4exp_layer_types() {
        let cfg = sample_cfg();
        assert_eq!(cfg.n_full_attn(), 10);
        assert_eq!(cfg.n_recurrent(), 30);
        assert_eq!(cfg.ple_layers, vec![1]);
        assert_eq!(cfg.ple_n_heads(), 16);
    }

    #[test]
    fn ple_ngram_hash_resets_at_eos() {
        let cfg = sample_cfg();
        // Missing predecessors and EOS must produce identical n-gram hashes.
        let r_start = ple_ngram_hash_indices(&cfg, 42, &[]);
        let r_after_eos = ple_ngram_hash_indices(&cfg, 42, &[99, 248044]);
        assert_eq!(r_start.len(), 16);
        assert_eq!(r_start, r_after_eos);
        // A different predecessor before the EOS boundary changes the hash.
        let r_ctx = ple_ngram_hash_indices(&cfg, 42, &[10, 20]);
        assert_ne!(r_start, r_ctx);
        // Every index stays inside its assigned [offset, offset + vocab) range.
        for h in 0..16 {
            assert!(r_ctx[h] >= cfg.ple_head_offsets[h] as usize);
            assert!(r_ctx[h] < (cfg.ple_head_offsets[h] + cfg.ple_head_vocab_sizes[h]) as usize);
        }
    }

    #[test]
    fn hc_combine_zero_inject_is_plain_residual_add() {
        let mut res = vec![1.0f32, 2.0, 3.0, 4.0];
        let cur = vec![10.0f32, 20.0];
        let inject = vec![0.0f32, 0.0]; // 2 * sigmoid(0) == 1.0
        hc_combine(&mut res, &cur, &inject, 2, 2);
        assert_eq!(res, vec![11.0, 22.0, 13.0, 24.0]);
    }
}
