//! Metadata and topology config for `qwen4exp` (Qwen4-Exp / Qwen3.8-Flash-Next) hybrid models.
//!
//! Full forward pass requires implementing:
//! - Hyper-Connections (HC / GatedResidual) with fused `hc_*_down_inject` (`low_rank + n_hc`)
//! - Fused Gated-DeltaNet (`attn_qkv_gate`, `ssm_beta_alpha`)
//! - Qwen Sparse Attention (QSA) indexer (`indexer.q_proj`/`k_proj`/`top_k`)
//! - 256-expert MoE + shared expert (`ffn_*_exps`, `ffn_*_shexp`)
//! - Per-Layer Embeddings (PLE) n-gram hash table (`per_layer_token_embd.weight` `IQ4NL`)

use airtier_format::{GgufFile, MetadataValue};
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
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    pub indexer_heads: usize,
    pub indexer_key_len: usize,
    pub indexer_top_k: usize,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_dim: usize,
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
        let f = |k: &str, d: f32| match gguf.metadata.get(&format!("qwen4exp.{k}")) {
            Some(MetadataValue::Float32(v)) => *v,
            Some(MetadataValue::Float64(v)) => *v as f32,
            _ => d,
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
            ssm_conv_kernel: u("ssm.conv_kernel"),
            ssm_group_count: u("ssm.group_count"),
            ssm_inner_size: u("ssm.inner_size"),
            ssm_state_size: u("ssm.state_size"),
            ssm_time_step_rank: u("ssm.time_step_rank"),
            indexer_heads: u("attention.indexer.head_count"),
            indexer_key_len: u("attention.indexer.key_length"),
            indexer_top_k: u("attention.indexer.top_k"),
            ple_layers,
            ple_ngram_size: u("ple.ngram_size"),
            ple_heads_per_ngram: u("ple.heads_per_ngram"),
            ple_conv_kernel: u("ple.conv_kernel"),
            ple_dim: u("embedding_length_per_layer_input"),
            recurrent_layers,
        })
    }

    pub fn n_recurrent(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| r).count()
    }

    pub fn n_full_attn(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| !r).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_qwen4exp_layer_types() {
        let recurrent_layers: Vec<bool> = (0..40).map(|i| (i + 1) % 4 != 0).collect();
        let cfg = Qwen4ExpConfig {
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
            ssm_conv_kernel: 4,
            ssm_group_count: 16,
            ssm_inner_size: 4096,
            ssm_state_size: 128,
            ssm_time_step_rank: 32,
            indexer_heads: 4,
            indexer_key_len: 128,
            indexer_top_k: 2048,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_dim: 128,
            recurrent_layers,
        };
        assert_eq!(cfg.n_full_attn(), 10);
        assert_eq!(cfg.n_recurrent(), 30);
        assert_eq!(cfg.ple_layers, vec![1]);
    }
}
