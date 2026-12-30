use airtier_format::{GgufFile, MetadataValue};
use serde::Serialize;

/// Layer kind inside `NemoChonk-Nano-95B-A7B-Preview`'s hybrid 40-layer stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum NemochonkLayerKind {
    Mamba2Dense,
    Mamba2Moe,
    SparseMlaDense,
    SparseMlaMoe,
}

/// Complete hyperparameter & per-layer topology parsed from a `nemochonk` GGUF.
#[derive(Debug, Clone, Serialize)]
pub struct NemochonkConfig {
    pub n_layers: usize,
    pub dim: usize,
    pub vocab_size: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_shared_count: usize,
    pub moe_latent_size: usize,
    pub expert_weights_scale: f32,
    pub hyper_connection_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_time_step_rank: usize,
    pub indexer_top_k: usize,
    pub layer_kinds: Vec<NemochonkLayerKind>,
    pub ssm_state_bytes_f32: u64,
}

impl NemochonkConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Option<Self> {
        let arch = gguf.metadata.get("general.architecture")?.as_str()?;
        if arch != "nemochonk" {
            return None;
        }
        let u = |k: &str| {
            gguf.metadata
                .get(&format!("nemochonk.{k}"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize
        };
        let f = |k: &str, d: f32| match gguf.metadata.get(&format!("nemochonk.{k}")) {
            Some(MetadataValue::Float32(v)) => *v,
            Some(MetadataValue::Float64(v)) => *v as f32,
            _ => d,
        };
        let u_arr = |k: &str| -> Vec<usize> {
            match gguf.metadata.get(&format!("nemochonk.{k}")) {
                Some(MetadataValue::Array(items)) => items
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(0) as usize)
                    .collect(),
                _ => Vec::new(),
            }
        };

        let n_layers = u("block_count");
        let head_kv = u_arr("attention.head_count_kv");
        let exp_ffn = u_arr("expert_feed_forward_length");
        let mut layer_kinds = Vec::with_capacity(n_layers);
        let mut ssm_layers = 0usize;
        for i in 0..n_layers {
            let is_attn = head_kv.get(i).copied().unwrap_or(0) > 0;
            let is_moe = exp_ffn.get(i).copied().unwrap_or(0) > 0;
            if !is_attn {
                ssm_layers += 1;
            }
            let kind = match (is_attn, is_moe) {
                (false, false) => NemochonkLayerKind::Mamba2Dense,
                (false, true) => NemochonkLayerKind::Mamba2Moe,
                (true, false) => NemochonkLayerKind::SparseMlaDense,
                (true, true) => NemochonkLayerKind::SparseMlaMoe,
            };
            layer_kinds.push(kind);
        }

        let ssm_inner_size = u("ssm.inner_size");
        let ssm_state_size = u("ssm.state_size");
        let ssm_conv_kernel = u("ssm.conv_kernel");
        let ssm_time_step_rank = u("ssm.time_step_rank");

        // Fixed-size recurrent state per SSM layer (constant memory regardless of 1M context!).
        let per_ssm_state = (ssm_time_step_rank * ssm_state_size * 128
            + ssm_inner_size * ssm_conv_kernel) as u64
            * 4;
        let ssm_state_bytes_f32 = per_ssm_state * ssm_layers as u64;

        Some(Self {
            n_layers,
            dim: u("embedding_length"),
            vocab_size: u("vocab_size"),
            expert_count: u("expert_count"),
            expert_used_count: u("expert_used_count"),
            expert_shared_count: u("expert_shared_count"),
            moe_latent_size: u("moe_latent_size"),
            expert_weights_scale: f("expert_weights_scale", 1.0),
            hyper_connection_count: u("hyper_connection.count"),
            ssm_inner_size,
            ssm_state_size,
            ssm_conv_kernel,
            ssm_time_step_rank,
            indexer_top_k: u("attention.indexer.top_k"),
            layer_kinds,
            ssm_state_bytes_f32,
        })
    }

    pub fn count_kind(&self, target: NemochonkLayerKind) -> usize {
        self.layer_kinds.iter().filter(|&&k| k == target).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_layer_kinds_accurately() {
        let cfg = NemochonkConfig {
            n_layers: 4,
            dim: 3072,
            vocab_size: 262144,
            expert_count: 512,
            expert_used_count: 10,
            expert_shared_count: 1,
            moe_latent_size: 768,
            expert_weights_scale: 3.16,
            hyper_connection_count: 3,
            ssm_inner_size: 1536,
            ssm_state_size: 128,
            ssm_conv_kernel: 4,
            ssm_time_step_rank: 24,
            indexer_top_k: 2048,
            layer_kinds: vec![
                NemochonkLayerKind::Mamba2Dense,
                NemochonkLayerKind::SparseMlaMoe,
                NemochonkLayerKind::Mamba2Moe,
                NemochonkLayerKind::Mamba2Dense,
            ],
            ssm_state_bytes_f32: 0,
        };
        assert_eq!(cfg.count_kind(NemochonkLayerKind::Mamba2Dense), 2);
        assert_eq!(cfg.count_kind(NemochonkLayerKind::SparseMlaMoe), 1);
        assert_eq!(cfg.count_kind(NemochonkLayerKind::Mamba2Moe), 1);
    }
}
