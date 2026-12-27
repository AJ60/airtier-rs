use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Tensor element and quantization formats supported by `airtier-rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    BF16,
    FP8,
    Q8_0,
    Q4KM,
    IQ4XS,
}

impl DType {
    /// Approximate bits per parameter including block metadata/scales.
    pub fn bits_per_weight(self) -> f64 {
        match self {
            DType::F32 => 32.0,
            DType::F16 | DType::BF16 => 16.0,
            DType::FP8 => 8.0,
            DType::Q8_0 => 8.5,
            DType::Q4KM => 4.85,
            DType::IQ4XS => 4.25,
        }
    }

    /// Estimate weight size in GiB for a given parameter count (in billions).
    pub fn estimate_size_gib(self, params_b: f64) -> f64 {
        let total_bits = params_b * 1e9 * self.bits_per_weight();
        total_bits / 8.0 / (1024.0_f64.powi(3))
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::FP8 => "fp8",
            DType::Q8_0 => "q8_0",
            DType::Q4KM => "q4_k_m",
            DType::IQ4XS => "iq4_xs",
        };
        f.write_str(name)
    }
}

impl FromStr for DType {
    type Err = AirtierError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(DType::F32),
            "f16" | "fp16" => Ok(DType::F16),
            "bf16" => Ok(DType::BF16),
            "fp8" | "f8" => Ok(DType::FP8),
            "q8_0" | "q8" | "8bit" => Ok(DType::Q8_0),
            "q4_k_m" | "q4km" | "q4" | "4bit" => Ok(DType::Q4KM),
            "iq4_xs" | "iq4xs" => Ok(DType::IQ4XS),
            other => Err(AirtierError::InvalidDType(other.to_string())),
        }
    }
}

/// Memory tier in the 3-tier hierarchy (Strata + AirLLM inspired).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryTier {
    /// GPU VRAM: attention, routers, quantized KV cache, hot MoE experts.
    Vram,
    /// System RAM: warm MoE experts, overflow dense layers, prefix KV cache.
    Ram,
    /// SSD/NVMe storage: cold layer shards, mmap PLE/n-gram tables.
    Ssd,
}

impl fmt::Display for MemoryTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryTier::Vram => f.write_str("VRAM"),
            MemoryTier::Ram => f.write_str("RAM"),
            MemoryTier::Ssd => f.write_str("SSD"),
        }
    }
}

/// Detected GPU metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub compute_cap: Option<String>,
    pub driver_version: Option<String>,
}

/// Detected filesystem volume metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskInfo {
    pub mount_point: String,
    pub total_gib: f64,
    pub free_gib: f64,
    pub seq_read_gbps: Option<f64>,
}

/// Full hardware profile saved by `airtier probe`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub ram_total_gib: f64,
    pub ram_free_gib: f64,
    pub ram_bandwidth_gbps: Option<f64>,
    pub gpus: Vec<GpuInfo>,
    pub disks: Vec<DiskInfo>,
    pub recommended_cache_dir: String,
    pub nvcc_version: Option<String>,
}

/// High-level model spec used by `airtier plan` prior to downloading weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub dtype: DType,
    pub kv_dtype: DType,
    pub context_len: usize,
    pub is_moe: bool,
}

/// Result of the 3-tier memory placement planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementPlan {
    pub model: ModelSpec,
    pub weight_size_gib: f64,
    pub kv_cache_gib: f64,
    pub vram_budget_gib: f64,
    pub vram_used_gib: f64,
    pub ram_budget_gib: f64,
    pub ram_used_gib: f64,
    pub ssd_stream_gib: f64,
    pub primary_mode: String,
    pub estimated_decode_tok_s: f64,
    pub notes: Vec<String>,
}

#[derive(Debug, Error)]
pub enum AirtierError {
    #[error("invalid dtype: {0}")]
    InvalidDType(String),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("profile error: {0}")]
    Profile(String),
}

use thiserror::Error;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_size_estimates_are_reasonable() {
        let qwen_30b_q4 = DType::Q4KM.estimate_size_gib(30.5);
        assert!(qwen_30b_q4 > 15.0 && qwen_30b_q4 < 20.0, "got {qwen_30b_q4}");

        let llama_8b_q4 = DType::Q4KM.estimate_size_gib(8.0);
        assert!(llama_8b_q4 > 4.0 && llama_8b_q4 < 5.5, "got {llama_8b_q4}");
    }

    #[test]
    fn dtype_round_trip() {
        assert_eq!("q4_k_m".parse::<DType>().unwrap(), DType::Q4KM);
        assert_eq!("q8_0".parse::<DType>().unwrap(), DType::Q8_0);
        assert_eq!(DType::IQ4XS.to_string(), "iq4_xs");
    }
}
