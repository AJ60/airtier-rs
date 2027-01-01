use airtier_core::{
    AirtierError, DType, DiskInfo, GpuInfo, HardwareProfile, ModelSpec, PlacementPlan,
};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use sysinfo::{Disks, System};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const VRAM_HEADROOM_GIB: f64 = 0.40; // Reserve ~400 MiB for Windows DWM / OS display
const RAM_FREE_FRACTION: f64 = 0.80; // Use up to 80% of currently free RAM

/// Return the default profile path: `%USERPROFILE%\.airtier\profile.json` (or `$HOME/.airtier/profile.json`).
pub fn default_profile_path() -> PathBuf {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".airtier").join("profile.json")
}

/// Probe hardware specs and optionally run short RAM/SSD bandwidth micro-benchmarks.
pub fn probe_hardware(run_benchmarks: bool, cache_dir_override: Option<&Path>) -> HardwareProfile {
    let mut sys = System::new_all();
    sys.refresh_all();

    let os = System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_string());
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_else(|| "Unknown CPU".to_string());
    let physical_cores = sys.physical_core_count().unwrap_or_else(|| sys.cpus().len());
    let logical_cores = sys.cpus().len();

    let ram_total_gib = sys.total_memory() as f64 / GIB;
    let ram_free_gib = sys.available_memory() as f64 / GIB;

    let gpus = detect_nvidia_gpus();
    let nvcc_version = detect_nvcc_version();

    let sys_disks = Disks::new_with_refreshed_list();
    let mut disks: Vec<DiskInfo> = sys_disks
        .iter()
        .filter(|d| d.total_space() > 0)
        .map(|d| DiskInfo {
            mount_point: d.mount_point().to_string_lossy().to_string(),
            total_gib: d.total_space() as f64 / GIB,
            free_gib: d.available_space() as f64 / GIB,
            seq_read_gbps: None,
        })
        .collect();

    disks.sort_by(|a, b| b.free_gib.total_cmp(&a.free_gib));

    let recommended_cache_dir = cache_dir_override
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| {
            disks
                .first()
                .map(|d| {
                    let p = PathBuf::from(&d.mount_point).join("airtier-cache");
                    p.to_string_lossy().to_string()
                })
                .unwrap_or_else(|| "airtier-cache".to_string())
        });

    let ram_bandwidth_gbps = if run_benchmarks {
        Some(bench_ram_read_gbps(64))
    } else {
        None
    };

    if run_benchmarks {
        if let Some(target_disk) = disks.first_mut() {
            let bench_dir = PathBuf::from(&recommended_cache_dir);
            if let Ok(gbps) = bench_disk_seq_read_gbps(&bench_dir, 64) {
                target_disk.seq_read_gbps = Some(gbps);
            }
        }
    }

    HardwareProfile {
        os,
        cpu_brand,
        physical_cores,
        logical_cores,
        ram_total_gib,
        ram_free_gib,
        ram_bandwidth_gbps,
        gpus,
        disks,
        recommended_cache_dir,
        nvcc_version,
    }
}

pub fn save_profile(profile: &HardwareProfile, path: &Path) -> Result<(), AirtierError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let data = serde_json::to_string_pretty(profile)?;
    fs::write(path, data)?;
    Ok(())
}

pub fn load_profile(path: &Path) -> Result<HardwareProfile, AirtierError> {
    let data = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&data)?)
}

/// Build a 3-tier placement plan (VRAM / RAM / SSD) and rough decode tok/s estimate.
pub fn plan_placement(profile: &HardwareProfile, model: ModelSpec) -> PlacementPlan {
    let weight_size_gib = model.dtype.estimate_size_gib(model.total_params_b);
    let kv_cache_gib = estimate_kv_cache_gib(&model);

    let raw_vram_free_gib = profile
        .gpus
        .first()
        .map(|g| g.vram_free_mib as f64 / 1024.0)
        .unwrap_or(0.0);
    let vram_budget_gib = (raw_vram_free_gib - VRAM_HEADROOM_GIB).max(0.0);
    let ram_budget_gib = (profile.ram_free_gib * RAM_FREE_FRACTION).max(0.0);

    // Policy: keep KV context cache in Tier 2 RAM for ALL supported models so 100% of fast
    // GPU VRAM is dedicated to hot model weights and hot MoE experts.
    let kv_in_ram = kv_cache_gib.min(ram_budget_gib);
    let kv_in_vram = 0.0;

    let remaining_vram = vram_budget_gib;
    let remaining_ram = (ram_budget_gib - kv_in_ram).max(0.0);

    let weights_in_vram = weight_size_gib.min(remaining_vram);
    let rem_after_vram = (weight_size_gib - weights_in_vram).max(0.0);

    let weights_in_ram = rem_after_vram.min(remaining_ram);
    let ssd_stream_gib = (rem_after_vram - weights_in_ram).max(0.0);

    let vram_used_gib = kv_in_vram + weights_in_vram;
    let ram_used_gib = kv_in_ram + weights_in_ram;

    let ram_bw = profile.ram_bandwidth_gbps.unwrap_or(28.0).max(8.0);
    let ssd_bw = profile
        .disks
        .first()
        .and_then(|d| d.seq_read_gbps)
        .unwrap_or(2.0)
        .max(0.3);
    // Typical RTX 3050 laptop VRAM bandwidth ~192 GB/s (effective ~110 GB/s).
    let vram_bw = 110.0;

    // Rough bandwidth-bound decode estimate based on bytes touched per token.
    let active_bytes_gib = model.dtype.estimate_size_gib(model.active_params_b);
    let active_fraction = (active_bytes_gib / weight_size_gib.max(0.001)).clamp(0.01, 1.0);
    let time_s_per_tok = (weights_in_vram * active_fraction) / vram_bw
        + (weights_in_ram * active_fraction) / ram_bw
        + (ssd_stream_gib * active_fraction) / ssd_bw;
    let estimated_decode_tok_s = if time_s_per_tok > 0.0 {
        (1.0 / time_s_per_tok).min(250.0)
    } else {
        0.0
    };

    let mut notes = vec![format!(
        "KV context ({kv_cache_gib:.2} GiB {}) pinned in Tier 2 RAM — 100% of VRAM reserved for hot weights/experts.",
        model.kv_dtype
    )];
    let primary_mode = if ssd_stream_gib > 0.05 {
        notes.push(format!(
            "Model exceeds VRAM+RAM budget; streaming {ssd_stream_gib:.1} GiB from SSD (AirLLM cold tier)."
        ));
        "3-tier (VRAM + RAM + SSD stream)".to_string()
    } else if weights_in_ram > 0.05 {
        if model.is_moe {
            notes.push(
                "MoE hybrid mode: keep attention/routers + hot experts in VRAM, warm experts + KV ctx in RAM (Strata tiering)."
                    .to_string(),
            );
        } else {
            notes.push(
                "Partial offload mode: hot layers in VRAM, overflow layers + KV ctx in RAM."
                    .to_string(),
            );
        }
        "2-tier (VRAM + RAM)".to_string()
    } else {
        notes.push("Full VRAM weight-resident mode (KV context in RAM).".to_string());
        "1-tier weights (VRAM) + RAM KV".to_string()
    };

    if model.kv_dtype == DType::F16 || model.kv_dtype == DType::BF16 {
        notes.push("Tip: switch KV cache to kivi4, turboquant3, q8_0, or q4_0 to fit longer contexts in RAM.".to_string());
    }
    if cfg!(target_os = "windows") && !profile.gpus.is_empty() {
        notes.push(
            "Windows WDDM note: CUDA context init reserves ~400-650 MiB beyond pre-init nvidia-smi free VRAM."
                .to_string(),
        );
    }
    if estimated_decode_tok_s < 2.0 {
        notes.push("Warning: predicted decode speed is <2 tok/s — avoid for long multi-turn agent loops.".to_string());
    }

    PlacementPlan {
        model,
        weight_size_gib,
        kv_cache_gib,
        vram_budget_gib,
        vram_used_gib,
        ram_budget_gib,
        ram_used_gib,
        ssd_stream_gib,
        primary_mode,
        estimated_decode_tok_s,
        notes,
    }
}

/// Rough KV cache size estimate scaled by model parameter count, context length, and KV dtype.
fn estimate_kv_cache_gib(model: &ModelSpec) -> f64 {
    // Baseline: ~0.09 GiB per 1k tokens for an ~8B GQA model at FP16.
    // Scale gently with sqrt(active_params / 8) and linearly with kv bits / 16.
    let size_factor = (model.active_params_b / 8.0).clamp(0.25, 4.0).sqrt();
    let dtype_factor = model.kv_dtype.bits_per_weight() / 16.0;
    let tokens_k = model.context_len as f64 / 1024.0;
    0.09 * size_factor * dtype_factor * tokens_k
}

fn detect_nvidia_gpus() -> Vec<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 6 {
                return None;
            }
            Some(GpuInfo {
                index: parts[0].parse().ok()?,
                name: parts[1].to_string(),
                vram_total_mib: parts[2].parse().ok()?,
                vram_free_mib: parts[3].parse().ok()?,
                compute_cap: Some(parts[4].to_string()).filter(|s| !s.is_empty()),
                driver_version: Some(parts[5].to_string()).filter(|s| !s.is_empty()),
            })
        })
        .collect()
}

fn detect_nvcc_version() -> Option<String> {
    let out = Command::new("nvcc").arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find(|line| line.contains("release"))
        .map(|s| s.trim().to_string())
}

/// Measure sequential multi-threaded host RAM read throughput across all logical cores
/// using contiguous 64-byte cache-line reads (reflects true dual-channel DDR4/DDR5 bandwidth).
fn bench_ram_read_gbps(size_mib: usize) -> f64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let len_u64 = (size_mib * 1024 * 1024) / 8;
    let buf = vec![0x5A5A_5A5A_5A5A_5A5Au64; len_u64];
    let passes = 4usize;
    let chunk = (len_u64 + n_threads - 1) / n_threads;
    let sink = AtomicU64::new(0);
    let start = Instant::now();
    std::thread::scope(|s| {
        for slice in buf.chunks(chunk) {
            let sink_ref = &sink;
            s.spawn(move || {
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                let mut a2 = 0u64;
                let mut a3 = 0u64;
                for _ in 0..passes {
                    for c in slice.chunks_exact(4) {
                        a0 = a0.wrapping_add(c[0]);
                        a1 = a1.wrapping_add(c[1]);
                        a2 = a2.wrapping_add(c[2]);
                        a3 = a3.wrapping_add(c[3]);
                    }
                }
                sink_ref.fetch_add(a0 ^ a1 ^ a2 ^ a3, Ordering::Relaxed);
            });
        }
    });
    std::hint::black_box(sink.load(Ordering::Relaxed));
    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    ((len_u64 * 8 * passes) as f64 / 1e9) / elapsed
}

/// Write and sequentially read back a temporary file to estimate disk throughput.
fn bench_disk_seq_read_gbps(dir: &Path, size_mib: usize) -> Result<f64, AirtierError> {
    let existed = dir.exists();
    fs::create_dir_all(dir)?;
    let tmp_path = dir.join(".airtier_probe_tmp.bin");

    let chunk = vec![0xA5u8; 1024 * 1024]; // 1 MiB
    {
        let mut f = File::create(&tmp_path)?;
        for _ in 0..size_mib {
            f.write_all(&chunk)?;
        }
        f.sync_all()?;
    }

    let mut read_buf = vec![0u8; 1024 * 1024];
    let start = Instant::now();
    {
        let mut f = File::open(&tmp_path)?;
        let mut total = 0usize;
        loop {
            let n = f.read(&mut read_buf)?;
            if n == 0 {
                break;
            }
            total += n;
        }
        std::hint::black_box(total);
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-6);

    let _ = fs::remove_file(&tmp_path);
    if !existed {
        let _ = fs::remove_dir(dir);
    }

    Ok(((size_mib * 1024 * 1024) as f64 / 1e9) / elapsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> HardwareProfile {
        HardwareProfile {
            os: "Windows 11".into(),
            cpu_brand: "AMD Ryzen 7 5800H".into(),
            physical_cores: 8,
            logical_cores: 16,
            ram_total_gib: 31.3,
            ram_free_gib: 23.0,
            ram_bandwidth_gbps: Some(30.0),
            gpus: vec![GpuInfo {
                index: 0,
                name: "RTX 3050 Laptop GPU".into(),
                vram_total_mib: 4096,
                vram_free_mib: 3962,
                compute_cap: Some("8.6".into()),
                driver_version: Some("621.47".into()),
            }],
            disks: vec![DiskInfo {
                mount_point: "D:\\".into(),
                total_gib: 931.5,
                free_gib: 446.4,
                seq_read_gbps: Some(3.0),
            }],
            recommended_cache_dir: "D:\\airtier-cache".into(),
            nvcc_version: Some("release 13.4".into()),
        }
    }

    #[test]
    fn moe_30b_fits_in_two_tiers() {
        let plan = plan_placement(
            &sample_profile(),
            ModelSpec {
                name: "Qwen3-30B-A3B".into(),
                total_params_b: 30.5,
                active_params_b: 3.3,
                dtype: DType::Q4KM,
                kv_dtype: DType::Q8_0,
                context_len: 16384,
                is_moe: true,
            },
        );
        assert!(plan.ssd_stream_gib < 0.01);
        assert!(plan.ram_used_gib > 10.0);
        assert!(plan.estimated_decode_tok_s > 5.0);
    }

    #[test]
    fn dense_70b_spills_to_ssd() {
        let plan = plan_placement(
            &sample_profile(),
            ModelSpec {
                name: "Llama-70B".into(),
                total_params_b: 70.0,
                active_params_b: 70.0,
                dtype: DType::Q4KM,
                kv_dtype: DType::Q8_0,
                context_len: 8192,
                is_moe: false,
            },
        );
        assert!(plan.ssd_stream_gib > 10.0);
        assert!(plan.primary_mode.contains("SSD"));
    }
}
