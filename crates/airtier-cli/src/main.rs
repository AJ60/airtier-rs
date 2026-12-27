use airtier_core::{DType, ModelSpec};
use airtier_format::GgufFile;
use airtier_profile::{
    default_profile_path, load_profile, plan_placement, probe_hardware, save_profile,
};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "airtier",
    version,
    about = "Pure-Rust tiered LLM inference & LoRA engine (AirLLM + llama.cpp + Strata + Magnitude)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Detect CPU, RAM, GPU, disk specs and run quick bandwidth micro-benchmarks.
    Probe {
        /// Skip RAM/disk bandwidth micro-benchmarks.
        #[arg(long)]
        no_bench: bool,
        /// Custom cache directory to benchmark.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Custom path to save profile JSON.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print raw JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Estimate 3-tier memory placement (VRAM / RAM / SSD) and decode tok/s before downloading.
    Plan {
        /// Model label or Hugging Face repo ID.
        #[arg(long, default_value = "custom-model")]
        name: String,
        /// Total model parameters in billions (e.g. 8.0, 30.5, 70.0).
        #[arg(long)]
        params: f64,
        /// Active parameters per token in billions (defaults to total; set lower for MoE).
        #[arg(long)]
        active_params: Option<f64>,
        /// Weight dtype/quantization (f16, bf16, fp8, q8_0, q4_k_m, iq4_xs).
        #[arg(long, default_value = "q4_k_m")]
        dtype: String,
        /// KV cache dtype (f16, q8_0, q4_k_m).
        #[arg(long, default_value = "q8_0")]
        kv_dtype: String,
        /// Target context length in tokens.
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
        /// Mark the model as Mixture-of-Experts (MoE).
        #[arg(long)]
        moe: bool,
        /// Path to saved hardware profile JSON (probes live if missing).
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Print raw JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Inspect a GGUF v2/v3 model file zero-copy via mmap.
    Inspect {
        /// Path to the .gguf file.
        path: PathBuf,
        /// Print raw JSON summary.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Probe {
            no_bench,
            cache_dir,
            out,
            json,
        } => {
            let profile = probe_hardware(!no_bench, cache_dir.as_deref());
            let path = out.unwrap_or_else(default_profile_path);
            save_profile(&profile, &path)
                .with_context(|| format!("failed to save profile to {}", path.display()))?;

            if json {
                println!("{}", serde_json::to_string_pretty(&profile)?);
            } else {
                println!("=== airtier-rs hardware profile ===");
                println!("OS:              {}", profile.os);
                println!(
                    "CPU:             {} ({}C / {}T)",
                    profile.cpu_brand, profile.physical_cores, profile.logical_cores
                );
                print!(
                    "RAM:             {:.1} GiB total / {:.1} GiB free",
                    profile.ram_total_gib, profile.ram_free_gib
                );
                if let Some(bw) = profile.ram_bandwidth_gbps {
                    print!(" ({bw:.1} GB/s seq read)");
                }
                println!();

                if profile.gpus.is_empty() {
                    println!("GPU:             None detected via nvidia-smi");
                } else {
                    for g in &profile.gpus {
                        println!(
                            "GPU [{}]:         {} — {} MiB total / {} MiB free (sm_{}, driver {})",
                            g.index,
                            g.name,
                            g.vram_total_mib,
                            g.vram_free_mib,
                            g.compute_cap.as_deref().unwrap_or("?"),
                            g.driver_version.as_deref().unwrap_or("?"),
                        );
                    }
                }
                if let Some(nvcc) = &profile.nvcc_version {
                    println!("CUDA Toolkit:    {nvcc}");
                }
                println!("Cache dir:       {}", profile.recommended_cache_dir);
                for d in &profile.disks {
                    print!(
                        "Disk {:<10}  {:.1} GiB free / {:.1} GiB total",
                        d.mount_point, d.free_gib, d.total_gib
                    );
                    if let Some(bw) = d.seq_read_gbps {
                        print!(" ({bw:.2} GB/s seq read)");
                    }
                    println!();
                }
                println!("Saved profile:   {}", path.display());
            }
        }
        Commands::Plan {
            name,
            params,
            active_params,
            dtype,
            kv_dtype,
            ctx,
            moe,
            profile,
            json,
        } => {
            let profile_path = profile.unwrap_or_else(default_profile_path);
            let hw = if profile_path.exists() {
                load_profile(&profile_path)?
            } else {
                probe_hardware(false, None)
            };

            let weight_dtype: DType = dtype.parse()?;
            let kv_dtype: DType = kv_dtype.parse()?;
            let active = active_params.unwrap_or(params);
            let model = ModelSpec {
                name,
                total_params_b: params,
                active_params_b: active,
                dtype: weight_dtype,
                kv_dtype,
                context_len: ctx,
                is_moe: moe || active < params * 0.9,
            };

            let plan = plan_placement(&hw, model);
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!("=== airtier-rs placement plan ===");
                println!(
                    "Model:           {} ({:.1}B total / {:.1}B active, {})",
                    plan.model.name,
                    plan.model.total_params_b,
                    plan.model.active_params_b,
                    plan.model.dtype
                );
                println!(
                    "Context / KV:    {} tokens ({})",
                    plan.model.context_len, plan.model.kv_dtype
                );
                println!("Weights / KV:    {:.2} GiB / {:.2} GiB", plan.weight_size_gib, plan.kv_cache_gib);
                println!("Mode:            {}", plan.primary_mode);
                println!(
                    "Tier 1 (VRAM):   {:.2} / {:.2} GiB",
                    plan.vram_used_gib, plan.vram_budget_gib
                );
                println!(
                    "Tier 2 (RAM):    {:.2} / {:.2} GiB",
                    plan.ram_used_gib, plan.ram_budget_gib
                );
                println!("Tier 3 (SSD):    {:.2} GiB streamed", plan.ssd_stream_gib);
                println!("Est. decode:     ~{:.1} tok/s", plan.estimated_decode_tok_s);
                for note in &plan.notes {
                    println!("Note:            {note}");
                }
            }
        }
        Commands::Inspect { path, json } => {
            let gguf = GgufFile::open(&path)
                .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
            let summary = gguf.summary();
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("=== airtier-rs GGUF summary ===");
                println!("File:            {}", path.display());
                println!("GGUF version:    {}", summary.version);
                if let Some(name) = &summary.model_name {
                    println!("Model name:      {name}");
                }
                if let Some(arch) = &summary.architecture {
                    println!("Architecture:    {arch}");
                }
                if let Some(layers) = summary.block_count {
                    println!("Layers:          {layers}");
                }
                if let Some(ctx) = summary.context_length {
                    println!("Context length:  {ctx}");
                }
                if let Some(emb) = summary.embedding_length {
                    println!("Hidden size:     {emb}");
                }
                if let (Some(hq), Some(hkv)) = (summary.head_count, summary.head_count_kv) {
                    println!("Heads (Q / KV):  {hq} / {hkv}");
                }
                println!(
                    "Tensors / KV:    {} / {} (alignment {} B)",
                    summary.tensor_count, summary.metadata_count, summary.alignment
                );
                println!(
                    "Tensor bytes:    {:.2} GiB",
                    summary.total_tensor_bytes as f64 / (1024.0_f64.powi(3))
                );
                println!("DTypes:          {:?}", summary.dtypes);
            }
        }
    }
    Ok(())
}
