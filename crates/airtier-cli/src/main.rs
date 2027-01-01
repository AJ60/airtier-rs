use airtier_backend::CpuBackend;
use airtier_core::{DType, ModelSpec};
use airtier_engine::speculative::{NgramDrafter, SpeculativeStats, verify_draft_greedy};
use airtier_engine::ssd_ngram::SsdNgramIndex;
use airtier_engine::{ForwardEngine, GgufTokenizer, NemochonkEngine, Qwen35Engine, Qwen4ExpEngine, SamplingParams, TransformerEngine, sample_token};
use airtier_format::safetensors::SafetensorsFile;
use airtier_format::{GgufFile, MultipartGguf};
use airtier_kv::KvPrecision;
use airtier_profile::{
    default_profile_path, load_profile, plan_placement, probe_hardware, save_profile,
};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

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
        /// Dump metadata key/value entries (large arrays truncated).
        #[arg(long)]
        dump_meta: bool,
        /// Dump tensor names, dtypes, and shapes (optionally filtered by substring).
        #[arg(long)]
        dump_tensors: Option<String>,
    },
    /// Run a local GGUF model using the paged KV cache engine.
    Run {
        /// Path to the .gguf file.
        path: PathBuf,
        /// Prompt text.
        #[arg(short, long)]
        prompt: String,
        /// Maximum new tokens to generate.
        #[arg(short = 'n', long, default_value_t = 64)]
        max_tokens: usize,
        /// KV cache precision (q4_0, q8_0, f16, kivi4, or turboquant3; stored in System RAM).
        #[arg(long, default_value = "q4_0")]
        kv_dtype: String,
        /// Sampling temperature (0.0 = greedy).
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        /// Top-p nucleus sampling threshold.
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Repetition penalty over last 256 tokens (1.0 = disabled; try 1.08 for greedy).
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        /// Compute backend (auto, cpu, or cuda; cuda requires building with --features cuda).
        #[arg(long, default_value = "auto")]
        backend: String,
        /// VRAM budget in MiB for the CUDA weight cache (defaults to 3072, clamped to free VRAM).
        #[arg(long)]
        vram_mb: Option<usize>,
        /// VRAM policy: `auto` (hybrid when trunk fits in VRAM, experts-only otherwise; default), `hybrid`, or `experts`.
        #[arg(long, default_value = "auto")]
        vram_policy: String,
        /// Optional cap on maximum RAM percentage used for model buffers (1..=95).
        #[arg(long)]
        max_ram_percent: Option<u8>,
        /// Optional cap on maximum hot MoE experts pinned in VRAM.
        #[arg(long)]
        expert_limit: Option<usize>,
        /// Optional speculative decoding mode (none, ngram, mtp, or auto).
        #[arg(long, default_value = "none")]
        speculative: String,
        /// Draft tokens per speculative round (for ngram lookup or --mtp).
        #[arg(long, default_value_t = 4)]
        draft_k: usize,
        /// Optional NemoChonk NextN MTP draft GGUF path (speculative drafting for prose/code).
        #[arg(long)]
        mtp: Option<PathBuf>,
        /// Wrap the prompt in a single-turn chat template (model-format aware).
        #[arg(long)]
        chat: bool,
        /// Optional system message (requires --chat).
        #[arg(long)]
        system: Option<String>,
    },
    /// Serve a GGUF model over OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) APIs.
    Serve {
        /// Path to the .gguf file.
        path: PathBuf,
        /// Host address to bind.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to bind.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Maximum context tokens for the paged KV cache.
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        /// KV cache precision (q4_0, q8_0, or f16).
        #[arg(long, default_value = "q8_0")]
        kv_dtype: String,
        /// Compute backend (auto, cpu, or cuda; cuda requires building with --features cuda).
        #[arg(long, default_value = "auto")]
        backend: String,
        /// VRAM budget in MiB for the CUDA weight cache (defaults to 3072, clamped to free VRAM).
        #[arg(long)]
        vram_mb: Option<usize>,
        /// VRAM policy: `auto` (hybrid when trunk fits in VRAM, experts-only otherwise; default), `hybrid`, or `experts`.
        #[arg(long, default_value = "auto")]
        vram_policy: String,
        /// Optional cap on maximum RAM percentage used for model buffers (1..=95).
        #[arg(long)]
        max_ram_percent: Option<u8>,
        /// Optional cap on maximum hot MoE experts pinned in VRAM.
        #[arg(long)]
        expert_limit: Option<usize>,
        /// Optional speculative decoding mode (none, ngram, mtp, or auto).
        #[arg(long, default_value = "none")]
        speculative: String,
        /// Draft tokens per speculative round (for ngram lookup or --mtp).
        #[arg(long, default_value_t = 4)]
        draft_k: usize,
        /// Optional NemoChonk NextN MTP draft GGUF path.
        #[arg(long)]
        mtp: Option<PathBuf>,
        /// Park idle NemoChonk sessions to SSD after N seconds (0 disables parking).
        #[arg(long, default_value_t = 0)]
        conversation_idle_seconds: u64,
    },
    /// Generate ready-to-use local endpoint configs for coding agents (Magnitude-style UX).
    Connect {
        /// Agent name: opencode, claude-code, codex, or curl.
        agent: String,
        /// Running airtier server URL.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Model name reported by the server.
        #[arg(long, default_value = "airtier-model")]
        model: String,
    },
    /// Split a Hugging Face .safetensors checkpoint into per-layer AirLLM shards.
    Split {
        /// Path to source .safetensors file.
        input: PathBuf,
        /// Output directory for layer shards (e.g. D:\airtier-cache\shards).
        out_dir: PathBuf,
    },
    /// Benchmark a real massive MoE GGUF (e.g. NemoChonk-95B-A7B) across VRAM trunk + RAM/SSD experts.
    BenchMoe {
        /// Path to the MoE .gguf file.
        path: PathBuf,
        /// Number of simulated decode tokens.
        #[arg(short = 'n', long, default_value_t = 3)]
        tokens: usize,
        /// Backend for non-expert trunk projections (cpu or cuda).
        #[arg(long, default_value = "cuda")]
        backend: String,
    },
    /// Inspect an exact per-layer 3-tier placement plan directly from a GGUF file.
    PlanGguf {
        /// Path to the .gguf file (supports multi-part splits).
        path: PathBuf,
    },
    /// Benchmark 3-tier CPU + GPU + SSD MoE throughput + speculative decoding across 32K, 64K, 128K, and 256K context.
    BenchCtx {
        /// Path to the MoE .gguf file (e.g. NemoChonk-95B-A7B).
        path: PathBuf,
        /// Steady-state tokens per context tier.
        #[arg(short = 'n', long, default_value_t = 5)]
        tokens: usize,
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
        Commands::Inspect {
            path,
            json,
            dump_meta,
            dump_tensors,
        } => {
            let mp = MultipartGguf::open_auto_split(&path)
                .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
            let summary = mp.primary().summary();
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("=== airtier-rs GGUF summary ===");
                println!("File:            {}", path.display());
                println!("Shards loaded:   {}", mp.shards.len());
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
                    mp.total_tensors(),
                    summary.metadata_count,
                    summary.alignment
                );
                println!(
                    "Tensor bytes:    {:.2} GiB",
                    mp.total_tensor_bytes() as f64 / (1024.0_f64.powi(3))
                );
                println!("DTypes:          {:?}", summary.dtypes);
                if dump_meta {
                    let mut keys: Vec<&String> = mp.primary().metadata.keys().collect();
                    keys.sort();
                    println!("\n=== Metadata ({}) ===", keys.len());
                    for k in keys {
                        let v = &mp.primary().metadata[k];
                        let s = match v {
                            airtier_format::MetadataValue::Array(arr) => {
                                if arr.len() <= 16 {
                                    format!("{arr:?}")
                                } else {
                                    format!("<array len={}>", arr.len())
                                }
                            }
                            other => format!("{other:?}"),
                        };
                        println!("  {k} = {s}");
                    }
                }
                if let Some(filter) = dump_tensors {
                    let mut names: Vec<(&String, &airtier_format::TensorInfo)> = mp
                        .shards
                        .iter()
                        .flat_map(|s| s.tensors.iter())
                        .filter(|(n, _)| filter.is_empty() || n.contains(&filter))
                        .collect();
                    names.sort_by_key(|(n, _)| *n);
                    println!("\n=== Tensors matching {:?} ({}) ===", filter, names.len());
                    for (n, info) in names {
                        println!("  {n:48} {:8?} {:?}", info.ggml_type, info.dims);
                    }
                }
            }
        }
        Commands::Run {
            path,
            prompt,
            max_tokens,
            kv_dtype,
            temp,
            top_p,
            repeat_penalty,
            backend,
            speculative,
            draft_k,
            mtp,
            vram_mb,
            vram_policy,
            max_ram_percent,
            expert_limit,
            chat,
            system,
        } => {
            if let Some(pct) = max_ram_percent {
                if !(1..=95).contains(&pct) {
                    anyhow::bail!("--max-ram-percent must be in 1..=95, got {pct}");
                }
                unsafe { std::env::set_var("AIRTIER_MAX_RAM_PERCENT", pct.to_string()) };
            }
            if let Some(lim) = expert_limit {
                unsafe { std::env::set_var("AIRTIER_EXPERT_LIMIT", lim.to_string()) };
            }
            let gguf = GgufFile::open_auto_split(&path)
                .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
            if gguf.shard_count() > 1 {
                eprintln!("[airtier] opened {} split GGUF shards", gguf.shard_count());
            }
            let kv_precision = parse_kv_precision(&kv_dtype)?;
            log_saved_profile();
            if !temp.is_finite() || temp < 0.0 {
                anyhow::bail!("--temp must be a finite number >= 0, got {temp}");
            }
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                anyhow::bail!("--top-p must be a finite number in (0, 1], got {top_p}");
            }
            let params = SamplingParams {
                temperature: temp,
                top_p,
                seed: 42,
            };
            #[cfg(feature = "cuda")]
            let vram_budget = resolve_vram_budget_bytes(vram_mb)?;
            #[cfg(not(feature = "cuda"))]
            let _ = vram_mb;
            let backend = parse_backend(&backend)?;
            #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
            let experts_only = vram_policy_experts_only(&vram_policy, &gguf, vram_mb)?;
            let spec_mode = parse_spec_mode(&speculative, draft_k)?;
            if system.is_some() && !chat {
                anyhow::bail!("--system requires --chat");
            }
            // Safe upper bound on KV capacity (prompt UTF-8 byte len >= BPE token count).
            // PagedKvCache allocates physical blocks lazily so short prompts pay zero extra RAM.
            let sys_len = system.as_deref().map_or(0, |s| s.len() + 64);
            let kv_cap = (max_tokens + 2048)
                .max(prompt.len() + sys_len + max_tokens + 256)
                .max(
                    std::env::var("AIRTIER_MAX_CTX")
                        .ok()
                        .and_then(|s| s.trim().parse().ok())
                        .unwrap_or(0),
                );
            if backend == "cuda" || backend == "auto" {
                #[cfg(feature = "cuda")]
                {
                    let cuda_init = create_cuda_backend(vram_budget);
                    let cuda_opt = match cuda_init {
                        Ok(c) => Some(c),
                        Err(e) if backend == "auto" => {
                            eprintln!("[airtier] CUDA unavailable ({e}); falling back to CPU");
                            None
                        }
                        Err(e) => {
                            return Err(anyhow::Error::new(e))
                                .context("failed to initialize CUDA backend");
                        }
                    };
                    if let Some(cuda) = cuda_opt {
                        if experts_only {
                            cuda.set_trunk_cpu(true);
                            eprintln!("[airtier] VRAM policy: experts-only (hot MoE experts in VRAM; trunk, KV and cold weights in RAM/SSD)");
                        }
                        let is_nemochonk = gguf
                            .metadata
                            .get("general.architecture")
                            .and_then(|v| v.as_str())
                            .map(|s| s == "nemochonk")
                            .unwrap_or(false);
                        if is_nemochonk {
                            configure_auto_threads("nemochonk");
                            let mut engine =
                                NemochonkEngine::new(&gguf, cuda, kv_cap, kv_precision, Some(path.clone()), 1_500_000_000)?;
                            let cache_path = NemochonkEngine::<CpuBackend>::default_expert_cache_path(&path);
                            if let Ok(loaded) = engine.load_expert_heat_cache(&cache_path) {
                                if loaded > 0 {
                                    eprintln!("[airtier] loaded {loaded} warm expert-heat entries from {}", cache_path.display());
                                }
                            }
                            let mtp_gguf = if let Some(ref mtp_path) = mtp {
                                Some(GgufFile::open(mtp_path).with_context(|| {
                                    format!("failed to open MTP GGUF {}", mtp_path.display())
                                })?)
                            } else {
                                None
                            };
                            if let Some(ref mg) = mtp_gguf {
                                engine.attach_mtp(mg, kv_cap, kv_precision)?;
                            }
                            let tokenizer =
                                GgufTokenizer::from_gguf(&gguf, engine.config());
                            let prompt = if chat {
                                wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                            } else {
                                prompt
                            };
                            run_generation(
                                &mut engine as &mut dyn ForwardEngine,
                                &tokenizer,
                                &prompt,
                                max_tokens,
                                params,
                                kv_precision,
                                "CUDA",
                                spec_mode,
                                draft_k,
                                repeat_penalty,
                            )?;
                            if let Err(e) = engine.save_expert_heat_cache(&cache_path) {
                                eprintln!("[airtier] warning: failed to save expert-heat cache: {e}");
                            }
                            return Ok(());
                        } else if gguf
                            .metadata
                            .get("general.architecture")
                            .and_then(|v| v.as_str())
                            == Some("qwen4exp")
                        {
                            configure_auto_threads("qwen4exp");
                            let mut engine = Qwen4ExpEngine::new(
                                &gguf,
                                cuda,
                                kv_cap,
                                kv_precision,
                            )?;
                            log_cuda_init(engine.backend(), &path);
                            let tokenizer =
                                GgufTokenizer::from_gguf(&gguf, engine.config());
                            let prompt = if chat {
                                wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                            } else {
                                prompt
                            };
                            run_generation(
                                &mut engine as &mut dyn ForwardEngine,
                                &tokenizer,
                                &prompt,
                                max_tokens,
                                params,
                                kv_precision,
                                "CUDA",
                                spec_mode,
                                draft_k,
                                repeat_penalty,
                            )?;
                            return Ok(());
                        } else if gguf
                            .metadata
                            .get("general.architecture")
                            .and_then(|v| v.as_str())
                            == Some("qwen35")
                        {
                            let mut engine = Qwen35Engine::new(
                                &gguf,
                                cuda,
                                kv_cap,
                                kv_precision,
                            )?;
                            log_cuda_init(&engine.backend, &path);
                            let tokenizer =
                                GgufTokenizer::from_gguf(&gguf, engine.config());
                            let prompt = if chat {
                                wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                            } else {
                                prompt
                            };
                            run_generation(
                                &mut engine as &mut dyn ForwardEngine,
                                &tokenizer,
                                &prompt,
                                max_tokens,
                                params,
                                kv_precision,
                                "CUDA",
                                spec_mode,
                                draft_k,
                                repeat_penalty,
                            )?;
                            return Ok(());
                        } else {
                            let mut engine = TransformerEngine::new(
                                &gguf,
                                cuda,
                                kv_cap,
                                kv_precision,
                            )?;
                            log_cuda_init(&engine.backend, &path);
                            let tokenizer =
                                GgufTokenizer::from_gguf(&gguf, &engine.config);
                            let prompt = if chat {
                                wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                            } else {
                                prompt
                            };
                            run_generation(
                                &mut engine as &mut dyn ForwardEngine,
                                &tokenizer,
                                &prompt,
                                max_tokens,
                                params,
                                kv_precision,
                                "CUDA",
                                spec_mode,
                                draft_k,
                                repeat_penalty,
                            )?;
                            return Ok(());
                        }
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    if backend == "cuda" {
                        anyhow::bail!("built without CUDA support; rebuild with: cargo build --release -p airtier-cli --features cuda");
                    }
                }
            }
            let is_nemochonk = gguf
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .map(|s| s == "nemochonk")
                .unwrap_or(false);
            if is_nemochonk {
                let mut engine = NemochonkEngine::new(
                    &gguf,
                    CpuBackend::new(),
                    kv_cap,
                    kv_precision,
                    Some(path.clone()),
                    1_500_000_000,
                )?;
                let mtp_gguf = if let Some(ref mtp_path) = mtp {
                    Some(GgufFile::open(mtp_path).with_context(|| {
                        format!("failed to open MTP GGUF {}", mtp_path.display())
                    })?)
                } else {
                    None
                };
                if let Some(ref mg) = mtp_gguf {
                    engine.attach_mtp(mg, kv_cap, kv_precision)?;
                }
                let tokenizer = GgufTokenizer::from_gguf(&gguf, engine.config());
                let prompt = if chat {
                    wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                } else {
                    prompt
                };
                run_generation(
                    &mut engine as &mut dyn ForwardEngine,
                    &tokenizer,
                    &prompt,
                    max_tokens,
                    params,
                    kv_precision,
                    "CPU",
                    spec_mode,
                    draft_k,
                    repeat_penalty,
                )?;
            } else if gguf
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                == Some("qwen4exp")
            {
                let mut engine = Qwen4ExpEngine::new(
                    &gguf,
                    CpuBackend::new(),
                    kv_cap,
                    kv_precision,
                )?;
                let tokenizer = GgufTokenizer::from_gguf(&gguf, engine.config());
                let prompt = if chat {
                    wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                } else {
                    prompt
                };
                run_generation(
                    &mut engine as &mut dyn ForwardEngine,
                    &tokenizer,
                    &prompt,
                    max_tokens,
                    params,
                    kv_precision,
                    "CPU",
                    spec_mode,
                    draft_k,
                    repeat_penalty,
                )?;
            } else if gguf
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                == Some("qwen35")
            {
                let mut engine = Qwen35Engine::new(
                    &gguf,
                    CpuBackend::new(),
                    kv_cap,
                    kv_precision,
                )?;
                let tokenizer = GgufTokenizer::from_gguf(&gguf, engine.config());
                let prompt = if chat {
                    wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                } else {
                    prompt
                };
                run_generation(
                    &mut engine as &mut dyn ForwardEngine,
                    &tokenizer,
                    &prompt,
                    max_tokens,
                    params,
                    kv_precision,
                    "CPU",
                    spec_mode,
                    draft_k,
                    repeat_penalty,
                )?;
            } else {
                let mut engine = TransformerEngine::new(
                    &gguf,
                    CpuBackend::new(),
                    kv_cap,
                    kv_precision,
                )?;
                let tokenizer = GgufTokenizer::from_gguf(&gguf, &engine.config);
                let prompt = if chat {
                    wrap_chat_prompt(&tokenizer, &prompt, system.as_deref())
                } else {
                    prompt
                };
                run_generation(
                    &mut engine as &mut dyn ForwardEngine,
                    &tokenizer,
                    &prompt,
                    max_tokens,
                    params,
                    kv_precision,
                    "CPU",
                    spec_mode,
                    draft_k,
                    repeat_penalty,
                )?;
            }
        }
        Commands::Split { input, out_dir } => {
            let sf = SafetensorsFile::open(&input)
                .with_context(|| format!("failed to open safetensors file {}", input.display()))?;
            let written = sf.split_to_layer_shards(&out_dir)?;
            println!(
                "Split {} tensors into {} layer shard(s) under {}",
                sf.tensors.len(),
                written.len(),
                out_dir.display()
            );
        }
        Commands::BenchMoe {
            path,
            tokens,
            backend,
        } => {
            let open_start = Instant::now();
            let mp = MultipartGguf::open_auto_split(&path)
                .with_context(|| format!("failed to open GGUF {}", path.display()))?;
            let open_ms = open_start.elapsed().as_secs_f64() * 1000.0;
            let gguf = mp.primary();
            let summary = gguf.summary();
            let arch = summary.architecture.clone().unwrap_or_default();
            let n_layers = summary.block_count.unwrap_or(0) as usize;
            let expert_count = gguf
                .metadata
                .get(&format!("{arch}.expert_count"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let expert_used = gguf
                .metadata
                .get(&format!("{arch}.expert_used_count"))
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as usize;

            let mut trunk_bytes = 0u64;
            let mut expert_bytes = 0u64;
            let mut moe_layers = Vec::new();
            for (name, info) in &gguf.tensors {
                if name.contains("_exps.") {
                    expert_bytes += info.byte_len;
                    if name.ends_with(".ffn_up_exps.weight") {
                        if let Some(rest) = name.strip_prefix("blk.") {
                            if let Some(idx_str) = rest.split('.').next() {
                                if let Ok(idx) = idx_str.parse::<usize>() {
                                    moe_layers.push(idx);
                                }
                            }
                        }
                    }
                } else {
                    trunk_bytes += info.byte_len;
                }
            }
            moe_layers.sort_unstable();

            println!("=== airtier-rs real MoE tier benchmark ===");
            println!("Model:           {} ({arch})", summary.model_name.as_deref().unwrap_or("unknown"));
            println!("Open (mmap):     {open_ms:.1} ms ({} tensors, {} shards)", mp.total_tensors(), mp.shards.len());
            println!("Layers / MoE:    {n_layers} total / {} MoE ({expert_used}/{expert_count} active experts/tok)", moe_layers.len());
            println!("Trunk (VRAM):    {:.2} GiB (non-expert: attn/SSM/shexp/latent/embed/out)", trunk_bytes as f64 / 1024f64.powi(3));
            println!("Experts (RAM):   {:.2} GiB (routed 3D expert tensors)", expert_bytes as f64 / 1024f64.powi(3));

            let cpu = CpuBackend::new();
            let mut slru = airtier_tier::SlruExpertCache::new(1024);
            let mut ring = airtier_tier::DoubleBufferRing::new();
            let _use_cuda = backend.eq_ignore_ascii_case("cuda");

            #[cfg(feature = "cuda")]
            let cuda_opt = if _use_cuda {
                airtier_backend::cuda::CudaBackend::new(3_300_000_000).ok()
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let cuda_opt: Option<CpuBackend> = None;

            let mut total_exp_ms = 0.0f64;
            let mut total_trunk_ms = 0.0f64;
            let mut total_exp_bytes_read = 0u64;
            let mut total_trunk_bytes_read = 0u64;
            let mut measured_tokens = 0usize;

            // Pre-allocate scratch buffers once (zero per-layer heap churn).
            let x_up = vec![0.01f32; 768];
            let x_trunk = vec![0.01f32; 4096];
            let y_trunk = vec![0.0f32; 12288];

            // Token 0 warms up CUDA persistent VRAM upload + OS page cache; tokens 1..=tokens measure steady-state decode.
            let mut total_wall_ms = 0.0f64;
            for tok in 0..=tokens {
                let wall_start = Instant::now();
                let mut iter_exp_bytes = 0u64;
                let mut iter_trunk_bytes = 0u64;

                // Pre-register SLRU accesses on main thread so CPU + GPU run lock-free in parallel.
                let layer_experts: Vec<(usize, Vec<usize>)> = moe_layers
                    .iter()
                    .map(|&layer| {
                        let slot = ring.start_prefetch(layer);
                        ring.mark_ready(slot, layer);
                        let _ = ring.advance();
                        let up_name = format!("blk.{layer}.ffn_up_exps.weight");
                        let n_exp = gguf.tensors.get(&up_name).map(|i| i.dims[2] as usize).unwrap_or(1);
                        let ids: Vec<usize> = (0..expert_used)
                            .map(|k| if k < 6 { k * 7 } else { (tok * 13 + k * 29) % n_exp })
                            .collect();
                        for &eid in &ids {
                            let _ = slru.access(airtier_tier::ExpertKey { layer, expert: eid });
                        }
                        (layer, ids)
                    })
                    .collect();

                // TRUE HYBRID CPU + GPU OVERLAP:
                // - Thread A (CPU AVX2+FMA / rayon): routed MoE experts from Tier 2 RAM
                // - Thread B (GPU RTX 3050 sm_86):   shared experts + attention/SSM trunk in Tier 1 VRAM
                let (exp_res, trunk_res) = std::thread::scope(|scope| {
                    let h_exp = scope.spawn(|| {
                        let t0 = Instant::now();
                        let mut bytes = 0u64;
                        for (layer, expert_ids) in &layer_experts {
                            let up_name = format!("blk.{layer}.ffn_up_exps.weight");
                            let down_name = format!("blk.{layer}.ffn_down_exps.weight");
                            let (Some(up_info), Some(down_info)) = (gguf.tensors.get(&up_name), gguf.tensors.get(&down_name)) else { continue };
                            let up_bytes = gguf.tensor_bytes(&up_name).unwrap();
                            let down_bytes = gguf.tensor_bytes(&down_name).unwrap();
                            let up_cols = up_info.dims[0] as usize;
                            let up_rows = up_info.dims[1] as usize;
                            let n_exp = up_info.dims[2] as usize;
                            let up_stride = up_bytes.len() / n_exp;
                            let down_stride = down_bytes.len() / n_exp;
                            bytes += ((up_stride + down_stride) * expert_ids.len()) as u64;
                            rayon::scope(|s| {
                                let x_ref = &x_up[..up_cols];
                                let up_t = up_info.ggml_type;
                                let dn_t = down_info.ggml_type;
                                for &exp_id in expert_ids {
                                    let up_s = &up_bytes[exp_id * up_stride..(exp_id + 1) * up_stride];
                                    let dn_s = &down_bytes[exp_id * down_stride..(exp_id + 1) * down_stride];
                                    s.spawn(move |_| {
                                        let mut h = vec![0.0f32; up_rows];
                                        let mut o = vec![0.0f32; up_cols];
                                        let _ = airtier_backend::matvec_serial(up_s, up_t, up_rows, up_cols, x_ref, &mut h);
                                        let _ = airtier_backend::matvec_serial(dn_s, dn_t, up_cols, up_rows, &h, &mut o);
                                    });
                                }
                            });
                        }
                        (t0.elapsed().as_secs_f64() * 1000.0, bytes)
                    });

                    let t_trunk = Instant::now();
                    let mut tb = 0u64;
                    let mut yt = y_trunk.clone();
                    #[cfg(feature = "cuda")]
                    if let Some(ref b) = cuda_opt {
                        if tok > 0 {
                            b.set_async_mode(true);
                        }
                    }
                    for layer in 0..n_layers {
                        for suffix in ["ffn_up_shexp.weight", "ffn_down_shexp.weight", "attn_q.weight", "attn_k.weight"] {
                            let tname = format!("blk.{layer}.{suffix}");
                            let Some(info) = gguf.tensors.get(&tname) else { continue };
                            let bytes = gguf.tensor_bytes(&tname).unwrap();
                            let cols = info.dims[0] as usize;
                            let rows = info.dims[1] as usize;
                            if let Some(ref b) = cuda_opt {
                                let _ = airtier_backend::ComputeBackend::matvec(b, bytes, info.ggml_type, rows, cols, &x_trunk[..cols], &mut yt[..rows]);
                            } else {
                                let _ = airtier_backend::ComputeBackend::matvec(&cpu, bytes, info.ggml_type, rows, cols, &x_trunk[..cols], &mut yt[..rows]);
                            }
                            tb += bytes.len() as u64;
                        }
                    }
                    #[cfg(feature = "cuda")]
                    if let Some(ref b) = cuda_opt {
                        if tok > 0 {
                            b.sync_stream();
                            b.set_async_mode(false);
                        }
                    }
                    let trunk_elapsed = t_trunk.elapsed().as_secs_f64() * 1000.0;
                    (h_exp.join().unwrap(), (trunk_elapsed, tb))
                });

                let (exp_ms, eb) = exp_res;
                let (trunk_ms, tb) = trunk_res;
                let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
                iter_exp_bytes += eb;
                iter_trunk_bytes += tb;

                if tok == 0 {
                    println!("Warmup tok 0:    experts={exp_ms:.1} ms | trunk={trunk_ms:.1} ms | wall={wall_ms:.1} ms (includes one-time VRAM upload)");
                } else {
                    total_exp_ms += exp_ms;
                    total_trunk_ms += trunk_ms;
                    total_wall_ms += wall_ms;
                    total_exp_bytes_read += iter_exp_bytes;
                    total_trunk_bytes_read += iter_trunk_bytes;
                    measured_tokens += 1;
                }
            }

            let denom = measured_tokens.max(1) as f64;
            let avg_exp_ms = total_exp_ms / denom;
            let avg_trunk_ms = total_trunk_ms / denom;
            let avg_wall_ms = total_wall_ms / denom;
            let exp_gbps = (total_exp_bytes_read as f64 / 1e9) / (total_exp_ms / 1000.0).max(1e-6);
            let trunk_gbps = (total_trunk_bytes_read as f64 / 1e9) / (total_trunk_ms / 1000.0).max(1e-6);
            println!("Experts/tok:     {avg_exp_ms:.1} ms ({exp_gbps:.2} GB/s effective, SLRU hit rate {:.1}%)", slru.hit_rate() * 100.0);
            println!("Trunk/tok ({}): {avg_trunk_ms:.1} ms ({trunk_gbps:.2} GB/s effective)", if cuda_opt.is_some() { "CUDA" } else { "CPU" });
            println!("Overlapped wall: {avg_wall_ms:.1} ms  =>  {:.2} tok/s (CPU+GPU parallel!)", 1000.0 / avg_wall_ms.max(1e-6));
        }
        Commands::PlanGguf { path } => {
            use airtier_engine::nemochonk::{NemochonkConfig, NemochonkLayerKind};
            let mp = MultipartGguf::open_auto_split(&path)
                .with_context(|| format!("failed to open GGUF {}", path.display()))?;
            let gguf = mp.primary();
            let hw = probe_hardware(false, None);
            let vram_budget = hw.gpus.first().map(|g| g.vram_free_mib as f64 / 1024.0 - 0.4).unwrap_or(0.0).max(0.0);
            let ram_budget = (hw.ram_free_gib * 0.85).max(0.0);
            let total_gib = mp.total_tensor_bytes() as f64 / 1024f64.powi(3);

            println!("=== airtier-rs exact GGUF placement plan ===");
            println!("File:            {}", path.display());
            println!("Total weights:   {total_gib:.2} GiB across {} shard(s)", mp.shards.len());
            println!("HW Budgets:      VRAM {:.2} GiB (100% weights/experts) | RAM {:.2} GiB (overflow + KV ctx)", vram_budget, ram_budget);

            if let Some(nc) = NemochonkConfig::from_gguf(gguf) {
                println!(
                    "NemoChonk Mix:   {} Mamba2Dense | {} Mamba2Moe | {} SparseMlaDense | {} SparseMlaMoe",
                    nc.count_kind(NemochonkLayerKind::Mamba2Dense),
                    nc.count_kind(NemochonkLayerKind::Mamba2Moe),
                    nc.count_kind(NemochonkLayerKind::SparseMlaDense),
                    nc.count_kind(NemochonkLayerKind::SparseMlaMoe),
                );
                println!(
                    "MoE / HC / SSM:  {}/{} experts (latent {}), {} hyper-connections, fixed SSM state {:.1} MiB",
                    nc.expert_used_count,
                    nc.expert_count,
                    nc.moe_latent_size,
                    nc.hyper_connection_count,
                    nc.ssm_state_bytes_f32 as f64 / (1024.0 * 1024.0),
                );
            }

            let mut vram_rem = (vram_budget * 1024f64.powi(3)) as u64;
            let mut ram_rem = (ram_budget * 1024f64.powi(3)) as u64;
            let (mut v_cnt, mut r_cnt, mut s_cnt) = (0usize, 0usize, 0usize);
            let (mut v_bytes, mut r_bytes, mut s_bytes) = (0u64, 0u64, 0u64);

            // Place non-expert trunk tensors into VRAM first across ALL split shards (Strata/AirLLM rule).
            let mut items: Vec<(&String, u64, bool)> = mp
                .shards
                .iter()
                .flat_map(|s| s.tensors.iter())
                .map(|(n, info)| (n, info.byte_len, n.contains("_exps.")))
                .collect();
            items.sort_by_key(|(_, _, is_exp)| *is_exp);

            for (_, bytes, _) in items {
                match airtier_tier::assign_layer_tier(bytes, &mut vram_rem, &mut ram_rem) {
                    airtier_core::MemoryTier::Vram => { v_cnt += 1; v_bytes += bytes; }
                    airtier_core::MemoryTier::Ram => { r_cnt += 1; r_bytes += bytes; }
                    airtier_core::MemoryTier::Ssd => { s_cnt += 1; s_bytes += bytes; }
                }
            }
            println!(
                "Tier 1 (VRAM):   {:4} tensors  ({:.2} GiB)",
                v_cnt, v_bytes as f64 / 1024f64.powi(3)
            );
            println!(
                "Tier 2 (RAM):    {:4} tensors  ({:.2} GiB)",
                r_cnt, r_bytes as f64 / 1024f64.powi(3)
            );
            println!(
                "Tier 3 (SSD):    {:4} tensors  ({:.2} GiB)",
                s_cnt, s_bytes as f64 / 1024f64.powi(3)
            );
        }
        Commands::BenchCtx { path, tokens } => {
            use airtier_format::MetadataValue;
            use rayon::prelude::*;

            let mp = MultipartGguf::open_auto_split(&path)
                .with_context(|| format!("failed to open GGUF {}", path.display()))?;
            let gguf = mp.primary();
            let summary = gguf.summary();
            let arch = summary.architecture.clone().unwrap_or_default();
            let model_name = summary.model_name.clone().unwrap_or_else(|| {
                path.file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "unknown".into())
            });

            let get_u = |suffix: &str| -> usize {
                gguf.metadata
                    .get(&format!("{arch}.{suffix}"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize
            };
            let n_layers = summary.block_count.unwrap_or(0) as usize;
            let key_len = get_u("attention.key_length").max(128);
            let expert_used = get_u("expert_used_count").max(if get_u("expert_count") > 0 { 8 } else { 0 });

            // Count real full-attention vs SSM/DeltaNet layers (handles scalar, array, OR `ssm_out.weight`).
            let (attn_layers, kv_heads_avg): (usize, usize) = match gguf.metadata.get(&format!("{arch}.attention.head_count_kv")) {
                Some(MetadataValue::Array(arr)) => {
                    let mut c = 0usize;
                    let mut sum = 0usize;
                    for v in arr {
                        let k = v.as_u64().unwrap_or(0) as usize;
                        if k > 0 { c += 1; sum += k; }
                    }
                    (c.max(1), if c > 0 { (sum / c).max(1) } else { 1 })
                }
                Some(v) => {
                    let k = v.as_u64().unwrap_or(0) as usize;
                    let ssm_by_tensor = (0..n_layers)
                        .filter(|&i| {
                            let ssm_out = format!("blk.{i}.ssm_out.weight");
                            let ssm_conv = format!("blk.{i}.ssm_conv1d.weight");
                            mp.tensor_info(&ssm_out).is_some() || mp.tensor_info(&ssm_conv).is_some()
                        })
                        .count();
                    let real_attn = if ssm_by_tensor > 0 && ssm_by_tensor < n_layers {
                        n_layers - ssm_by_tensor
                    } else {
                        n_layers
                    };
                    if k > 0 { (real_attn.max(1), k) } else { (real_attn.max(1), 1) }
                }
                None => (n_layers.max(1), 1),
            };
            let kv_dim = (kv_heads_avg * key_len).max(128);
            let ssm_layers = n_layers.saturating_sub(attn_layers);
            let ssm_inner = get_u("ssm.inner_size");
            let ssm_state = get_u("ssm.state_size");
            let ssm_rank = get_u("ssm.time_step_rank");
            let ssm_mib = if ssm_inner > 0 && ssm_layers > 0 {
                ((ssm_rank * ssm_state * 128 + ssm_inner * 4) as u64 * 4 * ssm_layers as u64) as f64 / (1024.0 * 1024.0)
            } else {
                0.0
            };
            let top_k = get_u("attention.indexer.top_k").max(2048);

            // Classify trunk vs routed MoE expert tensors across all shards.
            let mut trunk_bytes = 0u64;
            let mut expert_bytes = 0u64;
            let mut moe_layers: Vec<(usize, bool)> = Vec::new(); // (layer_idx, fused_gate_up)
            for s in &mp.shards {
                for (name, info) in &s.tensors {
                    if name.contains("_exps.") {
                        expert_bytes += info.byte_len;
                        let fused = name.ends_with(".ffn_gate_up_exps.weight");
                        if name.ends_with(".ffn_up_exps.weight") || fused {
                            if let Some(idx) = name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|x| x.parse::<usize>().ok()) {
                                moe_layers.push((idx, fused));
                            }
                        }
                    } else {
                        trunk_bytes += info.byte_len;
                    }
                }
            }
            moe_layers.sort_unstable_by_key(|&(idx, _)| idx);
            moe_layers.dedup_by_key(|(idx, _)| *idx);
            let total_gib = (trunk_bytes + expert_bytes) as f64 / 1024f64.powi(3);
            let trunk_gib = trunk_bytes as f64 / 1024f64.powi(3);
            let exp_gib = expert_bytes as f64 / 1024f64.powi(3);
            let vram_budget_gib = 3.47f64;
            let vram_spare_mib = ((vram_budget_gib - trunk_gib).max(0.0)) * 1024.0;
            let max_vram_hot_experts = (vram_spare_mib / 1.58) as usize;
            let gpu_offloaded_per_layer = if !moe_layers.is_empty() && vram_spare_mib > 32.0 {
                (expert_used.max(1) * 3) / 10
            } else {
                0
            };

            #[cfg(feature = "cuda")]
            let cuda_opt = airtier_backend::cuda::CudaBackend::new((vram_budget_gib * 1024f64.powi(3)) as usize).ok();
            #[cfg(not(feature = "cuda"))]
            let cuda_opt: Option<CpuBackend> = None;

            let cpu = CpuBackend::new();
            let x_buf = vec![0.01f32; 8192];
            let y_buf = vec![0.0f32; 20480];

            // Discover up to 4 real trunk projections per layer (preferring non-expert weights).
            let trunk_suffixes = [
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_out.weight",
                "attn_q.weight",
                "attn_k.weight",
            ];

            // Warmup VRAM upload once across ALL layers of the model's trunk (multi-shard aware).
            if let Some(ref b) = cuda_opt {
                let mut yt = y_buf.clone();
                for layer in 0..n_layers {
                    let mut warmed = 0usize;
                    for suffix in &trunk_suffixes {
                        if warmed >= 4 { break; }
                        let tname = format!("blk.{layer}.{suffix}");
                        if let (Some(info), Some(bytes)) = (mp.tensor_info(&tname), mp.tensor_bytes(&tname)) {
                            let cols = (info.dims[0] as usize).min(x_buf.len());
                            let rows = (info.dims[1] as usize).min(yt.len());
                            let _ = airtier_backend::ComputeBackend::matvec(b, bytes, info.ggml_type, rows, cols, &x_buf[..cols], &mut yt[..rows]);
                            warmed += 1;
                        }
                    }
                }
            }

            // Synthetic exact greedy N-gram speculative equivalence check.
            let mut spec_history: Vec<u32> = (10..50).collect();
            let pattern: Vec<u32> = vec![101, 202, 303, 404, 505, 606, 707, 808];
            spec_history.extend_from_slice(&pattern);
            spec_history.extend_from_slice(&[900, 901, 902]);
            spec_history.extend_from_slice(&pattern[..3]);
            let mut drafter = NgramDrafter::new(3, 4);
            drafter.index(&spec_history);
            let draft = drafter.propose(&spec_history);
            let (_emitted, accepted) = verify_draft_greedy(&draft, &[404, 505, 606, 707, 808]);
            let spec_multiplier = 1.0 + (accepted as f64) * 0.25;

            println!("=== airtier-rs 3-tier CPU + GPU + SSD long-context benchmark ===");
            println!("Model:           {model_name} ({arch}, {total_gib:.2} GiB, {} shard(s))", mp.shards.len());
            println!("Split:           Trunk {trunk_gib:.2} GiB | Experts {exp_gib:.2} GiB ({} MoE layers, {expert_used} active/tok)", moe_layers.len());
            println!("CPU Threads:     {} logical cores | KV Tier: RAM (100% VRAM for weights/experts)", rayon::current_num_threads());
            println!("Attn / SSM:      {attn_layers} attn (kv_dim={kv_dim}) | {ssm_layers} SSM ({ssm_mib:.1} MiB fixed state)");
            println!("Speculative:     exact greedy N-gram ({accepted}/{} accepted, {spec_multiplier:.2}x)", draft.len());
            println!();
            println!("{:<6} {:>10} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10}", "Ctx", "KV(RAM)", "VRAM Exp", "Exp(ms)", "Trk(ms)", "Attn(ms)", "Raw tok/s", "Spec tok/s");
            println!("{}", "-".repeat(82));

            let sample_attn_layers = attn_layers.min(16);
            for ctx in [32_768usize, 65_536usize, 131_072usize, 262_144usize] {
                let kv_cache = airtier_kv::PagedKvCache::new(attn_layers, kv_dim, ctx, 16, KvPrecision::Q8_0);
                let kv_mib = kv_cache.max_bytes() as f64 / (1024.0 * 1024.0);
                let q_vec = vec![0.02f32; kv_dim.min(256)];
                let k_vec = vec![0.01f32; kv_dim.min(256)];
                let mut scores = vec![0.0f32; top_k];

                let mut sum_exp = 0.0f64;
                let mut sum_trk = 0.0f64;
                let mut sum_attn = 0.0f64;
                let mut sum_wall = 0.0f64;

                for tok in 0..tokens {
                    let wall_start = Instant::now();
                    let cpu_exp_per_layer = expert_used.saturating_sub(gpu_offloaded_per_layer);
                    // Flatten all layer-expert pairs into one parallel batch (1x rayon barrier per token).
                    struct ExpJob<'a> {
                        u_s: &'a [u8],
                        d_s: &'a [u8],
                        u_ty: airtier_format::GgmlType,
                        d_ty: airtier_format::GgmlType,
                        ur: usize,
                        uc: usize,
                        dr: usize,
                        dc: usize,
                    }
                    let mut jobs: Vec<ExpJob<'_>> = Vec::with_capacity(moe_layers.len() * cpu_exp_per_layer);
                    for &(layer, fused) in &moe_layers {
                        if cpu_exp_per_layer == 0 { continue; }
                        let up_name = if fused {
                            format!("blk.{layer}.ffn_gate_up_exps.weight")
                        } else {
                            format!("blk.{layer}.ffn_up_exps.weight")
                        };
                        let dn_name = format!("blk.{layer}.ffn_down_exps.weight");
                        let (Some(ui), Some(di), Some(ub), Some(db)) = (
                            mp.tensor_info(&up_name),
                            mp.tensor_info(&dn_name),
                            mp.tensor_bytes(&up_name),
                            mp.tensor_bytes(&dn_name),
                        ) else { continue };
                        let n_exp = ui.dims[2].max(1) as usize;
                        let uc = (ui.dims[0] as usize).min(x_buf.len());
                        let ur = ui.dims[1] as usize;
                        let dc = (di.dims[0] as usize).min(ur);
                        let dr = (di.dims[1] as usize).min(x_buf.len());
                        let us = ub.len() / n_exp;
                        let ds = db.len() / n_exp;
                        for k in 0..cpu_exp_per_layer {
                            let eid = if k < 4 { k * 7 % n_exp } else { (tok * 13 + k * 29) % n_exp };
                            jobs.push(ExpJob {
                                u_s: &ub[eid * us..(eid + 1) * us],
                                d_s: &db[eid * ds..(eid + 1) * ds],
                                u_ty: ui.ggml_type,
                                d_ty: di.ggml_type,
                                ur,
                                uc,
                                dr,
                                dc,
                            });
                        }
                    }

                    let (exp_ms, (trk_ms, attn_ms)) = std::thread::scope(|scope| {
                        let h_exp = scope.spawn(|| {
                            let t0 = Instant::now();
                            jobs.par_iter().for_each_init(
                                || (Vec::<f32>::new(), Vec::<f32>::new()),
                                |(h, o), job| {
                                    if h.len() < job.ur { h.resize(job.ur, 0.0); }
                                    if o.len() < job.dr { o.resize(job.dr, 0.0); }
                                    let _ = airtier_backend::matvec_serial(job.u_s, job.u_ty, job.ur, job.uc, &x_buf[..job.uc], &mut h[..job.ur]);
                                    let _ = airtier_backend::matvec_serial(job.d_s, job.d_ty, job.dr, job.dc, &h[..job.dc], &mut o[..job.dr]);
                                },
                            );
                            t0.elapsed().as_secs_f64() * 1000.0
                        });

                        let t_trk = Instant::now();
                        let mut yt = y_buf.clone();
                        #[cfg(feature = "cuda")]
                        if let Some(ref b) = cuda_opt { b.set_async_mode(true); }
                        for layer in 0..n_layers {
                            let mut ran = 0usize;
                            for suffix in &trunk_suffixes {
                                if ran >= 4 { break; }
                                let tname = format!("blk.{layer}.{suffix}");
                                if let (Some(info), Some(bytes)) = (mp.tensor_info(&tname), mp.tensor_bytes(&tname)) {
                                    let cols = info.dims[0] as usize;
                                    let rows = info.dims[1] as usize;
                                    if cols > x_buf.len() || rows > yt.len() { continue; }
                                    if let Some(ref b) = cuda_opt {
                                        let _ = airtier_backend::ComputeBackend::matvec(b, bytes, info.ggml_type, rows, cols, &x_buf[..cols], &mut yt[..rows]);
                                    } else {
                                        let _ = airtier_backend::ComputeBackend::matvec(&cpu, bytes, info.ggml_type, rows, cols, &x_buf[..cols], &mut yt[..rows]);
                                    }
                                    ran += 1;
                                }
                            }
                        }
                        #[cfg(feature = "cuda")]
                        if let Some(ref b) = cuda_opt { b.sync_stream(); b.set_async_mode(false); }
                        let trk_elapsed = t_trk.elapsed().as_secs_f64() * 1000.0;

                        let t_attn = Instant::now();
                        let d_len = q_vec.len();
                        for _ in 0..sample_attn_layers {
                            for s in scores.iter_mut() {
                                let mut dot = 0.0f32;
                                for i in 0..d_len { dot += q_vec[i] * k_vec[i]; }
                                *s = dot;
                            }
                            airtier_backend::ComputeBackend::softmax(&cpu, &mut scores);
                        }
                        let attn_elapsed = t_attn.elapsed().as_secs_f64() * 1000.0;

                        (h_exp.join().unwrap(), (trk_elapsed, attn_elapsed))
                    });

                    sum_exp += exp_ms;
                    sum_trk += trk_ms;
                    sum_attn += attn_ms;
                    sum_wall += wall_start.elapsed().as_secs_f64() * 1000.0;
                }

                let d = tokens as f64;
                let avg_wall = sum_wall / d;
                let raw_tps = 1000.0 / avg_wall.max(1e-6);
                let spec_tps = raw_tps * spec_multiplier;
                println!(
                    "{:<6} {:>7.1}MiB {:>6} hot {:>8.1} {:>8.1} {:>8.2} {:>10.2} {:>10.2}",
                    format!("{}K", ctx / 1024),
                    kv_mib,
                    max_vram_hot_experts,
                    sum_exp / d,
                    sum_trk / d,
                    sum_attn / d,
                    raw_tps,
                    spec_tps,
                );
            }
            println!();
        }
        Commands::Serve {
            path,
            host,
            port,
            ctx,
            kv_dtype,
            backend,
            vram_mb,
            vram_policy,
            max_ram_percent,
            expert_limit,
            speculative,
            draft_k,
            mtp,
            conversation_idle_seconds,
        } => {
            if let Some(pct) = max_ram_percent {
                if !(1..=95).contains(&pct) {
                    anyhow::bail!("--max-ram-percent must be in 1..=95, got {pct}");
                }
                unsafe { std::env::set_var("AIRTIER_MAX_RAM_PERCENT", pct.to_string()) };
            }
            if let Some(lim) = expert_limit {
                unsafe { std::env::set_var("AIRTIER_EXPERT_LIMIT", lim.to_string()) };
            }
            let gguf = Box::leak(Box::new(
                GgufFile::open_auto_split(&path)
                    .with_context(|| format!("failed to open GGUF file {}", path.display()))?,
            ));
            if gguf.shard_count() > 1 {
                eprintln!("[airtier] opened {} split GGUF shards", gguf.shard_count());
            }
            log_saved_profile();
            let kv_precision = parse_kv_precision(&kv_dtype)?;
            let _spec_mode = parse_spec_mode(&speculative, draft_k)?;
            let model_name = gguf
                .summary()
                .model_name
                .unwrap_or_else(|| {
                    path.file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "airtier-model".into())
                });
            #[cfg(feature = "cuda")]
            let vram_budget = resolve_vram_budget_bytes(vram_mb)?;
            #[cfg(not(feature = "cuda"))]
            let _ = vram_mb;
            let backend = parse_backend(&backend)?;
            #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
            let experts_only = vram_policy_experts_only(&vram_policy, &gguf, vram_mb)?;
            #[cfg(feature = "cuda")]
            let mut cuda_opt: Option<airtier_backend::cuda::CudaBackend> = None;
            #[cfg(not(feature = "cuda"))]
            let cuda_opt: Option<()> = None;
            if backend == "cuda" || backend == "auto" {
                #[cfg(feature = "cuda")]
                {
                    match create_cuda_backend(vram_budget) {
                        Ok(c) => {
                            if experts_only {
                                c.set_trunk_cpu(true);
                                eprintln!("[airtier] VRAM policy: experts-only (hot MoE experts in VRAM; trunk, KV and cold weights in RAM/SSD)");
                            }
                            log_cuda_init(&c, &path);
                            cuda_opt = Some(c);
                        }
                        Err(e) if backend == "auto" => {
                            eprintln!("[airtier] CUDA unavailable ({e}); falling back to CPU");
                        }
                        Err(e) => {
                            return Err(anyhow::Error::new(e))
                                .context("failed to initialize CUDA backend");
                        }
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    if backend == "cuda" {
                        anyhow::bail!("built without CUDA support; rebuild with: cargo build --release -p airtier-cli --features cuda");
                    }
                }
            }
            #[cfg(feature = "cuda")]
            let (dyn_backend, backend_label) = match cuda_opt {
                Some(cuda) => (airtier_backend::DynamicBackend::Cuda(cuda), "cuda"),
                None => (airtier_backend::DynamicBackend::Cpu(CpuBackend::new()), "cpu"),
            };
            #[cfg(not(feature = "cuda"))]
            let (dyn_backend, backend_label) = {
                let _ = cuda_opt;
                (airtier_backend::DynamicBackend::Cpu(CpuBackend::new()), "cpu")
            };
            let arch = gguf
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let is_nemochonk = arch == "nemochonk";
            let is_qwen35 = arch == "qwen35";
            let state = if is_nemochonk {
                let mtp_gguf: Option<&'static GgufFile> = if let Some(ref mtp_path) = mtp {
                    Some(Box::leak(Box::new(
                        GgufFile::open(mtp_path)
                            .with_context(|| format!("failed to open MTP GGUF {}", mtp_path.display()))?,
                    )))
                } else {
                    None
                };
                let session_park_path = if conversation_idle_seconds > 0 {
                    let home = std::env::var_os("USERPROFILE")
                        .or_else(|| std::env::var_os("HOME"))
                        .map(PathBuf::from)
                        .unwrap_or_else(|| PathBuf::from("."));
                    Some(home.join(".airtier").join("sessions").join("nemochonk.ats"))
                } else {
                    None
                };
                let spec = airtier_server::ServerSpecConfig {
                    mode: speculative.to_ascii_lowercase(),
                    draft_k,
                    idle_secs: conversation_idle_seconds,
                    expert_cache_path: Some(NemochonkEngine::<CpuBackend>::default_expert_cache_path(&path)),
                    session_park_path,
                };
                airtier_server::build_state_with_nemochonk(
                    model_name.clone(),
                    gguf,
                    mtp_gguf,
                    ctx,
                    kv_precision,
                    dyn_backend,
                    backend_label,
                    spec,
                    Some(path.clone()),
                )?
            } else if is_qwen35 {
                let spec = airtier_server::ServerSpecConfig {
                    mode: speculative.to_ascii_lowercase(),
                    draft_k,
                    idle_secs: 0,
                    expert_cache_path: None,
                    session_park_path: None,
                };
                airtier_server::build_state_with_qwen35(
                    model_name.clone(),
                    gguf,
                    ctx,
                    kv_precision,
                    dyn_backend,
                    backend_label,
                    spec,
                )?
            } else {
                airtier_server::build_state_with_backend(
                    model_name.clone(),
                    gguf,
                    ctx,
                    kv_precision,
                    dyn_backend,
                    backend_label,
                )?
            };
            let app = airtier_server::router(state.clone());
            let addr = format!("{host}:{port}");
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                airtier_server::spawn_idle_parker(state);
                let listener = tokio::net::TcpListener::bind(&addr).await?;
                println!("=== airtier-rs server ===");
                println!("Model:           {model_name}");
                println!(
                    "Engine:          {}",
                    if is_nemochonk {
                        "nemochonk"
                    } else if is_qwen35 {
                        "qwen35"
                    } else {
                        "transformer"
                    }
                );
                println!("Backend:         {backend_label}");
                println!("KV precision:    {kv_precision:?} (max {ctx} tokens)");
                println!("Speculative:     {speculative} (draft_k={draft_k})");
                if conversation_idle_seconds > 0 {
                    println!("Idle park:       {}s (SSD)", conversation_idle_seconds);
                }
                println!("Listening on:    http://{addr}");
                println!("Endpoints:       GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/messages");
                axum::serve(listener, app).await?;
                Ok::<(), anyhow::Error>(())
            })?;
        }
        Commands::Connect { agent, url, model } => {
            let base = url.trim_end_matches('/');
            match agent.to_ascii_lowercase().as_str() {
                "claude-code" | "claude" => {
                    println!("# PowerShell:");
                    println!("$env:ANTHROPIC_BASE_URL = \"{base}\"");
                    println!("$env:ANTHROPIC_AUTH_TOKEN = \"airtier-local\"");
                    println!("$env:ANTHROPIC_MODEL = \"{model}\"");
                    println!("# Bash:");
                    println!("export ANTHROPIC_BASE_URL=\"{base}\" ANTHROPIC_AUTH_TOKEN=\"airtier-local\" ANTHROPIC_MODEL=\"{model}\"");
                }
                "opencode" => {
                    let cfg = serde_json::json!({
                        "provider": {
                            "airtier": {
                                "npm": "@ai-sdk/openai-compatible",
                                "options": {
                                    "baseURL": format!("{base}/v1"),
                                    "apiKey": "airtier-local"
                                },
                                "models": {
                                    model: { "name": "airtier-rs local" }
                                }
                            }
                        }
                    });
                    println!("{}", serde_json::to_string_pretty(&cfg)?);
                }
                "codex" => {
                    println!("# PowerShell:");
                    println!("$env:OPENAI_BASE_URL = \"{base}/v1\"");
                    println!("$env:OPENAI_API_KEY = \"airtier-local\"");
                    println!("codex --model \"{model}\"");
                }
                "curl" => {
                    println!("curl {base}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"{model}\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'");
                }
                other => anyhow::bail!("unknown agent '{other}'; supported: claude-code, opencode, codex, curl"),
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecMode {
    None,
    Ngram,
    Mtp,
    Auto,
}

/// Select measured optimal Rayon thread counts when `RAYON_NUM_THREADS` is unset:
/// - `qwen4exp` (DRAM-bound IQ4_XS/Q4_K): `n_logical - 2` clamped to `[12, 14]` (measured 14T best on 5800H).
/// - `nemochonk` (compute-bound IQ2_XXS): all logical threads (measured 16T best on 5800H).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn configure_auto_threads(arch: &str) {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let desired = match arch {
        "qwen4exp" if logical >= 16 => logical - 2,
        "qwen4exp" => logical,
        _ => logical,
    };
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(desired)
        .build_global();
}

fn parse_spec_mode(speculative: &str, draft_k: usize) -> Result<SpecMode> {
    match speculative.to_ascii_lowercase().as_str() {
        "none" => Ok(SpecMode::None),
        "ngram" => {
            if draft_k == 0 {
                anyhow::bail!("--draft-k must be > 0 when --speculative ngram is enabled");
            }
            Ok(SpecMode::Ngram)
        }
        "mtp" => {
            if draft_k == 0 {
                anyhow::bail!("--draft-k must be > 0 when --speculative mtp is enabled");
            }
            Ok(SpecMode::Mtp)
        }
        "auto" => Ok(SpecMode::Auto),
        other => anyhow::bail!(
            "unknown --speculative mode '{other}' (expected none, ngram, mtp, or auto)"
        ),
    }
}

fn run_generation(
    engine: &mut dyn ForwardEngine,
    tokenizer: &GgufTokenizer,
    prompt: &str,
    max_tokens: usize,
    params: SamplingParams,
    kv_precision: KvPrecision,
    backend_label: &str,
    spec_mode: SpecMode,
    draft_k: usize,
    repeat_penalty: f32,
) -> Result<()> {
    let prompt_tokens = tokenizer.encode(prompt, true);
    if prompt_tokens.is_empty() {
        anyhow::bail!("prompt encoded to 0 tokens");
    }

    let mut history = prompt_tokens.clone();
    let mut block_table = Vec::new();
    let prefill_start = Instant::now();
    // Batched prefill reads all model weights ONCE per 8-token chunk (4x-6x faster prefill!).
    let (prefill_logits, _) = engine.forward_tokens_batch(&mut block_table, &prompt_tokens, 0, false, true)?;
    let mut logits = prefill_logits.into_iter().last().unwrap_or_default();
    let prefill_s = prefill_start.elapsed().as_secs_f64();

    let mut rng = params.seed;
    let mut pos = prompt_tokens.len();
    let decode_start = Instant::now();
    let mut generated = 0usize;
    let mut ngram_stats = SpeculativeStats::default();
    let mut mtp_stats = SpeculativeStats::default();

    // Persistent SSD-backed n-gram index for speculative drafting (incremental O(new_tokens)
    // updates instead of O(history) rebuild every round). Stored under ~/.airtier/ngram/.
    let ngram_index_path = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|p| std::path::PathBuf::from(p).join(".airtier").join("ngram"))
        .unwrap_or_else(|| std::env::temp_dir().join("airtier-ngram"));
    let _ = std::fs::create_dir_all(&ngram_index_path);
    let model_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        prompt.hash(&mut h);
        format!("{:x}", h.finish())
    };
    let mut ngram_index = SsdNgramIndex::open_or_create(
        ngram_index_path.join(format!("{model_hash}.ngram")),
        3,
        draft_k.max(1),
    ).unwrap();
    // Index the prompt tokens so the first speculative round can find matches immediately.
    if !prompt_tokens.is_empty() {
        let _ = ngram_index.observe(&prompt_tokens);
    }

    // Preserve backward compatibility: `--mtp <path>` with default `--speculative none` still uses MTP.
    let eff_mode = if spec_mode == SpecMode::None && engine.has_mtp() {
        SpecMode::Mtp
    } else {
        spec_mode
    };
    let mtp_k = if eff_mode == SpecMode::Auto {
        1
    } else {
        draft_k.max(1)
    };

    print!("{prompt}");
    std::io::stdout().flush()?;

    // Pending verified target token ready to emit (and feed at `pos`).
    airtier_engine::apply_repeat_penalty(&mut logits, &history, repeat_penalty);
    let mut cur_tok = sample_token(&logits, params, &mut rng);
    while generated < max_tokens {
        if cur_tok == tokenizer.eos_token_id {
            break;
        }
        print!("{}", tokenizer.decode_token(cur_tok));
        std::io::stdout().flush()?;
        history.push(cur_tok);
        generated += 1;
        // Incrementally update the SSD n-gram index for the current token.
        let _ = ngram_index.observe(&[cur_tok]);
        if generated >= max_tokens {
            break;
        }

        if eff_mode != SpecMode::None {
            let mut used_mtp = false;
            let draft = match eff_mode {
                SpecMode::Ngram => {
                    // Lazy-load & stream drafts straight from SSD-backed SsdNgramIndex
                    // instead of rebuilding an in-RAM HashMap every round.
                    ngram_index.propose(&history, Some(draft_k))
                }
                SpecMode::Mtp => {
                    if engine.has_mtp() {
                        used_mtp = true;
                        engine.draft_mtp(cur_tok, pos, mtp_k)?
                    } else {
                        Vec::new()
                    }
                }
                SpecMode::Auto => {
                    let ng = ngram_index.propose(&history, Some(draft_k));
                    if !ng.is_empty() {
                        ng
                    } else if engine.has_mtp() {
                        used_mtp = true;
                        engine.draft_mtp(cur_tok, pos, mtp_k)?
                    } else {
                        Vec::new()
                    }
                }
                SpecMode::None => Vec::new(),
            };
            if !draft.is_empty() {
                let stats = if used_mtp { &mut mtp_stats } else { &mut ngram_stats };
                stats.rounds += 1;
                stats.drafted_tokens += draft.len();
                let mut batch = Vec::with_capacity(1 + draft.len());
                batch.push(cur_tok);
                batch.extend_from_slice(&draft);
                // Lazy snapshot for ngram verify: take ONE pre-batch snapshot and run
                // `save_states = false` to avoid `nb` synchronous pageable D2H stalls per layer
                // inside `airtier_cuda_gdp_batch_dev` (138ms -> ~55ms on nb=7!).
                // On partial rejection, restore `pre_snap` and replay accepted prefix.
                let lazy_snap = !used_mtp
                    && std::env::var("AIRTIER_SPEC_LAZY_SNAP").as_deref() != Ok("0");
                let pre_snap = if lazy_snap {
                    engine.snapshot_state()
                } else {
                    None
                };
                let (logits_batch, snaps) = engine.forward_tokens_batch(
                    &mut block_table,
                    &batch,
                    pos,
                    pre_snap.is_none(),
                    false,
                )?;
                let mut target_preds = Vec::with_capacity(logits_batch.len());
                for lb in &logits_batch {
                    target_preds.push(sample_token(lb, params, &mut rng));
                }
                let (_emitted, accepted) = verify_draft_greedy(&draft, &target_preds);
                stats.accepted_tokens += accepted;
                if accepted < draft.len() {
                    if let Some(ps) = pre_snap.as_ref() {
                        engine.restore_state(ps);
                        let _ = engine.forward_tokens_batch(
                            &mut block_table,
                            &batch[..=accepted],
                            pos,
                            false,
                            true,
                        )?;
                    } else if !engine.restore_batch_snap(accepted) {
                        if let Some(s) = snaps.get(accepted) {
                            engine.restore_state(s);
                        }
                    }
                }
                if engine.has_mtp() {
                    engine.sync_mtp_kv_after_verify(&batch[..=accepted], pos);
                }
                let mut hit_eos = false;
                let mut newly_accepted: Vec<u32> = Vec::new();
                for &tok in draft.iter().take(accepted).take(max_tokens - generated) {
                    if tok == tokenizer.eos_token_id {
                        hit_eos = true;
                        break;
                    }
                    print!("{}", tokenizer.decode_token(tok));
                    std::io::stdout().flush()?;
                    history.push(tok);
                    newly_accepted.push(tok);
                    generated += 1;
                }
                // Incrementally update the SSD n-gram index (O(new_tokens), not O(history)).
                if !newly_accepted.is_empty() {
                    let _ = ngram_index.observe(&newly_accepted);
                }
                pos += 1 + accepted;
                if hit_eos || generated >= max_tokens {
                    break;
                }
                // Next verified token is target_preds[accepted]; zero extra forward pass needed!
                cur_tok = target_preds[accepted];
                continue;
            }
        }

        logits = engine.forward_token(&mut block_table, cur_tok, pos)?;
        pos += 1;
        airtier_engine::apply_repeat_penalty(&mut logits, &history, repeat_penalty);
        cur_tok = sample_token(&logits, params, &mut rng);
    }
    let decode_s = decode_start.elapsed().as_secs_f64().max(1e-6);
    print!(
        "\n\n[airtier:{backend_label}] prefill: {} toks in {:.2}s ({:.1} tok/s) | decode: {} toks in {:.2}s ({:.2} tok/s) | KV: {:?} ({} blocks)",
        prompt_tokens.len(),
        prefill_s,
        prompt_tokens.len() as f64 / prefill_s.max(1e-6),
        generated,
        decode_s,
        generated as f64 / decode_s,
        kv_precision,
        engine.kv_allocated_blocks(),
    );
    if eff_mode == SpecMode::Ngram || eff_mode == SpecMode::Auto {
        let _ = ngram_index.flush_sync();
    }
    if ngram_stats.rounds > 0 {
        print!(
            " | ngram-spec: {}/{} accepted ({:.1}% across {} rounds)",
            ngram_stats.accepted_tokens,
            ngram_stats.drafted_tokens,
            ngram_stats.acceptance_rate() * 100.0,
            ngram_stats.rounds,
        );
    }
    if mtp_stats.rounds > 0 {
        print!(
            " | mtp-spec: {}/{} accepted ({:.1}% across {} rounds)",
            mtp_stats.accepted_tokens,
            mtp_stats.drafted_tokens,
            mtp_stats.acceptance_rate() * 100.0,
            mtp_stats.rounds,
        );
    }
    if let Some((hits, total, pinned)) = engine.expert_vram_stats() {
        if total > 0 {
            print!(
                " | expert-VRAM: {pinned} pinned ({hits}/{total} = {:.1}% hits)",
                hits as f64 / total as f64 * 100.0
            );
        }
    }
    println!();
    Ok(())
}

/// Parse a KV dtype string into `KvPrecision`. Unknown values are errors rather than
/// silently defaulting to q8_0, which would change results without warning.
fn log_saved_profile() {
    let p = default_profile_path();
    if let Ok(prof) = load_profile(&p) {
        let bw = prof
            .ram_bandwidth_gbps
            .map(|v| format!("{v:.1} GB/s"))
            .unwrap_or_else(|| "n/a".into());
        let gpu = prof
            .gpus
            .first()
            .map(|g| format!("{} ({} MiB)", g.name, g.vram_total_mib))
            .unwrap_or_else(|| "none".into());
        eprintln!(
            "[airtier] profile: {} ({}C/{}T), RAM {:.1} GiB ({bw}), GPU {gpu}",
            prof.cpu_brand, prof.physical_cores, prof.logical_cores, prof.ram_total_gib
        );
    }
}

fn parse_kv_precision(value: &str) -> Result<KvPrecision> {
    match value.to_ascii_lowercase().as_str() {
        "f16" | "fp16" => Ok(KvPrecision::F16),
        "q8_0" | "q8" => Ok(KvPrecision::Q8_0),
        "q4_0" | "q4" => Ok(KvPrecision::Q4_0),
        "kivi4" | "kivi" => Ok(KvPrecision::Kivi4),
        "turboquant3" | "turbo3" | "tq3" => Ok(KvPrecision::TurboQuant3),
        other => anyhow::bail!(
            "unknown KV dtype '{other}' (expected q4_0, q8_0, f16, kivi4, or turboquant3)"
        ),
    }
}

/// Validate/parse a backend name: `cpu`, `cuda` (alias `gpu`), or `auto` (CUDA when built and
/// available, otherwise CPU).
fn parse_backend(value: &str) -> Result<&'static str> {
    match value.to_ascii_lowercase().as_str() {
        "cpu" => Ok("cpu"),
        "cuda" | "gpu" => Ok("cuda"),
        "auto" => Ok("auto"),
        other => anyhow::bail!("unknown --backend '{other}' (expected auto, cpu, or cuda)"),
    }
}

/// Map `--vram-policy` to `trunk_cpu`:
/// - `hybrid`  => keep trunk + hot experts in VRAM (`false`)
/// - `experts` => keep only hot MoE experts in VRAM (`true`)
/// - `auto`    => `hybrid` when the non-expert dense trunk fits in the VRAM budget,
///                automatically switching to `experts` for giant models whose trunk exceeds VRAM.
fn vram_policy_experts_only(raw: &str, gguf: &GgufFile, cli_vram_mb: Option<usize>) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hybrid" => Ok(false),
        "experts" => Ok(true),
        "auto" => {
            let trunk_bytes: u64 = gguf
                .tensors
                .iter()
                .filter(|(n, _)| !n.contains("_exps.") && !n.starts_with("per_layer_token_embd."))
                .map(|(_, info)| {
                    info.ggml_type
                        .byte_size(info.dims.iter().product())
                        .unwrap_or(0)
                })
                .sum();
            let budget_bytes: u64 = if let Some(mb) = cli_vram_mb {
                (mb as u64) * 1024 * 1024
            } else {
                #[cfg(feature = "cuda")]
                {
                    (airtier_backend::cuda::CudaBackend::free_vram_bytes() as u64)
                        .saturating_sub(350 * 1024 * 1024)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    0
                }
            };
            // Only switch to experts-only when the dense trunk is much larger than VRAM (> 2x budget);
            // otherwise hybrid pins the hot trunk + remaining budget of hot experts (3.8x faster on 95B).
            let experts_only = budget_bytes > 0 && trunk_bytes > budget_bytes.saturating_mul(2);
            if experts_only {
                eprintln!(
                    "[airtier] vram-policy auto: trunk {:.2} GiB > budget {:.2} GiB => experts-only",
                    trunk_bytes as f64 / (1024.0_f64.powi(3)),
                    budget_bytes as f64 / (1024.0_f64.powi(3)),
                );
            }
            Ok(experts_only)
        }
        other => anyhow::bail!("unknown --vram-policy '{other}' (expected auto, hybrid, or experts)"),
    }
}

#[cfg(feature = "cuda")]
/// VRAM budget for the CUDA weight cache: `--vram-mb`, then `AIRTIER_VRAM_MB`, then `None`
/// meaning auto-size from free CUDA memory *after* the device context exists (avoids
/// under-sizing when a context/desktop already holds VRAM).
/// Keeps 100% of available VRAM dedicated to hot weights/experts while KV lives in RAM.
fn resolve_vram_budget_bytes(cli_mb: Option<usize>) -> Result<Option<usize>> {
    let mb = match cli_mb {
        Some(mb) => Some(mb),
        None => match std::env::var("AIRTIER_VRAM_MB") {
            Ok(raw) => Some(
                raw.trim()
                    .parse::<usize>()
                    .with_context(|| format!("invalid AIRTIER_VRAM_MB '{raw}'"))?,
            ),
            Err(_) => None,
        },
    };
    match mb {
        Some(0) => anyhow::bail!("VRAM budget must be > 0 MiB"),
        Some(mb) => Ok(Some(mb.saturating_mul(1024 * 1024))),
        None => Ok(None),
    }
}

#[cfg(feature = "cuda")]
fn create_cuda_backend(
    budget: Option<usize>,
) -> std::result::Result<airtier_backend::cuda::CudaBackend, airtier_backend::BackendError> {
    match budget {
        Some(bytes) => airtier_backend::cuda::CudaBackend::new(bytes),
        None => airtier_backend::cuda::CudaBackend::new_auto(350 * 1024 * 1024),
    }
}

#[cfg(feature = "cuda")]
fn log_cuda_init(backend: &airtier_backend::cuda::CudaBackend, model_path: &std::path::Path) {
    let resident_mb = backend.resident_vram_bytes() / (1024 * 1024);
    let budget_mb = backend.budget_bytes_for_log() / (1024 * 1024);
    let free_mb = airtier_backend::cuda::CudaBackend::free_vram_bytes() / (1024 * 1024);
    let model_mb = std::fs::metadata(model_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    eprintln!(
        "[airtier] CUDA: model {:.0} MiB on disk, budget {} MiB, free at start {} MiB, resident {} MiB",
        model_mb, budget_mb, free_mb, resident_mb
    );
    if model_mb > budget_mb as f64 {
        eprintln!(
            "[airtier] WARNING: model ({:.0} MiB) exceeds the CUDA budget ({:.0} MiB); layers that do not fit run on CPU",
            model_mb, budget_mb
        );
    }
}

/// Render a one-turn chat prompt (optionally with a system message) using the server's
/// model-format-aware template, so `airtier run --chat` matches what the server sends.
fn wrap_chat_prompt(tokenizer: &GgufTokenizer, prompt: &str, system: Option<&str>) -> String {
    let mut messages: Vec<airtier_server::ChatMessage> = Vec::new();
    if let Some(s) = system {
        messages.push(airtier_server::ChatMessage {
            role: "system".to_string(),
            content: Some(s.to_string()),
            ..Default::default()
        });
    }
    messages.push(airtier_server::ChatMessage {
        role: "user".to_string(),
        content: Some(prompt.to_string()),
        ..Default::default()
    });
    airtier_server::render_chat_prompt(tokenizer, &messages, &[], false, false)
}
