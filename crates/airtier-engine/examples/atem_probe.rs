//! Raw greedy probe printing every generated token id and spelling (including special
//! markers), to inspect chat-protocol output on real models:
//! `cargo run --release -p airtier-engine --example atem_probe -- <gguf> <max_tokens> "<prompt>"`

use airtier_backend::{CpuBackend, DynamicBackend};
use airtier_engine::{GgufTokenizer, TransformerEngine};
use airtier_format::GgufFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: atem_probe <gguf> <max_tokens> <prompt>");
    let max_tokens: usize = args.next().expect("max_tokens").parse()?;
    let prompt_arg = args.next().expect("prompt");
    let prompt = match prompt_arg.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file)?,
        None => prompt_arg,
    };

    let gguf = GgufFile::open(&path)?;
    // Optional KV precision override (`ATEM_PROBE_KV=q8_0|f16`), used to probe numerical
    // sensitivity of long-context greedy parity against llama.cpp.
    let kv_precision = match std::env::var("ATEM_PROBE_KV").ok().as_deref() {
        Some("q8_0") | Some("q8") => airtier_kv::KvPrecision::Q8_0,
        _ => airtier_kv::KvPrecision::F16,
    };
    // Optional backend selection (`ATEM_PROBE_BACKEND=cuda|cpu|auto`, default cpu; `cuda`/`auto`
    // only active when built with `--features cuda`). `ATEM_PROBE_VRAM_MB` overrides the 3 GiB
    // budget (clamped to free VRAM by CudaBackend).
    let backend_choice = std::env::var("ATEM_PROBE_BACKEND").unwrap_or_default();
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    let cuda_requested =
        backend_choice.eq_ignore_ascii_case("cuda") || backend_choice.eq_ignore_ascii_case("auto");
    #[cfg(feature = "cuda")]
    let backend = if cuda_requested {
        let budget_mb: usize = std::env::var("ATEM_PROBE_VRAM_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3072);
        match airtier_backend::cuda::CudaBackend::new(budget_mb * 1024 * 1024) {
            Ok(c) => {
                eprintln!(
                    "[atem_probe] backend=cuda free_vram={} MiB",
                    airtier_backend::cuda::CudaBackend::free_vram_bytes() / (1024 * 1024)
                );
                DynamicBackend::Cuda(c)
            }
            Err(e) if backend_choice.eq_ignore_ascii_case("auto") => {
                eprintln!("[atem_probe] CUDA unavailable ({e}); using CPU");
                DynamicBackend::Cpu(CpuBackend::new())
            }
            Err(e) => return Err(Box::new(e)),
        }
    } else {
        DynamicBackend::Cpu(CpuBackend::new())
    };
    #[cfg(not(feature = "cuda"))]
    let backend = {
        if backend_choice.eq_ignore_ascii_case("cuda") {
            return Err("atem_probe was built without CUDA support (rebuild with `--features cuda`)".into());
        }
        DynamicBackend::Cpu(CpuBackend::new())
    };
    let mut engine = TransformerEngine::new(&gguf, backend, 512, kv_precision)?;
    let tokenizer = GgufTokenizer::from_gguf(&gguf, &engine.config);
    let tokens = tokenizer.encode(&prompt, true);
    println!(
        "prompt tokens={} -> {:?}",
        tokens.len(),
        tokens
            .iter()
            .map(|&t| tokenizer.token_text(t).unwrap_or("?"))
            .collect::<Vec<_>>()
    );
    let mut table = Vec::new();
    let mut logits = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        logits = engine.forward_token(&mut table, t, pos)?;
    }
    // Optional top-k diagnostics (`ATEM_PROBE_TOPK=5`) printing raw logits and logprobs; used to
    // compare our forward pass against llama-server `/completion` with `n_probs`.
    let topk: usize = std::env::var("ATEM_PROBE_TOPK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut out = String::new();
    for step in 0..max_tokens {
        if topk > 0 {
            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = logits.iter().map(|&v| (v - max_logit).exp()).sum();
            let log_z = max_logit + sum_exp.ln();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top: Vec<String> = idx
                .into_iter()
                .take(topk)
                .map(|i| {
                    format!(
                        "{}:{:?}={:.3} (logit={:.3})",
                        i,
                        tokenizer.token_text(i as u32).unwrap_or("?"),
                        logits[i] - log_z,
                        logits[i]
                    )
                })
                .collect();
            println!("[{step:02}] top: {}", top.join(" "));
        }
        let (next, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i as u32, v))
            .unwrap();
        let raw = tokenizer.token_text(next).unwrap_or("?");
        println!("[{step:02}] id={next} raw={raw:?}");
        out.push_str(raw);
        if next == tokenizer.eos_token_id {
            break;
        }
        logits = engine.forward_token(&mut table, next, tokens.len() + step)?;
    }
    println!("=== raw output ===\n{out}");
    Ok(())
}
