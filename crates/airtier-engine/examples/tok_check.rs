//! Tokenizer round-trip check against a real GGUF:
//! `cargo run --release -p airtier-engine --example tok_check -- <path.gguf> "<text>"`

use airtier_engine::{GgufTokenizer, TransformerEngine};
use airtier_format::GgufFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: tok_check <gguf> [text]");
    let text = args
        .next()
        .unwrap_or_else(|| "The capital of France is".into());

    let gguf = GgufFile::open(&path)?;
    let config = TransformerEngine::new(
        &gguf,
        airtier_backend::CpuBackend::new(),
        64,
        airtier_kv::KvPrecision::F16,
    )?
    .config;
    let tokenizer = GgufTokenizer::from_gguf(&gguf, &config);

    println!("arch: {}", config.architecture);
    println!(
        "vocab: {} heads: {} kv: {} head_dim: {}",
        config.vocab_size, config.n_heads, config.n_kv_heads, config.head_dim
    );
    println!(
        "rope_theta: {} rms_eps: {} logit_scale: {}",
        config.rope_theta, config.rms_norm_eps, config.logit_scale
    );
    println!("eos: {} bos: {}", config.eos_token_id, config.bos_token_id);

    let tokens = tokenizer.encode(&text, true);
    println!("encode({text:?}) -> {} tokens: {:?}", tokens.len(), tokens);
    for &t in &tokens {
        print!("[{t}]={:?} ", tokenizer.decode_token(t));
    }
    println!();

    // Round-trip: decode the full sequence (greedy, no special-token filtering).
    let mut s = String::new();
    let mut ds = airtier_engine::DecodeState::new();
    for &t in &tokens {
        s.push_str(&ds.push_token(&tokenizer, t));
    }
    let tail = ds.finish();
    s.push_str(&tail);
    println!("decode(encode(text)) = {s:?}");

    // Forward-pass health: top-5 logits at the last prompt position.
    if std::env::var("TOK_FORWARD").is_ok() {
        let mut engine = TransformerEngine::new(
            &gguf,
            airtier_backend::CpuBackend::new(),
            64,
            airtier_kv::KvPrecision::F16,
        )?;
        let mut table = Vec::new();
        let mut logits = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            logits = engine.forward_token(&mut table, t, pos)?;
        }
        let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!(
            "logits: min={:.4} max={:.4}",
            logits.iter().cloned().fold(f32::INFINITY, f32::min),
            logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        );
        for (i, v) in top.iter().take(5) {
            println!(
                "  top: id={i} logit={v:.4} tok={:?}",
                tokenizer.decode_token(*i as u32)
            );
        }
        // Rank specific continuation candidates.
        for cand in [" Paris", "Paris", " London", " the", " Rome"] {
            let ids = tokenizer.encode(cand, false);
            if let Some(&id) = ids.first() {
                let logit = logits[id as usize];
                let rank = logits.iter().filter(|&&l| l > logit).count() + 1;
                println!("  candidate {cand:?}: id={id} logit={logit:.4} rank={rank}");
            }
        }
    }
    Ok(())
}
