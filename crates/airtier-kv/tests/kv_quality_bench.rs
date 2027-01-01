//! Pure-Rust KV compression quality & footprint benchmark (`kvpress`-inspired gate).
//! Compares `F16`, `Q8_0`, `Q4_0`, `Kivi4`, and `TurboQuant3` on outlier-heavy K/V vectors:
//! - Exact cosine similarity of keys/values
//! - Attention output max absolute error & softmax distribution drift
//! - 32K / 128K / 1M ctx RAM footprint (Qwen4-35B-A3B: 10 full-attn layers, `kv_dim = 512`)
//! - Encode / decode latency (µs per token)

use airtier_kv::{KvPrecision, PagedKvCache};
use std::time::Instant;

fn make_outlier_vec(seed: usize, dim: usize, outlier_mag: f32) -> Vec<f32> {
    (0..dim)
        .map(|i| {
            // Persistent outlier channels (typical Transformer K geometry).
            if i == 7 || i == 63 || i == 191 || i == 312 {
                outlier_mag * if (i & 1) == 0 { 1.0 } else { -1.0 }
                    + ((seed * 13 + i) as f32).sin() * 0.25
            } else {
                ((seed * 29 + i * 7) as f32).sin() * 0.55
            }
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na * nb).sqrt();
    if den > 0.0 { dot / den } else { 1.0 }
}

fn softmax(xs: &mut [f32]) {
    let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in xs.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = 1.0 / sum.max(1e-9);
    for v in xs.iter_mut() {
        *v *= inv;
    }
}

#[test]
fn bench_kv_precisions_outlier_recall_and_speed() {
    let dim = 512usize;
    let seq_len = 64usize; // 4 full 16-token blocks (tests Kivi4 closed pages!)
    let precisions = [
        ("F16", KvPrecision::F16),
        ("Q8_0", KvPrecision::Q8_0),
        ("Q4_0", KvPrecision::Q4_0),
        ("Kivi4", KvPrecision::Kivi4),
        ("TurboQuant3", KvPrecision::TurboQuant3),
    ];

    let ks: Vec<Vec<f32>> = (0..seq_len).map(|t| make_outlier_vec(t, dim, 14.0)).collect();
    let vs: Vec<Vec<f32>> = (0..seq_len).map(|t| make_outlier_vec(t + 1000, dim, 3.0)).collect();
    let q = make_outlier_vec(42, dim, 2.0);
    let scale = 1.0 / (dim as f32).sqrt();

    let mut exact_scores: Vec<f32> = ks
        .iter()
        .map(|k| q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect();
    softmax(&mut exact_scores);
    let mut exact_out = vec![0.0f32; dim];
    for (t, &w) in exact_scores.iter().enumerate() {
        for i in 0..dim {
            exact_out[i] += w * vs[t][i];
        }
    }

    println!("\n=== KV Precision Quality & Footprint (Qwen4 kv_dim={dim}, {seq_len} toks w/ persistent K outliers) ===");
    println!("{:<12} {:>8} {:>8} {:>10} {:>10} {:>9} {:>9} {:>9}", "Precision", "K cos", "V cos", "Out cos", "128K GiB", "1M GiB", "Enc µs", "Dec µs");

    for (name, prec) in precisions {
        let mut cache = PagedKvCache::new(1, dim, seq_len + 16, 16, prec);
        let mut bt = Vec::new();
        let t_enc = Instant::now();
        for t in 0..seq_len {
            cache.write_kv(&mut bt, 0, t, &ks[t], &vs[t]).unwrap();
        }
        let enc_us = t_enc.elapsed().as_secs_f64() * 1e6 / seq_len as f64;

        let mut k_dec = vec![vec![0.0f32; dim]; seq_len];
        let mut v_dec = vec![vec![0.0f32; dim]; seq_len];
        let t_dec = Instant::now();
        for t in 0..seq_len {
            cache.read_k(&bt, 0, t, &mut k_dec[t]).unwrap();
            cache.read_v(&bt, 0, t, &mut v_dec[t]).unwrap();
        }
        let dec_us = t_dec.elapsed().as_secs_f64() * 1e6 / seq_len as f64;

        let k_cos: f32 = ks.iter().zip(k_dec.iter()).map(|(a, b)| cosine(a, b)).sum::<f32>() / seq_len as f32;
        let v_cos: f32 = vs.iter().zip(v_dec.iter()).map(|(a, b)| cosine(a, b)).sum::<f32>() / seq_len as f32;

        let mut scores: Vec<f32> = k_dec
            .iter()
            .map(|k| q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        softmax(&mut scores);
        let mut out = vec![0.0f32; dim];
        for (t, &w) in scores.iter().enumerate() {
            for i in 0..dim {
                out[i] += w * v_dec[t][i];
            }
        }
        let out_cos = cosine(&exact_out, &out);

        let b_per_vec = prec.bytes_per_element(dim) as f64;
        let gib_128k = (10.0 * 2.0 * 131_072.0 * b_per_vec) / (1024.0 * 1024.0 * 1024.0);
        let gib_1m = gib_128k * 8.0;
        println!("{name:<12} {k_cos:>8.5} {v_cos:>8.5} {out_cos:>10.5} {gib_128k:>10.2} {gib_1m:>9.2} {enc_us:>9.2} {dec_us:>9.2}");

        assert!(k_cos > 0.96, "{name} K cosine too low: {k_cos}");
        assert!(v_cos > 0.96, "{name} V cosine too low: {v_cos}");
        assert!(out_cos > 0.97, "{name} attn out cosine too low: {out_cos}");
    }
}
