//! Ground-truth hardware bandwidth ceiling probe (cold DRAM 12/14/16T + GPU VRAM kernels).
//! Run: cargo test --release -p airtier-backend --features cuda --test bw_ceilings -- --ignored --nocapture

use airtier_backend::{iq_quants, matvec_q8k_serial};
use airtier_format::GgmlType;
use rayon::prelude::*;
use std::time::Instant;

fn make_q8k_weights(rows: usize, cols: usize, block_bytes: usize, seed: u8) -> Vec<u8> {
    let nb = cols / 256;
    let mut w = vec![seed; rows * nb * block_bytes];
    let d = half::f16::from_f32(0.01).to_le_bytes();
    for (i, blk) in w.chunks_exact_mut(block_bytes).enumerate() {
        blk[0..2].copy_from_slice(&d);
        if block_bytes >= 4 {
            blk[2..4].copy_from_slice(&d);
        }
        let mut s = (i as u32).wrapping_mul(2654435761).wrapping_add(seed as u32);
        for b in &mut blk[4..] {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
    }
    w
}

#[test]
#[ignore]
fn bench_ddr4_cold_dram_threads() {
    // 256 MiB working set (> 16x Ryzen 7 5800H 16 MiB L3 cache).
    let total_bytes = 256usize * 1024 * 1024;
    let buf: Vec<u64> = (0..total_bytes / 8)
        .map(|i| (i as u64).wrapping_mul(6364136223846793005))
        .collect();

    eprintln!("=== Cold-DRAM Raw Read Ceiling (256 MiB, AVX2/u64) ===");
    for threads in [12usize, 14, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let chunk = buf.len() / threads;
        let iters = 10usize;
        let mut best_u64 = 0.0f64;
        let mut best_avx = 0.0f64;
        pool.install(|| {
            for _ in 0..iters {
                let t0 = Instant::now();
                let sum: u64 = buf
                    .par_chunks(chunk)
                    .map(|s| {
                        let mut a0 = 0u64;
                        let mut a1 = 0u64;
                        let mut a2 = 0u64;
                        let mut a3 = 0u64;
                        let mut i = 0;
                        while i + 4 <= s.len() {
                            a0 = a0.wrapping_add(s[i]);
                            a1 = a1.wrapping_add(s[i + 1]);
                            a2 = a2.wrapping_add(s[i + 2]);
                            a3 = a3.wrapping_add(s[i + 3]);
                            i += 4;
                        }
                        a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3)
                    })
                    .sum();
                let dt = t0.elapsed().as_secs_f64();
                std::hint::black_box(sum);
                best_u64 = best_u64.max(total_bytes as f64 / dt / 1e9);
            }
            #[cfg(target_arch = "x86_64")]
            for _ in 0..iters {
                use std::arch::x86_64::*;
                let t0 = Instant::now();
                let sum: u64 = buf
                    .par_chunks(chunk)
                    .map(|s| unsafe {
                        let p = s.as_ptr() as *const __m256i;
                        let n = s.len() / 4;
                        let mut a0 = _mm256_setzero_si256();
                        let mut a1 = _mm256_setzero_si256();
                        let mut a2 = _mm256_setzero_si256();
                        let mut a3 = _mm256_setzero_si256();
                        let mut i = 0usize;
                        while i + 4 <= n {
                            a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(p.add(i)));
                            a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(p.add(i + 1)));
                            a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(p.add(i + 2)));
                            a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(p.add(i + 3)));
                            i += 4;
                        }
                        let t = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
                        let mut tmp = [0u64; 4];
                        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, t);
                        tmp[0].wrapping_add(tmp[1]).wrapping_add(tmp[2]).wrapping_add(tmp[3])
                    })
                    .sum();
                let dt = t0.elapsed().as_secs_f64();
                std::hint::black_box(sum);
                best_avx = best_avx.max(total_bytes as f64 / dt / 1e9);
            }
        });
        eprintln!("  ({threads}T): u64 best={best_u64:.2} GB/s | avx2 best={best_avx:.2} GB/s");
    }

    // Cold-DRAM quantized matvec (256 MiB pool per format, Qwen4 expert shapes)
    eprintln!("=== Cold-DRAM Qwen4 Quantized Matvec ===");
    for &(name, ty, rows, cols, bb) in &[
        ("IQ4_XS 512x2048", GgmlType::IQ4XS, 512usize, 2048usize, 136usize),
        ("Q4_K 2048x512", GgmlType::Q4K, 2048usize, 512usize, 144usize),
        ("IQ2_XXS 4096x768", GgmlType::IQ2XXS, 4096usize, 768usize, 66usize),
        ("IQ1_S 768x4096", GgmlType::IQ1S, 768usize, 4096usize, 50usize),
    ] {
        let mat_bytes = rows * (cols / 256) * bb;
        let n_mats = (128 * 1024 * 1024 / mat_bytes).max(4);
        let mats: Vec<Vec<u8>> = (0..n_mats)
            .map(|i| make_q8k_weights(rows, cols, bb, (i + 1) as u8))
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let y = iq_quants::quantize_row_q8_k(&x);
        let rb = (cols / 256) * bb;
        let mut out = vec![0.0f32; rows];
        let chunk_rows = (rows / 8).max(32);

        for threads in [12usize, 14, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let iters = n_mats.min(48);
            let dt = pool.install(|| {
                let t0 = Instant::now();
                for it in 0..iters {
                    let w = &mats[it % n_mats];
                    out.par_chunks_mut(chunk_rows).enumerate().for_each(|(ci, dst)| {
                        let r0 = ci * chunk_rows;
                        let nr = dst.len();
                        let off = r0 * rb;
                        let _ = matvec_q8k_serial(&w[off..off + nr * rb], ty, nr, cols, &x, &y, dst);
                    });
                }
                t0.elapsed().as_secs_f64()
            });
            let gbps = (mat_bytes as f64 * iters as f64) / dt / 1e9;
            eprintln!("  {name:18} ({threads}T, {:.2} MiB x {iters}): {gbps:.2} GB/s ({:.3} ms/mat)",
                mat_bytes as f64 / 1048576.0, dt * 1000.0 / iters as f64);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn bench_gpu_qwen4_kernels() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::ComputeBackend;
    let cuda = CudaBackend::new(1024 * 1024 * 1024).expect("cuda init");

    let cases: &[(&str, GgmlType, usize, usize, usize, usize)] = &[
        ("Q5_K qkvz 12288x2048", GgmlType::Q5K, 12288, 2048, 256, 176),
        ("Q8_0 attn_q 8192x2048", GgmlType::Q8_0, 8192, 2048, 32, 34),
        ("Q8_0 ssm_out 2048x4096", GgmlType::Q8_0, 2048, 4096, 32, 34),
        ("Q8_0 hc_di 260x8192", GgmlType::Q8_0, 260, 8192, 32, 34),
        ("Q6_K hc_up 8192x256", GgmlType::Q6K, 8192, 256, 256, 210),
        ("F32 gate_inp 256x2048", GgmlType::F32, 256, 2048, 1, 4),
        ("IQ4_XS exp 512x2048", GgmlType::IQ4XS, 512, 2048, 256, 136),
        ("Q4_K down 2048x512", GgmlType::Q4K, 2048, 512, 256, 144),
        ("Q8_0 lm_big 32768x2048", GgmlType::Q8_0, 32768, 2048, 32, 34),
    ];

    eprintln!("=== RTX 3050 Laptop Per-Kernel GPU VRAM BW ===");
    for &(name, ty, rows, cols, be, bb) in cases {
        let bytes = rows * (cols / be) * bb;
        let mut w = vec![0x33u8; bytes];
        if ty != GgmlType::F32 {
            let d = half::f16::from_f32(0.01).to_le_bytes();
            for blk in w.chunks_exact_mut(bb) {
                blk[0..2].copy_from_slice(&d);
            }
        } else {
            for c in w.chunks_exact_mut(4) {
                c.copy_from_slice(&0.01f32.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut out = vec![0.0f32; rows];
        cuda.matvec(&w, ty, rows, cols, &x, &mut out).unwrap();
        let iters = 100usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            cuda.matvec(&w, ty, rows, cols, &x, &mut out).unwrap();
        }
        let dt = t0.elapsed().as_secs_f64();
        let ms = dt * 1000.0 / iters as f64;
        let gbps = (bytes as f64 * iters as f64) / dt / 1e9;
        eprintln!("  {name:24} ({:5.2} MiB): {ms:6.3} ms => {gbps:6.2} GB/s", bytes as f64 / 1048576.0);
    }
}
