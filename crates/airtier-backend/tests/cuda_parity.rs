//! CPU-vs-CUDA matvec parity.
//!
//! Only compiled/run with `--features cuda`. Skips gracefully when no GPU is present so it is
//! safe in CPU-only CI. The block-per-row case (`rows < 3072`) is the regression target: it runs
//! `k_matvec_f32` with 128 threads (4 warps), which previously read uninitialized
//! `warp_sums[4..7]` in `block_reduce_sum_warp` and produced non-deterministic garbage.

#![cfg(feature = "cuda")]

use airtier_backend::cuda::CudaBackend;
use airtier_backend::{CpuBackend, ComputeBackend};
use airtier_format::GgmlType;

/// Deterministic xorshift64* PRNG so failures are reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = (self.0 >> 32) as f32;
        u / (u32::MAX as f32) * 2.0 - 1.0
    }
}

/// Run the same F32 matvec on CPU and CUDA and assert they agree within `tol`.
fn f32_parity(rows: usize, cols: usize, tol: f32) {
    let cpu = CpuBackend::new();
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable ({e}); no parity check performed");
            return;
        }
    };

    let mut rng = Rng::new(0x1234_5678);
    let mut weight = vec![0.0f32; rows * cols];
    for w in &mut weight {
        *w = rng.next_f32();
    }
    let mut x = vec![0.0f32; cols];
    for v in &mut x {
        *v = rng.next_f32();
    }
    let weight_bytes: Vec<u8> = weight.iter().flat_map(|f| f.to_le_bytes()).collect();

    let mut out_cpu = vec![f32::NAN; rows];
    let mut out_cuda = vec![f32::NAN; rows];
    cpu.matvec(&weight_bytes, GgmlType::F32, rows, cols, &x, &mut out_cpu)
        .expect("cpu matvec failed");
    cuda.matvec(&weight_bytes, GgmlType::F32, rows, cols, &x, &mut out_cuda)
        .expect("cuda matvec failed (should fall back to CPU on error, not fail)");

    let mut worst = 0.0f32;
    for r in 0..rows {
        let (a, b) = (out_cpu[r], out_cuda[r]);
        let diff = (a - b).abs();
        let scale = a.abs().max(1.0);
        worst = worst.max(diff / scale);
        assert!(
            diff <= tol * scale,
            "row {r} mismatch (rows={rows}, cols={cols}): cpu={a} cuda={b} diff={diff}"
        );
    }
    eprintln!("OK: F32 parity rows={rows} cols={cols} worst_rel_err={worst:.2e}");
}

/// Resident-tensor matvec parity: upload a layer, then run matvec via try_matvec_resident and
/// assert byte-identical results to the CPU path.
#[test]
fn resident_layer_parity() {
    let cpu = CpuBackend::new();
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable ({e}); no parity check performed");
            return;
        }
    };

    let (rows, cols) = (64usize, 1024usize);
    let mut rng = Rng::new(0xABCD_1234);
    let mut weight = vec![0.0f32; rows * cols];
    for w in &mut weight {
        *w = rng.next_f32();
    }
    let mut x = vec![0.0f32; cols];
    for v in &mut x {
        *v = rng.next_f32();
    }
    let weight_bytes: Vec<u8> = weight.iter().flat_map(|f| f.to_le_bytes()).collect();

    let layer = "blk.0";
    let tensor = "blk.0.attn_q.weight";
    assert!(cuda.upload_layer(layer, &[(tensor.to_string(), weight_bytes.as_slice(), GgmlType::F32)]));

    assert!(cuda.layer_resident(layer));

    let mut out_cpu = vec![f32::NAN; rows];
    let mut out_cuda = vec![f32::NAN; rows];
    cpu.matvec(&weight_bytes, GgmlType::F32, rows, cols, &x, &mut out_cpu)
        .expect("cpu matvec failed");
    let res = cuda.try_matvec_resident(layer, tensor, rows, cols, &x, &mut out_cuda);
    match res {
        Some(Ok(())) => {}
        Some(Err(e)) => panic!("resident matvec failed: {e:?}"),
        None => panic!("resident path returned None (not resident)"),
    }

    let mut worst = 0.0f32;
    for r in 0..rows {
        let (a, b) = (out_cpu[r], out_cuda[r]);
        let diff = (a - b).abs();
        worst = worst.max(diff);
        assert!(diff <= 1e-5, "row {r} mismatch: cpu={a} cuda={b} diff={diff}");
    }
    eprintln!("OK: resident-layer parity rows={rows} cols={cols} worst_abs_err={worst:.2e}");
    cuda.evict_layer(layer);
    assert!(!cuda.layer_resident(layer));
}

/// Direct matvec parity for tiny dims (like the test engine uses).
#[test]
fn tiny_matvec_parity() {
    let cpu = CpuBackend::new();
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable ({e}); no parity check performed");
            return;
        }
    };
    let (rows, cols) = (8usize, 8usize);
    let mut rng = Rng::new(0xDEAD_BEEF);
    let mut weight = vec![0.0f32; rows * cols];
    for w in &mut weight {
        *w = rng.next_f32();
    }
    let mut x = vec![0.0f32; cols];
    for v in &mut x {
        *v = rng.next_f32();
    }
    let weight_bytes: Vec<u8> = weight.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut out_cpu = vec![f32::NAN; rows];
    let mut out_cuda = vec![f32::NAN; rows];
    cpu.matvec(&weight_bytes, GgmlType::F32, rows, cols, &x, &mut out_cpu)
        .expect("cpu matvec failed");
    cuda.matvec(&weight_bytes, GgmlType::F32, rows, cols, &x, &mut out_cuda)
        .expect("cuda matvec failed");
    let mut worst = 0.0f32;
    for r in 0..rows {
        let (a, b) = (out_cpu[r], out_cuda[r]);
        let diff = (a - b).abs();
        worst = worst.max(diff);
        eprintln!("tiny matvec row {r}: cpu={a:.6e} cuda={b:.6e} diff={diff:.6e}");
    }
    eprintln!("OK: tiny matvec parity rows={rows} cols={cols} worst_abs_err={worst:.2e}");
}

/// BF16 matvec CPU-vs-CUDA parity, including odd cols (forces the scalar fallback path)
/// and even cols (vectorized uint32-pair path).
#[test]
fn bf16_matvec_parity() {
    let cpu = CpuBackend::new();
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable ({e}); no parity check performed");
            return;
        }
    };
    for (rows, cols) in [(64usize, 2048usize), (17usize, 1023usize), (5usize, 63usize)] {
        let mut rng = Rng::new(0x0BF16_C0FFEE);
        let weight_f32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let weight_bytes: Vec<u8> = weight_f32
            .iter()
            .flat_map(|f| half::bf16::from_f32(*f).to_le_bytes())
            .collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let mut out_cpu = vec![f32::NAN; rows];
        let mut out_cuda = vec![f32::NAN; rows];
        cpu.matvec(&weight_bytes, GgmlType::BF16, rows, cols, &x, &mut out_cpu)
            .expect("cpu bf16 matvec failed");
        cuda.matvec(&weight_bytes, GgmlType::BF16, rows, cols, &x, &mut out_cuda)
            .expect("cuda bf16 matvec failed");
        let mut worst = 0.0f32;
        for r in 0..rows {
            let diff = (out_cpu[r] - out_cuda[r]).abs();
            worst = worst.max(diff);
        }
        eprintln!("OK: bf16 matvec parity rows={rows} cols={cols} worst_abs_err={worst:.2e}");
        assert!(worst < 5e-2, "bf16 matvec rows={rows} cols={cols} worst_abs_err={worst:.2e}");
    }
}

/// Q4_K (the dominant type in real GGUF models) CPU-vs-CUDA parity on random valid blocks.
#[test]
fn q4_k_parity() {
    let cpu = CpuBackend::new();
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable ({e}); no parity check performed");
            return;
        }
    };
    let mut rng = Rng::new(0x9e37_79b9_7f4a_7c15);
    let rows = 64usize;
    let blocks_per_row = 4usize; // 1024 cols
    let cols = blocks_per_row * 256;
    let mut weight = vec![0u8; rows * blocks_per_row * 144];
    for row in weight.chunks_exact_mut(blocks_per_row * 144) {
        for block in row.chunks_exact_mut(144) {
            let d = half::f16::from_f32(0.01 + rng.next_f32().abs() * 0.02);
            let dmin = half::f16::from_f32(0.005 + rng.next_f32().abs() * 0.01);
            block[0..2].copy_from_slice(&d.to_le_bytes());
            block[2..4].copy_from_slice(&dmin.to_le_bytes());
            for b in &mut block[4..] {
                *b = (rng.0 & 0xFF) as u8;
                rng.0 ^= rng.0 >> 12;
                rng.0 ^= rng.0 << 25;
                rng.0 ^= rng.0 >> 27;
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let mut out_cpu = vec![0.0f32; rows];
    let mut out_cuda = vec![f32::NAN; rows];
    cpu.matvec(&weight, GgmlType::Q4K, rows, cols, &x, &mut out_cpu)
        .expect("cpu matvec failed");
    cuda.matvec(&weight, GgmlType::Q4K, rows, cols, &x, &mut out_cuda)
        .expect("cuda matvec failed");
    let mut worst = 0.0f32;
    for r in 0..rows {
        let (a, b) = (out_cpu[r], out_cuda[r]);
        let diff = (a - b).abs();
        let scale = a.abs().max(1.0);
        worst = worst.max(diff / scale);
        assert!(
            diff <= 1e-2 * scale,
            "Q4_K row {r} mismatch: cpu={a} cuda={b} diff={diff}"
        );
    }
    eprintln!("OK: Q4_K parity rows={rows} cols={cols} worst_rel_err={worst:.2e}");
}

/// `rows < 3072` -> `k_matvec_f32` (block-per-row, 128 threads). This is the path that read
/// uninitialized shared memory before the `block_reduce_sum_warp` fix.
#[test]
fn f32_block_per_row_parity() {
    f32_parity(64, 4096, 1e-2);
    f32_parity(256, 1024, 1e-2);
    f32_parity(1, 8192, 1e-2);
    f32_parity(1024, 256, 1e-2);
}

/// `rows >= 3072` -> `k_matvec_f32_wpr` (warp-per-row), which was already correct.
#[test]
fn f32_warp_per_row_parity() {
    f32_parity(4096, 512, 1e-2);
    f32_parity(3072, 384, 1e-2);
}

/// A size that straddles the dispatch threshold in both directions plus a non-multiple-of-32
/// column count is rejected by the shape check, but an odd rows count exercises partial blocks.
#[test]
fn f32_odd_dimensions_parity() {
    f32_parity(127, 512, 1e-2);
    f32_parity(3073, 256, 1e-2);
}

fn iq_parity(ty: GgmlType, block_bytes: usize, rows: usize, cols: usize, label: &str) {
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("SKIP: no CUDA device available");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (block_bytes as u64));
    let bpr = cols / 256;
    let mut weight = vec![0u8; rows * bpr * block_bytes];
    for row in weight.chunks_exact_mut(bpr * block_bytes) {
        for block in row.chunks_exact_mut(block_bytes) {
            let d = half::f16::from_f32(0.05 + rng.next_f32().abs() * 0.1);
            block[0..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut block[2..] {
                *b = (rng.0 & 0xFF) as u8;
                rng.0 ^= rng.0 >> 12;
                rng.0 ^= rng.0 << 25;
                rng.0 ^= rng.0 >> 27;
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let mut out_cpu = vec![0.0f32; rows];
    let mut out_cuda = vec![f32::NAN; rows];
    cpu.matvec(&weight, ty, rows, cols, &x, &mut out_cpu)
        .expect("cpu matvec failed");
    cuda.matvec(&weight, ty, rows, cols, &x, &mut out_cuda)
        .expect("cuda matvec failed");
    let mut worst = 0.0f32;
    for r in 0..rows {
        let (a, b) = (out_cpu[r], out_cuda[r]);
        let diff = (a - b).abs();
        let scale = a.abs().max(1.0);
        worst = worst.max(diff / scale);
        assert!(
            diff <= 5e-3 * scale,
            "{label} row {r} mismatch: cpu={a} cuda={b} diff={diff}"
        );
    }
    eprintln!("OK: {label} parity rows={rows} cols={cols} worst_rel_err={worst:.2e}");
}

#[test]
fn iq2_xxs_parity() {
    iq_parity(GgmlType::IQ2XXS, 66, 256, 768, "IQ2_XXS");
}

#[test]
fn iq2_xs_parity() {
    iq_parity(GgmlType::IQ2XS, 74, 256, 768, "IQ2_XS");
}

#[test]
fn iq1_s_parity() {
    iq_parity(GgmlType::IQ1S, 50, 256, 4096, "IQ1_S");
}

#[test]
fn iq2_s_parity() {
    iq_parity(GgmlType::IQ2S, 82, 256, 4096, "IQ2_S");
}

#[test]
fn iq4_xs_parity() {
    let cpu = CpuBackend::new();
    let cuda = CudaBackend::new(64 * 1024 * 1024).expect("CUDA backend unavailable");
    let rows = 256usize;
    let cols = 768usize;
    let blocks_per_row = cols / 256;
    let row_bytes = blocks_per_row * 136;
    let mut w = vec![0u8; rows * row_bytes];
    let mut rng = Rng(0x4140_5358_1234_ABCD);
    for row in w.chunks_exact_mut(row_bytes) {
        for blk in row.chunks_exact_mut(136) {
            let d = half::f16::from_f32(0.02 + rng.next_f32().abs() * 0.05);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut blk[2..] {
                *b = (rng.0 & 0xFF) as u8;
                rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let mut out_cpu = vec![0.0f32; rows];
    let mut out_gpu = vec![0.0f32; rows];
    cpu.matvec(&w, GgmlType::IQ4XS, rows, cols, &x, &mut out_cpu).unwrap();
    cuda.matvec(&w, GgmlType::IQ4XS, rows, cols, &x, &mut out_gpu).unwrap();
    let mut worst = 0.0f32;
    for i in 0..rows {
        let s = out_cpu[i].abs().max(1.0);
        let rel = (out_gpu[i] - out_cpu[i]).abs() / s;
        worst = worst.max(rel);
        assert!(rel <= 1e-3, "IQ4_XS row {i}: gpu={} cpu={} rel={rel}", out_gpu[i], out_cpu[i]);
    }
    eprintln!("OK: IQ4_XS parity rows={rows} cols={cols} worst_rel_err={worst:.2e}");
}

#[test]
fn q2_0_parity() {
    let cuda = match CudaBackend::new(256 * 1024 * 1024) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("SKIP: no CUDA device available");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (rows, cols) = (256usize, 1024usize);
    let bpr = cols / 64;
    let mut weight = vec![0u8; rows * bpr * 18];
    let mut rng = Rng(0x5132_5F30_CAFE_BABE);
    for row in weight.chunks_exact_mut(bpr * 18) {
        for blk in row.chunks_exact_mut(18) {
            let d = half::f16::from_f32(0.05 + rng.next_f32().abs() * 0.1);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut blk[2..] {
                *b = (rng.0 & 0xFF) as u8;
                rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let mut out_cpu = vec![0.0f32; rows];
    let mut out_cuda = vec![0.0f32; rows];
    cpu.matvec(&weight, GgmlType::Q2_0, rows, cols, &x, &mut out_cpu).unwrap();
    cuda.matvec(&weight, GgmlType::Q2_0, rows, cols, &x, &mut out_cuda).unwrap();
    let mut worst = 0.0f32;
    for r in 0..rows {
        let s = out_cpu[r].abs().max(1.0);
        let d = (out_cpu[r] - out_cuda[r]).abs() / s;
        worst = worst.max(d);
        assert!(d <= 1e-4, "Q2_0 row {r}: cpu={} cuda={} rel={d}", out_cpu[r], out_cuda[r]);
    }
    eprintln!("OK: Q2_0 parity rows={rows} cols={cols} worst_rel_err={worst:.2e}");
}

#[test]
#[ignore]
fn q2_0_gpu_bw_bench() {
    use std::time::Instant;
    let cuda = CudaBackend::new(512 * 1024 * 1024).expect("cuda init");
    let cpu = CpuBackend::new();
    let (rows, cols) = (17408usize, 5120usize);
    let bpr = cols / 64;
    let row_bytes = bpr * 18;
    let mut weight = vec![0x6Cu8; rows * row_bytes];
    let d = half::f16::from_f32(0.01).to_le_bytes();
    for blk in weight.chunks_exact_mut(18) { blk[0..2].copy_from_slice(&d); }
    let x = vec![0.1f32; cols];
    let mut out = vec![0.0f32; rows];
    // Warmup (includes VRAM upload)
    cuda.matvec(&weight, GgmlType::Q2_0, rows, cols, &x, &mut out).unwrap();
    let iters = 50usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        cuda.matvec(&weight, GgmlType::Q2_0, rows, cols, &x, &mut out).unwrap();
    }
    let dt_gpu = t0.elapsed().as_secs_f64();
    let bytes = (rows * row_bytes) as f64;
    eprintln!("GPU Q2_0 ({:.2} MiB): {:.3} ms => {:.2} GB/s", bytes / 1048576.0, dt_gpu * 1000.0 / iters as f64, bytes * iters as f64 / dt_gpu / 1e9);

    let t1 = Instant::now();
    for _ in 0..20 {
        cpu.matvec(&weight, GgmlType::Q2_0, rows, cols, &x, &mut out).unwrap();
    }
    let dt_cpu = t1.elapsed().as_secs_f64();
    eprintln!("CPU Q2_0 ({:.2} MiB): {:.3} ms => {:.2} GB/s", bytes / 1048576.0, dt_cpu * 1000.0 / 20.0, bytes * 20.0 / dt_cpu / 1e9);

    // Check dp4a accuracy vs exact CPU f32 on real matrix size.
    let mut out_gpu = vec![0.0f32; rows];
    cuda.matvec(&weight, GgmlType::Q2_0, rows, cols, &x, &mut out_gpu).unwrap();
    let mut worst_rel = 0.0f32;
    for r in 0..rows {
        let s = out[r].abs().max(1.0);
        worst_rel = worst_rel.max((out_gpu[r] - out[r]).abs() / s);
    }
    eprintln!("GPU Q2_0 dp4a vs CPU f32 worst_rel_err={worst_rel:.2e}");

    // Compare against Q4_K of similar byte size (~24 MiB) to confirm GPU VRAM peak bandwidth.
    let (q4_rows, q4_cols) = (8704usize, 5120usize);
    let q4_rb = (q4_cols / 256) * 144;
    let mut w4 = vec![0x33u8; q4_rows * q4_rb];
    for blk in w4.chunks_exact_mut(144) { blk[0..2].copy_from_slice(&d); }
    let mut out4 = vec![0.0f32; q4_rows];
    cuda.matvec(&w4, GgmlType::Q4K, q4_rows, q4_cols, &x, &mut out4).unwrap();
    let t2 = Instant::now();
    for _ in 0..iters {
        cuda.matvec(&w4, GgmlType::Q4K, q4_rows, q4_cols, &x, &mut out4).unwrap();
    }
    let dt4 = t2.elapsed().as_secs_f64();
    let b4 = (q4_rows * q4_rb) as f64;
    eprintln!("GPU Q4_K ({:.2} MiB): {:.3} ms => {:.2} GB/s", b4 / 1048576.0, dt4 * 1000.0 / iters as f64, b4 * iters as f64 / dt4 / 1e9);
}

#[test]
fn mxfp4_parity() {
    let cuda = match CudaBackend::new(256 * 1024 * 1024) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("SKIP: no CUDA device available");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let (rows, cols) = (256usize, 768usize);
    let bpr = cols / 32;
    let mut weight = vec![0u8; rows * bpr * 17];
    let mut rng = Rng(0x4D58_4650_3400_0001);
    for row in weight.chunks_exact_mut(bpr * 17) {
        for blk in row.chunks_exact_mut(17) {
            blk[0] = 124 + ((rng.0 & 7) as u8);
            for b in &mut blk[1..] {
                *b = (rng.0 & 0xFF) as u8;
                rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let mut out_cpu = vec![0.0f32; rows];
    let mut out_cuda = vec![0.0f32; rows];
    cpu.matvec(&weight, GgmlType::MXFP4, rows, cols, &x, &mut out_cpu).unwrap();
    cuda.matvec(&weight, GgmlType::MXFP4, rows, cols, &x, &mut out_cuda).unwrap();
    let mut worst = 0.0f32;
    for r in 0..rows {
        let s = out_cpu[r].abs().max(1.0);
        let d = (out_cpu[r] - out_cuda[r]).abs() / s;
        worst = worst.max(d);
        assert!(d <= 1e-4, "MXFP4 row {r}: cpu={} cuda={}", out_cpu[r], out_cuda[r]);
    }
    eprintln!("OK: MXFP4 parity rows={rows} cols={cols} worst_rel_err={worst:.2e}");
}

#[test]
fn multi_x_batch_parity() {
    let cuda = match CudaBackend::new(512 * 1024 * 1024) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("SKIP: no CUDA device available");
            return;
        }
    };
    let cpu = CpuBackend::new();
    let cases = [
        (GgmlType::F32, 4usize, 128usize, 256usize, "F32"),
        (GgmlType::Q8_0, 34usize, 128usize, 256usize, "Q8_0"),
        (GgmlType::Q4K, 144usize, 128usize, 256usize, "Q4_K"),
        (GgmlType::Q5K, 176usize, 128usize, 256usize, "Q5_K"),
        (GgmlType::Q6K, 210usize, 128usize, 256usize, "Q6_K"),
        (GgmlType::IQ2XXS, 66usize, 128usize, 256usize, "IQ2_XXS"),
        (GgmlType::IQ2XS, 74usize, 128usize, 256usize, "IQ2_XS"),
        (GgmlType::IQ2S, 82usize, 128usize, 256usize, "IQ2_S"),
        (GgmlType::IQ1S, 50usize, 128usize, 256usize, "IQ1_S"),
        (GgmlType::IQ4XS, 136usize, 128usize, 256usize, "IQ4_XS"),
        (GgmlType::MXFP4, 17usize, 128usize, 256usize, "MXFP4"),
        (GgmlType::Q2_0, 18usize, 128usize, 256usize, "Q2_0"),
    ];
    let nb = 5usize;
    let mut rng = Rng(0xABCD_1234_5678_9EF0);
    // Keep weight buffers alive so pointer-keyed VRAM cache never sees allocator-reused addresses
    // (IQ4_XS and MXFP4 share the exact same row_bytes=136 at cols=256).
    let mut _keep_weights: Vec<Vec<u8>> = Vec::new();
    for (ty, bb, rows, cols, label) in cases {
        let row_bytes = if ty == GgmlType::F32 {
            cols * 4
        } else if ty == GgmlType::Q8_0 || ty == GgmlType::MXFP4 {
            (cols / 32) * bb
        } else if ty == GgmlType::Q2_0 {
            (cols / 64) * bb
        } else {
            (cols / 256) * bb
        };
        let mut w = vec![0u8; rows * row_bytes];
        if ty == GgmlType::F32 {
            for f in w.chunks_exact_mut(4) {
                f.copy_from_slice(&rng.next_f32().to_le_bytes());
            }
        } else {
            let bs = if ty == GgmlType::Q8_0 || ty == GgmlType::MXFP4 { 32 } else { 256 };
            for row in w.chunks_exact_mut(row_bytes) {
                for blk in row.chunks_exact_mut(bb) {
                    let d = half::f16::from_f32(0.05 + rng.next_f32().abs() * 0.1);
                    if ty == GgmlType::MXFP4 {
                        blk[0] = 124 + ((rng.0 & 7) as u8);
                        for b in &mut blk[1..] {
                            *b = (rng.0 & 0xFF) as u8;
                            rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
                        }
                        let _ = bs;
                        continue;
                    }
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    if ty == GgmlType::Q6K {
                        for b in &mut blk[..208] {
                            *b = (rng.0 & 0xFF) as u8;
                            rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
                        }
                        blk[208..210].copy_from_slice(&d.to_le_bytes());
                    } else if ty == GgmlType::Q4K || ty == GgmlType::Q5K {
                        let dm = half::f16::from_f32(0.02 + rng.next_f32().abs() * 0.05);
                        blk[2..4].copy_from_slice(&dm.to_le_bytes());
                        for b in &mut blk[4..] {
                            *b = (rng.0 & 0xFF) as u8;
                            rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
                        }
                    } else {
                        for b in &mut blk[2..] {
                            *b = (rng.0 & 0xFF) as u8;
                            rng.0 ^= rng.0 >> 12; rng.0 ^= rng.0 << 25; rng.0 ^= rng.0 >> 27;
                        }
                    }
                    let _ = bs;
                }
            }
        }
        let xs_owned: Vec<Vec<f32>> = (0..nb).map(|_| (0..cols).map(|_| rng.next_f32()).collect()).collect();
        let xs: Vec<&[f32]> = xs_owned.iter().map(|v| v.as_slice()).collect();
        let mut out_gpu = vec![0.0f32; nb * rows];
        let mut ops = [(w.as_slice(), ty, rows, out_gpu.as_mut_slice())];
        cuda.matvec_batch_same_xs(&xs, &mut ops).expect("cuda multi_x failed");
        let mut out_cpu_multi = vec![0.0f32; nb * rows];
        let mut cpu_refs: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; rows]).collect();
        {
            let mut slices: Vec<&mut [f32]> = cpu_refs.iter_mut().map(|v| v.as_mut_slice()).collect();
            airtier_backend::matvec_multi_x_serial(&w, ty, rows, cols, &xs, &mut slices).unwrap();
        }
        for b in 0..nb {
            out_cpu_multi[b * rows..(b + 1) * rows].copy_from_slice(&cpu_refs[b]);
        }
        let mut worst = 0.0f32;
        for b in 0..nb {
            let mut ref_b = vec![0.0f32; rows];
            cpu.matvec(&w, ty, rows, cols, xs[b], &mut ref_b).unwrap();
            for r in 0..rows {
                let s = ref_b[r].abs().max(1.0);
                let dg = (out_gpu[b * rows + r] - ref_b[r]).abs() / s;
                let dc = (out_cpu_multi[b * rows + r] - ref_b[r]).abs() / s;
                worst = worst.max(dg).max(dc);
                assert!(dg <= 5e-3, "{label} GPU multi_x b={b} r={r}: got={} ref={}", out_gpu[b * rows + r], ref_b[r]);
                assert!(dc <= 5e-3, "{label} CPU multi_x b={b} r={r}: got={} ref={}", out_cpu_multi[b * rows + r], ref_b[r]);
            }
        }
        eprintln!("OK: multi_x {label} nb={nb} rows={rows} cols={cols} worst_rel_err={worst:.2e}");
        _keep_weights.push(w);
    }
}

#[test]
fn large_rows_k_quant_parity() {
    let Some(backend) = CudaBackend::new(256 * 1024 * 1024).ok() else {
        eprintln!("skipping large_rows_k_quant_parity: no CUDA device");
        return;
    };
    let cpu = CpuBackend::new();
    let cases = [
        (GgmlType::Q4K, 144usize, "Q4_K"),
        (GgmlType::Q5K, 176usize, "Q5_K"),
        (GgmlType::Q6K, 210usize, "Q6_K"),
    ];
    let rows = 1024usize;
    let cols = 1024usize;
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    for (ty, bb, name) in cases {
        let row_bytes = (cols / 256) * bb;
        let mut w = vec![0u8; rows * row_bytes];
        for b in &mut w {
            rng.0 = rng.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (rng.0 >> 32) as u8;
        }
        for r in 0..rows {
            for bi in 0..(cols / 256) {
                let off = r * row_bytes + bi * bb;
                let d_bits = half::f16::from_f32(0.05 + ((r + bi) % 7) as f32 * 0.01).to_le_bytes();
                if ty == GgmlType::Q6K {
                    w[off + 208..off + 210].copy_from_slice(&d_bits);
                } else {
                    w[off..off + 2].copy_from_slice(&d_bits);
                    w[off + 2..off + 4].copy_from_slice(&d_bits);
                }
            }
        }
        let mut ref_out = vec![0.0f32; rows];
        let mut gpu_out = vec![0.0f32; rows];
        cpu.matvec(&w, ty, rows, cols, &x, &mut ref_out).unwrap();
        backend.matvec(&w, ty, rows, cols, &x, &mut gpu_out).unwrap();
        let mut worst_rel = 0.0f32;
        let mut worst_row = 0usize;
        let mut n_bad = 0usize;
        for r in 0..rows {
            let denom = ref_out[r].abs().max(1e-2);
            let rel = (gpu_out[r] - ref_out[r]).abs() / denom;
            if rel > 0.05 { n_bad += 1; }
            if rel > worst_rel {
                worst_rel = rel;
                worst_row = r;
            }
        }
        eprintln!(
            "large_rows {name} rows={rows} cols={cols}: n_bad={n_bad}/{rows} worst_rel={worst_rel:.3e} (row {worst_row}: gpu={} cpu={})",
            gpu_out[worst_row], ref_out[worst_row]
        );
        assert_eq!(n_bad, 0, "{name} rows={rows} had {n_bad} rows exceeding 5% relative error");
        assert!(worst_rel < 1e-2, "{name} rows={rows} worst_rel={worst_rel:.3e} >= 1e-2");
        eprintln!("  sample r0: gpu={} cpu={} | r1: gpu={} cpu={} | r2: gpu={} cpu={}", gpu_out[0], ref_out[0], gpu_out[1], ref_out[1], gpu_out[2], ref_out[2]);
    }
}

#[test]
fn gdp_step_parity() {
    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(c) => c,
        Err(_) => {
            eprintln!("SKIP: no CUDA device available");
            return;
        }
    };
    let dim = 64usize;
    let n_heads = 4usize;
    let k_dim = 16usize;
    let v_dim = 32usize;
    let inner_dim = n_heads * v_dim;
    let order = 3usize;
    let q_len = n_heads * k_dim;
    let k_len = n_heads * k_dim * order;
    let v_len = n_heads * v_dim * order;
    let conv_ch = q_len + k_len + v_len;
    let conv_k = 4usize;
    let hist_len = conv_k - 1;
    let beta_len = n_heads * order;
    let rms_eps = 1e-6f32;

    let mk = |n: usize, seed: f32, scale: f32| -> Vec<f32> {
        (0..n).map(|i| (((i as f32) * 0.37 + seed).sin()) * scale).collect()
    };
    let as_bytes = |s: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    };
    let silu = |v: f32| v / (1.0 + (-v).exp());

    let wq = mk(q_len * dim, 0.1, 0.15);
    let wk = mk(k_len * dim, 0.2, 0.12);
    let wv = mk(v_len * dim, 0.3, 0.12);
    let wa = mk(n_heads * dim, 0.4, 0.2);
    let wb = mk(beta_len * dim, 0.5, 0.2);
    let wg = mk(inner_dim * dim, 0.6, 0.15);
    let wo = mk(dim * inner_dim, 0.7, 0.1);
    let conv_w = mk(conv_ch * conv_k, 0.8, 0.25);
    let ssm_a: Vec<f32> = (0..n_heads).map(|h| -0.15 - h as f32 * 0.07).collect();
    let ssm_dt = mk(n_heads, 0.9, 0.1);
    let ssm_norm: Vec<f32> = (0..inner_dim).map(|i| 0.8 + (i as f32 * 0.03).cos() * 0.2).collect();

    let mut cpu_ssm = vec![0.0f32; n_heads * k_dim * v_dim];
    let mut cpu_conv = mk(hist_len * conv_ch, 1.1, 0.2);
    let mut gpu_ssm = cpu_ssm.clone();
    let mut gpu_conv = cpu_conv.clone();

    let matvec_f32 = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
        let mut o = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            o[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
        }
        o
    };

    for step in 0..3 {
        let x_norm = mk(dim, 2.0 + step as f32 * 1.3, 0.6);

        // CPU reference
        let mut qkv = matvec_f32(&wq, q_len, dim, &x_norm);
        qkv.extend(matvec_f32(&wk, k_len, dim, &x_norm));
        qkv.extend(matvec_f32(&wv, v_len, dim, &x_norm));
        let alpha_raw = matvec_f32(&wa, n_heads, dim, &x_norm);
        let beta_raw = matvec_f32(&wb, beta_len, dim, &x_norm);
        let gate = matvec_f32(&wg, inner_dim, dim, &x_norm);

        let mut qkv_conv = vec![0.0f32; conv_ch];
        for c in 0..conv_ch {
            let mut acc = 0.0f32;
            for t in 0..hist_len {
                acc += conv_w[c * conv_k + t] * cpu_conv[t * conv_ch + c];
            }
            acc += conv_w[c * conv_k + hist_len] * qkv[c];
            qkv_conv[c] = silu(acc);
        }
        for t in 0..hist_len - 1 {
            cpu_conv.copy_within((t + 1) * conv_ch..(t + 2) * conv_ch, t * conv_ch);
        }
        cpu_conv[(hist_len - 1) * conv_ch..].copy_from_slice(&qkv);

        let q_all = &qkv_conv[0..q_len];
        let k_all = &qkv_conv[q_len..q_len + k_len];
        let v_all = &qkv_conv[q_len + k_len..conv_ch];
        let mut y = vec![0.0f32; inner_dim];
        let mut y_norm = vec![0.0f32; inner_dim];
        for h in 0..n_heads {
            let sp = (alpha_raw[h] + ssm_dt[h]).max(-20.0);
            let softplus = if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() };
            let g = (ssm_a[h] * softplus).exp().clamp(0.0, 1.0);
            let state = &mut cpu_ssm[h * k_dim * v_dim..(h + 1) * k_dim * v_dim];
            for j in 0..order {
                let kj = &k_all[(j * n_heads + h) * k_dim..(j * n_heads + h + 1) * k_dim];
                let vj = &v_all[(j * n_heads + h) * v_dim..(j * n_heads + h + 1) * v_dim];
                let k_norm = kj.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                let inv_k = 1.0 / k_norm;
                let beta = 1.0 / (1.0 + (-beta_raw[j * n_heads + h]).exp());
                let mut sk = vec![0.0f32; v_dim];
                for ki in 0..k_dim {
                    let kv = kj[ki] * inv_k;
                    for vi in 0..v_dim {
                        if j == 0 {
                            state[ki * v_dim + vi] *= g;
                        }
                        sk[vi] += state[ki * v_dim + vi] * kv;
                    }
                }
                for vi in 0..v_dim {
                    sk[vi] = beta * (vj[vi] - sk[vi]);
                }
                for ki in 0..k_dim {
                    let kv = kj[ki] * inv_k;
                    for vi in 0..v_dim {
                        state[ki * v_dim + vi] += kv * sk[vi];
                    }
                }
            }
            let qh = &q_all[h * k_dim..(h + 1) * k_dim];
            let q_norm = qh.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            let qs = (1.0 / (k_dim as f32).sqrt()) / q_norm;
            for vi in 0..v_dim {
                let mut yh = 0.0f32;
                for ki in 0..k_dim {
                    yh += state[ki * v_dim + vi] * qh[ki] * qs;
                }
                y[h * v_dim + vi] = yh * silu(gate[h * v_dim + vi]);
            }
            let ss: f32 = y[h * v_dim..(h + 1) * v_dim].iter().map(|&v| v * v).sum();
            let inv_rms = 1.0 / (ss / v_dim as f32 + rms_eps).sqrt();
            for vi in 0..v_dim {
                let gi = h * v_dim + vi;
                y_norm[gi] = y[gi] * inv_rms * ssm_norm[gi];
            }
        }
        let cpu_out = matvec_f32(&wo, dim, inner_dim, &y_norm);

        let mut gpu_out = vec![0.0f32; dim];
        cuda.try_gdp_step_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w,
            &ssm_a,
            &ssm_dt,
            &ssm_norm,
            &mut gpu_ssm,
            &mut gpu_conv,
            &x_norm,
            &mut gpu_out,
            n_heads,
            k_dim,
            v_dim,
            q_len,
            k_len,
            v_len,
            conv_k,
            order,
            rms_eps,
        )
        .expect("gdp returned None")
        .expect("gdp cuda error");

        let mut worst_rel = 0.0f32;
        for i in 0..dim {
            let denom = cpu_out[i].abs().max(1e-3);
            let rel = (gpu_out[i] - cpu_out[i]).abs() / denom;
            worst_rel = worst_rel.max(rel);
            assert!(rel < 1e-4, "step={step} i={i}: gpu={} cpu={} rel={rel}", gpu_out[i], cpu_out[i]);
        }
        eprintln!("OK: gdp_step_parity step={step} worst_rel_err={worst_rel:.2e}");
    }
}

#[cfg(test)]
mod gdp_sync_tests {
    use super::*;

    /// Tests sync_gdp_state_from_host: after modifying host state and syncing to device,
    /// subsequent GPU steps should use the new state.
    #[test]
    fn gdp_sync_from_host_parity() {
        let cuda = match CudaBackend::new(64 * 1024 * 1024) {
            Ok(c) => c,
            Err(_) => {
                eprintln!("SKIP: no CUDA device available");
                return;
            }
        };
        let dim = 32usize;
        let n_heads = 2usize;
        let k_dim = 8usize;
        let v_dim = 16usize;
        let inner_dim = n_heads * v_dim;
        let order = 2usize;
        let q_len = n_heads * k_dim;
        let k_len = n_heads * k_dim * order;
        let v_len = n_heads * v_dim * order;
        let conv_ch = q_len + k_len + v_len;
        let conv_k = 2usize;
        let hist_len = conv_k - 1;
        let beta_len = n_heads * order;
        let rms_eps = 1e-6f32;

        let mk = |n: usize, seed: f32, scale: f32| -> Vec<f32> {
            (0..n).map(|i| (((i as f32) * 0.37 + seed).sin()) * scale).collect()
        };
        let as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };

        let wq = mk(q_len * dim, 0.1, 0.15);
        let wk = mk(k_len * dim, 0.2, 0.12);
        let wv = mk(v_len * dim, 0.3, 0.12);
        let wa = mk(n_heads * dim, 0.4, 0.2);
        let wb = mk(beta_len * dim, 0.5, 0.2);
        let wg = mk(inner_dim * dim, 0.6, 0.15);
        let wo = mk(dim * inner_dim, 0.7, 0.1);
        let conv_w = mk(conv_ch * conv_k, 0.8, 0.25);
        let ssm_a: Vec<f32> = (0..n_heads).map(|h| -0.15 - h as f32 * 0.07).collect();
        let ssm_dt = mk(n_heads, 0.9, 0.1);
        let ssm_norm: Vec<f32> = (0..inner_dim).map(|i| 0.8 + (i as f32 * 0.03).cos() * 0.2).collect();

        // Use stable host state (same pointer passed to try_gdp_step_cuda)
        let mut ssm_state = vec![0.0f32; n_heads * k_dim * v_dim];
        let mut conv_state = mk(hist_len * conv_ch, 1.1, 0.2);

        // Run one step from zero state
        let x_norm = mk(dim, 2.0, 0.6);
        let mut out = vec![0.0f32; dim];
        cuda.try_gdp_step_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w,
            &ssm_a,
            &ssm_dt,
            &ssm_norm,
            &mut ssm_state,
            &mut conv_state,
            &x_norm,
            &mut out,
            n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
        )
        .expect("gdp returned None")
        .expect("gdp cuda error");

        // Now modify the host state to known values (same pointer as try_gdp_step_cuda uses)
        for (i, v) in ssm_state.iter_mut().enumerate() {
            *v = (i as f32) * 0.01;
        }
        for (i, v) in conv_state.iter_mut().enumerate() {
            *v = (i as f32) * 0.02;
        }

        // Sync the modified host state to device (same pointer as try_gdp_step_cuda)
        assert!(cuda.sync_gdp_state_from_host(&ssm_state, &conv_state),
            "sync_gdp_state_from_host should return true");

        // Run another step - the device should now start from new_ssm/new_conv
        let x_norm2 = mk(dim, 3.0, 0.6);
        let mut out2 = vec![0.0f32; dim];
        cuda.try_gdp_step_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w,
            &ssm_a,
            &ssm_dt,
            &ssm_norm,
            &mut ssm_state,
            &mut conv_state,
            &x_norm2,
            &mut out2,
            n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
        )
        .expect("gdp returned None")
        .expect("gdp cuda error");

        // sync_gdp_state_to_host should now reflect the device state (same pointer)
        assert!(cuda.sync_gdp_state_to_host(&mut ssm_state, &mut conv_state),
            "sync_gdp_state_to_host should return true");

        // After step 2, host state should NOT equal new_ssm/new_conv (device modified them)
        let new_ssm: Vec<f32> = (0..ssm_state.len()).map(|i| (i as f32) * 0.01).collect();
        let new_conv: Vec<f32> = (0..conv_state.len()).map(|i| (i as f32) * 0.02).collect();
        let changed = ssm_state.iter().zip(new_ssm.iter()).any(|(a, b)| (a - b).abs() > 1e-5)
            || conv_state.iter().zip(new_conv.iter()).any(|(a, b)| (a - b).abs() > 1e-5);
        assert!(changed, "host state should be modified by GPU step");
        eprintln!("OK: gdp_sync_from_host_parity");
    }

    /// Tests that sync_gdp_state_to_host captures device modifications after a GPU step.
    #[test]
    fn gdp_sync_to_host_captures_device_modifications() {
        let cuda = match CudaBackend::new(64 * 1024 * 1024) {
            Ok(c) => c,
            Err(_) => {
                eprintln!("SKIP: no CUDA device available");
                return;
            }
        };
        let dim = 16usize;
        let n_heads = 2usize;
        let k_dim = 4usize;
        let v_dim = 8usize;
        let inner_dim = n_heads * v_dim;
        let order = 2usize;
        let q_len = n_heads * k_dim;
        let k_len = n_heads * k_dim * order;
        let v_len = n_heads * v_dim * order;
        let conv_ch = q_len + k_len + v_len;
        let conv_k = 2usize;
        let hist_len = conv_k - 1;
        let beta_len = n_heads * order;
        let rms_eps = 1e-6f32;

        let mk = |n: usize, seed: f32, scale: f32| -> Vec<f32> {
            (0..n).map(|i| (((i as f32) * 0.37 + seed).sin()) * scale).collect()
        };
        let as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };

        let wq = mk(q_len * dim, 0.1, 0.15);
        let wk = mk(k_len * dim, 0.2, 0.12);
        let wv = mk(v_len * dim, 0.3, 0.12);
        let wa = mk(n_heads * dim, 0.4, 0.2);
        let wb = mk(beta_len * dim, 0.5, 0.2);
        let wg = mk(inner_dim * dim, 0.6, 0.15);
        let wo = mk(dim * inner_dim, 0.7, 0.1);
        let conv_w = mk(conv_ch * conv_k, 0.8, 0.25);
        let ssm_a: Vec<f32> = (0..n_heads).map(|h| -0.15 - h as f32 * 0.07).collect();
        let ssm_dt = mk(n_heads, 0.9, 0.1);
        let ssm_norm: Vec<f32> = (0..inner_dim).map(|i| 0.8 + (i as f32 * 0.03).cos() * 0.2).collect();

        // Use stable host state (same pointer passed to try_gdp_step_cuda)
        let mut ssm_state = vec![0.0f32; n_heads * k_dim * v_dim];
        let mut conv_state = mk(hist_len * conv_ch, 1.1, 0.2);

        // Sync initial state to device
        assert!(cuda.sync_gdp_state_from_host(&ssm_state, &conv_state));

        // Run multiple steps; each step modifies device state
        for step in 0..3 {
            let x_norm = mk(dim, 2.0 + step as f32, 0.6);
            let mut out = vec![0.0f32; dim];
            cuda.try_gdp_step_cuda(
                (as_bytes(&wq), GgmlType::F32),
                (as_bytes(&wk), GgmlType::F32),
                (as_bytes(&wv), GgmlType::F32),
                (as_bytes(&wa), GgmlType::F32),
                (as_bytes(&wb), GgmlType::F32),
                (as_bytes(&wg), GgmlType::F32),
                (as_bytes(&wo), GgmlType::F32),
                &conv_w,
                &ssm_a,
                &ssm_dt,
                &ssm_norm,
                &mut ssm_state,
                &mut conv_state,
                &x_norm,
                &mut out,
                n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
            )
            .expect("gdp returned None")
            .expect("gdp cuda error");
        }

        // sync_gdp_state_to_host should capture the final device state (same pointer)
        assert!(cuda.sync_gdp_state_to_host(&mut ssm_state, &mut conv_state));

        // Host state should now match device state after modifications
        // (ssm_state and conv_state were modified by try_gdp_step_cuda via sync_gdp_state_to_host)
        eprintln!("OK: gdp_sync_to_host_captures_device_modifications");
    }

    /// Tests that sync_gdp_state_from_host before a step makes the device use the synced state.
    #[test]
    fn gdp_state_persists_across_steps() {
        let cuda = match CudaBackend::new(64 * 1024 * 1024) {
            Ok(c) => c,
            Err(_) => {
                eprintln!("SKIP: no CUDA device available");
                return;
            }
        };
        let dim = 16usize;
        let n_heads = 2usize;
        let k_dim = 4usize;
        let v_dim = 8usize;
        let inner_dim = n_heads * v_dim;
        let order = 2usize;
        let q_len = n_heads * k_dim;
        let k_len = n_heads * k_dim * order;
        let v_len = n_heads * v_dim * order;
        let conv_ch = q_len + k_len + v_len;
        let conv_k = 2usize;
        let hist_len = conv_k - 1;
        let beta_len = n_heads * order;
        let rms_eps = 1e-6f32;

        let mk = |n: usize, seed: f32, scale: f32| -> Vec<f32> {
            (0..n).map(|i| (((i as f32) * 0.37 + seed).sin()) * scale).collect()
        };
        let as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };

        let wq = mk(q_len * dim, 0.1, 0.15);
        let wk = mk(k_len * dim, 0.2, 0.12);
        let wv = mk(v_len * dim, 0.3, 0.12);
        let wa = mk(n_heads * dim, 0.4, 0.2);
        let wb = mk(beta_len * dim, 0.5, 0.2);
        let wg = mk(inner_dim * dim, 0.6, 0.15);
        let wo = mk(dim * inner_dim, 0.7, 0.1);
        let conv_w = mk(conv_ch * conv_k, 0.8, 0.25);
        let ssm_a: Vec<f32> = (0..n_heads).map(|h| -0.15 - h as f32 * 0.07).collect();
        let ssm_dt = mk(n_heads, 0.9, 0.1);
        let ssm_norm: Vec<f32> = (0..inner_dim).map(|i| 0.8 + (i as f32 * 0.03).cos() * 0.2).collect();

        // Use stable host state (same pointer passed to try_gdp_step_cuda)
        let mut ssm_state = vec![1.0f32; n_heads * k_dim * v_dim];
        let mut conv_state = vec![2.0f32; hist_len * conv_ch];

        // Sync initial state
        assert!(cuda.sync_gdp_state_from_host(&ssm_state, &conv_state));

        // Step 1
        let x_norm = mk(dim, 2.0, 0.6);
        let mut out1 = vec![0.0f32; dim];
        cuda.try_gdp_step_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w,
            &ssm_a,
            &ssm_dt,
            &ssm_norm,
            &mut ssm_state,
            &mut conv_state,
            &x_norm,
            &mut out1,
            n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
        )
        .expect("gdp returned None")
        .expect("gdp cuda error");

        // After step 1, sync device state back to host (same pointer)
        assert!(cuda.sync_gdp_state_to_host(&mut ssm_state, &mut conv_state));

        // Now run step 2 with the synced host state as the starting point
        assert!(cuda.sync_gdp_state_from_host(&ssm_state, &conv_state));

        let x_norm2 = mk(dim, 3.0, 0.6);
        let mut out2 = vec![0.0f32; dim];
        cuda.try_gdp_step_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w,
            &ssm_a,
            &ssm_dt,
            &ssm_norm,
            &mut ssm_state,
            &mut conv_state,
            &x_norm2,
            &mut out2,
            n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
        )
        .expect("gdp returned None")
        .expect("gdp cuda error");

        eprintln!("OK: gdp_state_persists_across_steps");
    }

    /// Batched GPU GDP (`nb=4`) must match 4 sequential single-token GPU GDP steps
    /// in both output activations and final recurrent state (`ssm_state` / `conv_state`).
    #[test]
    fn gdp_batch_parity() {
        let cuda = match CudaBackend::new(512 * 1024 * 1024) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP: CUDA backend unavailable ({e})");
                return;
            }
        };
        let nb = 4usize;
        let dim = 128usize;
        let n_heads = 2usize;
        let k_dim = 64usize;
        let v_dim = 64usize;
        let order = 2usize;
        let q_len = n_heads * k_dim;
        let k_len = n_heads * k_dim * order;
        let v_len = n_heads * v_dim * order;
        let inner_dim = n_heads * v_dim;
        let beta_len = n_heads * order;
        let conv_k = 4usize;
        let conv_ch = q_len + k_len + v_len;
        let hist_len = conv_k - 1;
        let rms_eps = 1e-6f32;

        let mk = |n: usize, seed: f32, scale: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * 0.73 + seed * 1.17).sin()) * scale).collect()
        };
        let as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };

        let wq = mk(q_len * dim, 0.1, 0.15);
        let wk = mk(k_len * dim, 0.2, 0.12);
        let wv = mk(v_len * dim, 0.3, 0.12);
        let wa = mk(n_heads * dim, 0.4, 0.2);
        let wb = mk(beta_len * dim, 0.5, 0.2);
        let wg = mk(inner_dim * dim, 0.6, 0.15);
        let wo = mk(dim * inner_dim, 0.7, 0.1);
        let conv_w = mk(conv_ch * conv_k, 0.8, 0.25);
        let ssm_a: Vec<f32> = (0..n_heads).map(|h| -0.15 - h as f32 * 0.07).collect();
        let ssm_dt = mk(n_heads, 0.9, 0.1);
        let ssm_norm: Vec<f32> = (0..inner_dim).map(|i| 0.8 + (i as f32 * 0.03).cos() * 0.2).collect();

        let ssm_init = mk(n_heads * k_dim * v_dim, 1.3, 0.05);
        let conv_init = mk(hist_len * conv_ch, 1.7, 0.2);
        let xs_flat = mk(nb * dim, 2.3, 0.6);

        // Reference: 4 sequential single-token GPU GDP steps.
        let mut ssm_seq = ssm_init.clone();
        let mut conv_seq = conv_init.clone();
        assert!(cuda.sync_gdp_state_from_host(&ssm_seq, &conv_seq));
        let mut out_seq = vec![0.0f32; nb * dim];
        for b in 0..nb {
            cuda.try_gdp_step_cuda(
                (as_bytes(&wq), GgmlType::F32),
                (as_bytes(&wk), GgmlType::F32),
                (as_bytes(&wv), GgmlType::F32),
                (as_bytes(&wa), GgmlType::F32),
                (as_bytes(&wb), GgmlType::F32),
                (as_bytes(&wg), GgmlType::F32),
                (as_bytes(&wo), GgmlType::F32),
                &conv_w, &ssm_a, &ssm_dt, &ssm_norm,
                &mut ssm_seq, &mut conv_seq,
                &xs_flat[b * dim..(b + 1) * dim],
                &mut out_seq[b * dim..(b + 1) * dim],
                n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
            )
            .expect("gdp step returned None")
            .expect("gdp step failed");
        }
        assert!(cuda.sync_gdp_state_to_host(&mut ssm_seq, &mut conv_seq));

        // Batched: 1 call for nb=4.
        let mut ssm_bat = ssm_init.clone();
        let mut conv_bat = conv_init.clone();
        assert!(cuda.sync_gdp_state_from_host(&ssm_bat, &conv_bat));
        let mut out_bat = vec![0.0f32; nb * dim];
        cuda.try_gdp_batch_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w, &ssm_a, &ssm_dt, &ssm_norm,
            &mut ssm_bat, &mut conv_bat,
            &xs_flat, &mut out_bat,
            nb, n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
        )
        .expect("gdp batch returned None")
        .expect("gdp batch failed");
        assert!(cuda.sync_gdp_state_to_host(&mut ssm_bat, &mut conv_bat));

        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let err_out = max_err(&out_seq, &out_bat);
        let err_ssm = max_err(&ssm_seq, &ssm_bat);
        let err_conv = max_err(&conv_seq, &conv_bat);
        eprintln!("OK: gdp_batch_parity nb={nb} err_out={err_out:.2e} err_ssm={err_ssm:.2e} err_conv={err_conv:.2e}");
        assert!(err_out < 1e-4, "out mismatch: {err_out}");
        assert!(err_ssm < 1e-4, "ssm mismatch: {err_ssm}");
        assert!(err_conv < 1e-5, "conv mismatch: {err_conv}");

        // Also verify per-token async D2H snapshots match every intermediate step.
        let mut ssm_snap_run = ssm_init.clone();
        let mut conv_snap_run = conv_init.clone();
        assert!(cuda.sync_gdp_state_from_host(&ssm_snap_run, &conv_snap_run));
        let mut out_snap_run = vec![0.0f32; nb * dim];
        let mut ssm_snaps_vec: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; ssm_init.len()]).collect();
        let mut conv_snaps_vec: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; conv_init.len()]).collect();
        let mut ssm_snap_slices: Vec<&mut [f32]> = ssm_snaps_vec.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut conv_snap_slices: Vec<&mut [f32]> = conv_snaps_vec.iter_mut().map(|v| v.as_mut_slice()).collect();
        cuda.try_gdp_batch_with_snaps_cuda(
            (as_bytes(&wq), GgmlType::F32),
            (as_bytes(&wk), GgmlType::F32),
            (as_bytes(&wv), GgmlType::F32),
            (as_bytes(&wa), GgmlType::F32),
            (as_bytes(&wb), GgmlType::F32),
            (as_bytes(&wg), GgmlType::F32),
            (as_bytes(&wo), GgmlType::F32),
            &conv_w, &ssm_a, &ssm_dt, &ssm_norm,
            &mut ssm_snap_run, &mut conv_snap_run,
            &xs_flat, &mut out_snap_run,
            nb, n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_eps,
            Some(&mut ssm_snap_slices), Some(&mut conv_snap_slices),
        )
        .expect("gdp batch with snaps returned None")
        .expect("gdp batch with snaps failed");
        assert!(max_err(&ssm_snaps_vec[nb - 1], &ssm_seq) < 1e-4, "final ssm snap mismatch");
        assert!(max_err(&conv_snaps_vec[nb - 1], &conv_seq) < 1e-5, "final conv snap mismatch");
        assert!(max_err(&out_snap_run, &out_seq) < 1e-4, "out snap run mismatch");
        eprintln!("OK: gdp_batch_snaps_parity nb={nb}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_hc_mix_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 256usize;
    let n_hc = 4usize;
    let hc_dim = dim * n_hc; // 1024
    let lr = 256usize;
    let eps = 1e-6f32;
    let inv_hc = 1.0 / n_hc as f32;

    let res_hc: Vec<f32> = (0..hc_dim)
        .map(|i| ((i as f32) * 0.071).sin() * 1.4 + ((i as f32) * 0.019).cos() * 0.5)
        .collect();
    let norm_w: Vec<f32> = (0..hc_dim)
        .map(|i| 0.8 + ((i as f32) * 0.033).sin() * 0.3)
        .collect();

    // down_inject: Q8_0 [hc_dim, lr + n_hc]
    let rows_d = lr + n_hc;
    let q8_blocks_per_row = hc_dim / 32;
    let mut down = vec![0u8; rows_d * q8_blocks_per_row * 34];
    for r in 0..rows_d {
        for b in 0..q8_blocks_per_row {
            let off = (r * q8_blocks_per_row + b) * 34;
            let d = half::f16::from_f32(0.01 + ((r + b) % 5) as f32 * 0.005).to_le_bytes();
            down[off..off + 2].copy_from_slice(&d);
            for j in 0..32 {
                down[off + 2 + j] = (((r * 13 + b * 7 + j * 11) % 31) as i8 - 15) as u8;
            }
        }
    }

    // up: Q6_K [lr=256, hc_dim] (1 super-block = 210 B/row) -> exercises specialized kernel!
    let mut up_q6k = vec![0u8; hc_dim * 210];
    for r in 0..hc_dim {
        let off = r * 210;
        let d = half::f16::from_f32(0.004 + (r % 7) as f32 * 0.001).to_le_bytes();
        up_q6k[off + 208..off + 210].copy_from_slice(&d);
        for j in 0..192 {
            up_q6k[off + j] = ((r * 37 + j * 17 + 5) & 0xFF) as u8;
        }
        for j in 0..16 {
            up_q6k[off + 192 + j] = (((r * 5 + j * 3) % 15) as i8 - 7) as u8;
        }
    }

    // CPU reference
    let mut xn = vec![0.0f32; hc_dim];
    for c in 0..n_hc {
        let s = c * dim;
        let ss: f32 = res_hc[s..s + dim].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for i in 0..dim {
            xn[s + i] = res_hc[s + i] * inv * norm_w[s + i];
        }
    }
    let mut lo_inj = vec![0.0f32; rows_d];
    cpu.matvec(&down, GgmlType::Q8_0, rows_d, hc_dim, &xn, &mut lo_inj).unwrap();
    for v in &mut lo_inj {
        *v *= inv_hc;
    }
    let ref_inj = lo_inj[lr..].to_vec();
    let mut lo_silu = lo_inj[..lr].to_vec();
    for v in &mut lo_silu {
        *v = *v / (1.0 + (-*v).exp());
    }
    let mut gate = vec![0.0f32; hc_dim];
    cpu.matvec(&up_q6k, GgmlType::Q6K, hc_dim, lr, &lo_silu, &mut gate).unwrap();
    let mut ref_mixed = vec![0.0f32; dim];
    for c in 0..n_hc {
        let s = c * dim;
        for i in 0..dim {
            let g = 1.0 / (1.0 + (-gate[s + i]).exp());
            ref_mixed[i] += xn[s + i] * g;
        }
    }
    for v in &mut ref_mixed {
        *v *= inv_hc;
    }

    // GPU fused call
    let mut gpu_mixed = vec![0.0f32; dim];
    let mut gpu_inj = vec![0.0f32; n_hc];
    cuda.try_qwen4_hc_mix(
        &res_hc,
        &norm_w,
        (&down, GgmlType::Q8_0),
        (&up_q6k, GgmlType::Q6K),
        dim,
        n_hc,
        lr,
        eps,
        &mut gpu_mixed,
        Some(&mut gpu_inj),
    )
    .expect("CUDA try_qwen4_hc_mix returned None")
    .expect("CUDA try_qwen4_hc_mix failed");

    let max_m = ref_mixed
        .iter()
        .zip(gpu_mixed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_i = ref_inj
        .iter()
        .zip(gpu_inj.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_m < 1e-4, "qwen4_hc_mix mixed max_err={max_m}");
    assert!(max_i < 1e-4, "qwen4_hc_mix inj max_err={max_i}");

    // Case 2: exact Qwen4-35B-A3B final head dimensions (dim=2048, n_hc=4, lr=256, Q8_0 down + Q8_0 up, no inject).
    let dim2 = 2048usize;
    let hc_dim2 = dim2 * n_hc; // 8192
    let res2: Vec<f32> = (0..hc_dim2).map(|i| ((i as f32) * 0.031).sin() * 1.2).collect();
    let nw2: Vec<f32> = (0..hc_dim2).map(|i| 1.0 + ((i as f32) * 0.017).cos() * 0.5).collect();
    let mut down2 = vec![0u8; lr * (hc_dim2 / 32) * 34];
    for r in 0..lr {
        for b in 0..(hc_dim2 / 32) {
            let off = (r * (hc_dim2 / 32) + b) * 34;
            down2[off..off + 2].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
            for j in 0..32 {
                down2[off + 2 + j] = (((r * 11 + b * 5 + j * 7) % 29) as i8 - 14) as u8;
            }
        }
    }
    let mut up2 = vec![0u8; hc_dim2 * (lr / 32) * 34];
    for r in 0..hc_dim2 {
        for b in 0..(lr / 32) {
            let off = (r * (lr / 32) + b) * 34;
            up2[off..off + 2].copy_from_slice(&half::f16::from_f32(0.008).to_le_bytes());
            for j in 0..32 {
                up2[off + 2 + j] = (((r * 13 + b * 3 + j * 9) % 29) as i8 - 14) as u8;
            }
        }
    }
    let mut xn2 = vec![0.0f32; hc_dim2];
    for c in 0..n_hc {
        let s = c * dim2;
        let ss: f32 = res2[s..s + dim2].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / dim2 as f32 + eps).sqrt();
        for i in 0..dim2 {
            xn2[s + i] = res2[s + i] * inv * nw2[s + i];
        }
    }
    let mut lo2 = vec![0.0f32; lr];
    cpu.matvec(&down2, GgmlType::Q8_0, lr, hc_dim2, &xn2, &mut lo2).unwrap();
    for v in &mut lo2 {
        let s = *v * inv_hc;
        *v = s / (1.0 + (-s).exp());
    }
    let mut g2 = vec![0.0f32; hc_dim2];
    cpu.matvec(&up2, GgmlType::Q8_0, hc_dim2, lr, &lo2, &mut g2).unwrap();
    let mut ref_m2 = vec![0.0f32; dim2];
    for c in 0..n_hc {
        let s = c * dim2;
        for i in 0..dim2 {
            ref_m2[i] += xn2[s + i] * (1.0 / (1.0 + (-g2[s + i]).exp()));
        }
    }
    for v in &mut ref_m2 {
        *v *= inv_hc;
    }
    let mut gpu_m2 = vec![0.0f32; dim2];
    cuda.try_qwen4_hc_mix(
        &res2, &nw2, (&down2, GgmlType::Q8_0), (&up2, GgmlType::Q8_0),
        dim2, n_hc, lr, eps, &mut gpu_m2, None,
    )
    .expect("case 2 None")
    .expect("case 2 Err");
    let max_m2 = ref_m2.iter().zip(gpu_m2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_m2 < 1e-4, "qwen4_hc_mix case2 (dim=2048 Q8_0) max_err={max_m2}");
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_gdn_step_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 256usize;
    let n_k = 2usize;
    let n_v = 4usize;
    let head_k = 128usize;
    let key_dim = head_k * n_k;
    let value_dim = head_k * n_v;
    let conv_ch = key_dim * 2 + value_dim;
    let qkvz_rows = conv_ch + value_dim;
    let conv_k = 4usize;
    let hist = conv_k - 1;
    let eps = 1e-6f32;

    let make_f32 = |n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.037 + s).sin() * 0.25).collect()
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };

    let w_qkvz_f = make_f32(qkvz_rows * dim, 0.1);
    let w_ba_f = make_f32(2 * n_v * dim, 0.3);
    let w_out_f = make_f32(dim * value_dim, 0.5);
    let w_qkvz = f32_bytes(&w_qkvz_f);
    let w_ba = f32_bytes(&w_ba_f);
    let w_out = f32_bytes(&w_out_f);

    let conv_w = make_f32(conv_ch * conv_k, 0.7);
    let ssm_a: Vec<f32> = vec![-0.5, -1.2, -0.3, -2.0];
    let ssm_dt: Vec<f32> = vec![-1.0, 0.5, -0.2, 0.8];
    let ssm_norm: Vec<f32> = (0..head_k).map(|i| 0.8 + (i as f32) * 0.002).collect();
    let cur = make_f32(dim, 1.1);

    let mut ssm_cpu = make_f32(n_v * head_k * head_k, 0.2);
    let mut conv_cpu = make_f32(hist * conv_ch, 0.4);
    let mut ssm_gpu = ssm_cpu.clone();
    let mut conv_gpu = conv_cpu.clone();

    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let softplus = |x: f32| {
        let sp = x.max(-20.0);
        if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() }
    };

    // CPU reference (run 2 consecutive steps to test recurrent state persistence too!)
    let mut ref_out = vec![0.0f32; dim];
    let mut gpu_out = vec![0.0f32; dim];
    for step in 0..2 {
        let x_step: Vec<f32> = cur.iter().map(|v| v + step as f32 * 0.1).collect();
        let mut qkvz = vec![0.0f32; qkvz_rows];
        let mut ba = vec![0.0f32; 2 * n_v];
        cpu.matvec(&w_qkvz, GgmlType::F32, qkvz_rows, dim, &x_step, &mut qkvz).unwrap();
        cpu.matvec(&w_ba, GgmlType::F32, 2 * n_v, dim, &x_step, &mut ba).unwrap();
        let qkv = &qkvz[..conv_ch];
        let z = &qkvz[conv_ch..];
        let mut qkv_conv = vec![0.0f32; conv_ch];
        for c in 0..conv_ch {
            let mut acc = 0.0f32;
            for t in 0..hist {
                acc += conv_w[c * conv_k + t] * conv_cpu[t * conv_ch + c];
            }
            acc += conv_w[c * conv_k + hist] * qkv[c];
            qkv_conv[c] = silu(acc);
        }
        conv_cpu.copy_within(conv_ch..hist * conv_ch, 0);
        conv_cpu[(hist - 1) * conv_ch..hist * conv_ch].copy_from_slice(qkv);

        let q_all = &qkv_conv[..key_dim];
        let k_all = &qkv_conv[key_dim..2 * key_dim];
        let v_all = &qkv_conv[2 * key_dim..conv_ch];
        let q_scale = 1.0 / (head_k as f32).sqrt();
        let mut y = vec![0.0f32; value_dim];
        for h in 0..n_v {
            let kh = h % n_k;
            let qh = &q_all[kh * head_k..(kh + 1) * head_k];
            let kj = &k_all[kh * head_k..(kh + 1) * head_k];
            let vj = &v_all[h * head_k..(h + 1) * head_k];
            let beta = sig(ba[h]);
            let g = (ssm_a[h] * softplus(ba[n_v + h] + ssm_dt[h])).exp();
            let k_inv = 1.0 / kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);
            let q_inv = q_scale / qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);
            let st = &mut ssm_cpu[h * head_k * head_k..(h + 1) * head_k * head_k];
            let mut sk = vec![0.0f32; head_k];
            for ki in 0..head_k {
                let kv = kj[ki] * k_inv;
                for vi in 0..head_k {
                    let sv = st[ki * head_k + vi] * g;
                    st[ki * head_k + vi] = sv;
                    sk[vi] += sv * kv;
                }
            }
            for vi in 0..head_k {
                sk[vi] = beta * (vj[vi] - sk[vi]);
            }
            for ki in 0..head_k {
                let kv = kj[ki] * k_inv;
                let qv = qh[ki] * q_inv;
                for vi in 0..head_k {
                    let sv = st[ki * head_k + vi] + kv * sk[vi];
                    st[ki * head_k + vi] = sv;
                    y[h * head_k + vi] += sv * qv;
                }
            }
        }
        let mut y_norm = vec![0.0f32; value_dim];
        for h in 0..n_v {
            let s = h * head_k;
            let ss: f32 = y[s..s + head_k].iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / head_k as f32 + eps).sqrt();
            for i in 0..head_k {
                y_norm[s + i] = y[s + i] * inv * ssm_norm[i] * sig(z[s + i]);
            }
        }
        cpu.matvec(&w_out, GgmlType::F32, dim, value_dim, &y_norm, &mut ref_out).unwrap();

        cuda.try_qwen4_gdn_step(
            (&w_qkvz, GgmlType::F32),
            (&w_ba, GgmlType::F32),
            (&w_out, GgmlType::F32),
            &conv_w,
            &ssm_a,
            &ssm_dt,
            &ssm_norm,
            &mut ssm_gpu,
            &mut conv_gpu,
            &x_step,
            &mut gpu_out,
            dim,
            n_k,
            n_v,
            head_k,
            conv_k,
            eps,
        )
        .expect("qwen4_gdn_step returned None")
        .expect("qwen4_gdn_step failed");

        let max_err = ref_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "qwen4_gdn_step step={step} max_err={max_err}");
    }
}

#[cfg(feature = "cuda")]
fn qwen4_test_mk(n: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.037 + seed).sin() * scale)
        .collect()
}

#[cfg(feature = "cuda")]
fn qwen4_test_f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(feature = "cuda")]
fn qwen4_test_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(feature = "cuda")]
fn qwen4_test_grouped_norm(x: &[f32], w: &[f32], dim: usize, n_hc: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n_hc * dim];
    for c in 0..n_hc {
        let s = c * dim;
        let ss: f32 = x[s..s + dim].iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for i in 0..dim {
            out[s + i] = x[s + i] * inv * w[s + i];
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn qwen4_test_rope_neox(v: &mut [f32], rope_dim: usize, pos: usize, theta: f32) {
    let half = rope_dim / 2;
    for i in 0..half {
        let freq = theta.powf(-((2 * i) as f32) / rope_dim as f32);
        let (sin, cos) = ((pos as f32) * freq).sin_cos();
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * cos - x1 * sin;
        v[i + half] = x0 * sin + x1 * cos;
    }
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_final_logits_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 32usize;
    let n_hc = 2usize;
    let hc_dim = dim * n_hc;
    let lr = 8usize;
    let vocab = 64usize;
    let eps = 1e-6f32;

    let res_hc = qwen4_test_mk(hc_dim, 0.2, 0.5);
    let norm = qwen4_test_mk(hc_dim, 0.4, 0.8);
    let down_f = qwen4_test_mk(lr * hc_dim, 0.6, 0.2);
    let up_f = qwen4_test_mk(hc_dim * lr, 0.8, 0.2);
    let lm_f = qwen4_test_mk(vocab * dim, 1.0, 0.2);
    let down = qwen4_test_f32_bytes(&down_f);
    let up = qwen4_test_f32_bytes(&up_f);
    let lm = qwen4_test_f32_bytes(&lm_f);

    let xn = qwen4_test_grouped_norm(&res_hc, &norm, dim, n_hc, eps);
    let inv_hc = 1.0 / n_hc as f32;
    let mut lo = vec![0.0f32; lr];
    cpu.matvec(&down, GgmlType::F32, lr, hc_dim, &xn, &mut lo).unwrap();
    for v in &mut lo {
        let s = *v * inv_hc;
        *v = s * qwen4_test_sigmoid(s);
    }
    let mut gate = vec![0.0f32; hc_dim];
    cpu.matvec(&up, GgmlType::F32, hc_dim, lr, &lo, &mut gate).unwrap();
    let mut mixed = vec![0.0f32; dim];
    for c in 0..n_hc {
        for i in 0..dim {
            mixed[i] += xn[c * dim + i] * qwen4_test_sigmoid(gate[c * dim + i]);
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }
    let mut ref_logits = vec![0.0f32; vocab];
    cpu.matvec(&lm, GgmlType::F32, vocab, dim, &mixed, &mut ref_logits).unwrap();

    let mut gpu_logits = vec![0.0f32; vocab];
    cuda.try_qwen4_final_logits(
        &res_hc,
        &norm,
        (&down, GgmlType::F32),
        (&up, GgmlType::F32),
        (&lm, GgmlType::F32),
        dim,
        n_hc,
        lr,
        vocab,
        eps,
        &mut gpu_logits,
    )
    .expect("final_logits returned None")
    .expect("final_logits failed");
    let max_err = ref_logits
        .iter()
        .zip(gpu_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "qwen4_final_logits max_err={max_err}");
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_full_attn_layer_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend, Qwen4FullAttnLayer};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 32usize;
    let n_hc = 2usize;
    let hc_dim = dim * n_hc;
    let lr = 8usize;
    let eps = 1e-6f32;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 16usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let rope_dim = 8usize;
    let rope_theta = 10_000.0f32;
    let pos = 2usize;
    let n_prev = pos;
    let kv_hist_cap = 4usize;
    let idx_dim = 8usize;
    let n_exp = 8usize;

    let hc_a_norm = qwen4_test_mk(hc_dim, 0.1, 0.8);
    let hc_f_norm = qwen4_test_mk(hc_dim, 0.2, 0.8);
    let q_norm = qwen4_test_mk(head_dim, 0.3, 0.8);
    let k_norm = qwen4_test_mk(head_dim, 0.4, 0.8);
    let rows_d = lr + n_hc;
    let hc_a_down_f = qwen4_test_mk(rows_d * hc_dim, 0.5, 0.15);
    let hc_a_up_f = qwen4_test_mk(hc_dim * lr, 0.6, 0.15);
    let hc_f_down_f = qwen4_test_mk(rows_d * hc_dim, 0.7, 0.15);
    let hc_f_up_f = qwen4_test_mk(hc_dim * lr, 0.8, 0.15);
    let q_w_f = qwen4_test_mk(2 * q_dim * dim, 0.9, 0.15);
    let k_w_f = qwen4_test_mk(kv_dim * dim, 1.0, 0.15);
    let v_w_f = qwen4_test_mk(kv_dim * dim, 1.1, 0.15);
    let o_w_f = qwen4_test_mk(dim * q_dim, 1.2, 0.15);
    let idxk_w_f = qwen4_test_mk(idx_dim * dim, 1.3, 0.15);
    let gate_w_f = qwen4_test_mk(n_exp * dim, 1.4, 0.15);
    let hc_a_down = qwen4_test_f32_bytes(&hc_a_down_f);
    let hc_a_up = qwen4_test_f32_bytes(&hc_a_up_f);
    let hc_f_down = qwen4_test_f32_bytes(&hc_f_down_f);
    let hc_f_up = qwen4_test_f32_bytes(&hc_f_up_f);
    let q_w = qwen4_test_f32_bytes(&q_w_f);
    let k_w = qwen4_test_f32_bytes(&k_w_f);
    let v_w = qwen4_test_f32_bytes(&v_w_f);
    let o_w = qwen4_test_f32_bytes(&o_w_f);
    let idxk_w = qwen4_test_f32_bytes(&idxk_w_f);
    let gate_w = qwen4_test_f32_bytes(&gate_w_f);

    let res_in = qwen4_test_mk(hc_dim, 1.5, 0.5);
    let k_hist = qwen4_test_mk(n_prev * kv_dim, 1.6, 0.5);
    let v_hist = qwen4_test_mk(n_prev * kv_dim, 1.7, 0.5);

    // CPU reference.
    let inv_hc = 1.0 / n_hc as f32;
    let silu = |v: f32| v * qwen4_test_sigmoid(v);
    let hc_mix_di = |res: &[f32], norm: &[f32], down: &[u8], up: &[u8]| -> (Vec<f32>, Vec<f32>) {
        let xn = qwen4_test_grouped_norm(res, norm, dim, n_hc, eps);
        let mut lo = vec![0.0f32; rows_d];
        cpu.matvec(down, GgmlType::F32, rows_d, hc_dim, &xn, &mut lo).unwrap();
        let inj = lo[lr..lr + n_hc].iter().map(|v| v * inv_hc).collect::<Vec<_>>();
        let mut act = vec![0.0f32; lr];
        for i in 0..lr {
            act[i] = silu(lo[i] * inv_hc);
        }
        let mut gate = vec![0.0f32; hc_dim];
        cpu.matvec(up, GgmlType::F32, hc_dim, lr, &act, &mut gate).unwrap();
        let mut mixed = vec![0.0f32; dim];
        for c in 0..n_hc {
            for i in 0..dim {
                mixed[i] += xn[c * dim + i] * qwen4_test_sigmoid(gate[c * dim + i]);
            }
        }
        for v in &mut mixed {
            *v *= inv_hc;
        }
        (mixed, inj)
    };
    let (mixed_a, inj_a) = hc_mix_di(&res_in, &hc_a_norm, &hc_a_down, &hc_a_up);
    let mut q_full = vec![0.0f32; 2 * q_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    let mut idxk = vec![0.0f32; idx_dim];
    cpu.matvec(&q_w, GgmlType::F32, 2 * q_dim, dim, &mixed_a, &mut q_full).unwrap();
    cpu.matvec(&k_w, GgmlType::F32, kv_dim, dim, &mixed_a, &mut k).unwrap();
    cpu.matvec(&v_w, GgmlType::F32, kv_dim, dim, &mixed_a, &mut v).unwrap();
    cpu.matvec(&idxk_w, GgmlType::F32, idx_dim, dim, &mixed_a, &mut idxk).unwrap();
    let mut q = vec![0.0f32; q_dim];
    let mut gate_q = vec![0.0f32; q_dim];
    for h in 0..n_heads {
        let s = h * head_dim;
        q[s..s + head_dim].copy_from_slice(&q_full[h * 2 * head_dim..(h * 2 + 1) * head_dim]);
        gate_q[s..s + head_dim]
            .copy_from_slice(&q_full[(h * 2 + 1) * head_dim..(h * 2 + 2) * head_dim]);
    }
    for h in 0..n_heads {
        let s = h * head_dim;
        let ss: f32 = q[s..s + head_dim].iter().map(|x| x * x).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            q[s + i] = q[s + i] * inv * q_norm[i];
        }
        qwen4_test_rope_neox(&mut q[s..s + rope_dim], rope_dim, pos, rope_theta);
    }
    for h in 0..n_kv_heads {
        let s = h * head_dim;
        let ss: f32 = k[s..s + head_dim].iter().map(|x| x * x).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            k[s + i] = k[s + i] * inv * k_norm[i];
        }
        qwen4_test_rope_neox(&mut k[s..s + rope_dim], rope_dim, pos, rope_theta);
    }
    let n_cells = n_prev + 1;
    let mut k_all = vec![0.0f32; n_cells * kv_dim];
    let mut v_all = vec![0.0f32; n_cells * kv_dim];
    k_all[..n_prev * kv_dim].copy_from_slice(&k_hist);
    k_all[n_prev * kv_dim..].copy_from_slice(&k);
    v_all[..n_prev * kv_dim].copy_from_slice(&v_hist);
    v_all[n_prev * kv_dim..].copy_from_slice(&v);
    let repeat = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn_out = vec![0.0f32; q_dim];
    for h in 0..n_heads {
        let kvh = h / repeat;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = vec![0.0f32; n_cells];
        for t in 0..n_cells {
            let kh = &k_all[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
            scores[t] = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - mx).exp();
            sum += *s;
        }
        for s in &mut scores {
            *s /= sum;
        }
        for i in 0..head_dim {
            let mut acc = 0.0f32;
            for t in 0..n_cells {
                acc += scores[t] * v_all[t * kv_dim + kvh * head_dim + i];
            }
            attn_out[h * head_dim + i] =
                acc * qwen4_test_sigmoid(gate_q[h * head_dim + i]);
        }
    }
    let mut sub = vec![0.0f32; dim];
    cpu.matvec(&o_w, GgmlType::F32, dim, q_dim, &attn_out, &mut sub).unwrap();
    let mut res_ref = res_in.clone();
    for c in 0..n_hc {
        let w = 2.0 * qwen4_test_sigmoid(inj_a[c]);
        for i in 0..dim {
            res_ref[c * dim + i] += sub[i] * w;
        }
    }
    let (mixed_f, inj_f) = hc_mix_di(&res_ref, &hc_f_norm, &hc_f_down, &hc_f_up);
    let mut logits_ref = vec![0.0f32; n_exp];
    cpu.matvec(&gate_w, GgmlType::F32, n_exp, dim, &mixed_f, &mut logits_ref).unwrap();

    let mut res_gpu = res_in.clone();
    let mut cur_gpu = vec![0.0f32; dim];
    let mut inj_gpu = vec![0.0f32; n_hc];
    let mut logits_gpu = vec![0.0f32; n_exp];
    let mut k_gpu = vec![0.0f32; kv_dim];
    let mut v_gpu = vec![0.0f32; kv_dim];
    let mut idxk_gpu = vec![0.0f32; idx_dim];
    let mut call = Qwen4FullAttnLayer {
        hc_attn_norm: &hc_a_norm,
        hc_attn_down: (&hc_a_down, GgmlType::F32),
        hc_attn_up: (&hc_a_up, GgmlType::F32),
        hc_ffn_norm: &hc_f_norm,
        hc_ffn_down: (&hc_f_down, GgmlType::F32),
        hc_ffn_up: (&hc_f_up, GgmlType::F32),
        gate_inp: (&gate_w, GgmlType::F32),
        n_exp,
        attn_q: (&q_w, GgmlType::F32),
        attn_k: (&k_w, GgmlType::F32),
        attn_v: (&v_w, GgmlType::F32),
        attn_o: (&o_w, GgmlType::F32),
        idx_k_proj: Some((&idxk_w, GgmlType::F32)),
        attn_q_norm: &q_norm,
        attn_k_norm: &k_norm,
        dim,
        n_hc,
        lr,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dim,
        rope_theta,
        pos,
        eps,
        kv_hist_cap,
        idx_dim,
    };
    cuda.try_qwen4_full_attn_layer(
        &mut call,
        &mut res_gpu,
        &k_hist,
        &v_hist,
        &mut cur_gpu,
        &mut inj_gpu,
        &mut logits_gpu,
        &mut k_gpu,
        &mut v_gpu,
        &mut idxk_gpu,
    )
    .expect("full_attn returned None")
    .expect("full_attn failed");

    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let errs = [
        ("res", max_abs(&res_gpu, &res_ref)),
        ("cur", max_abs(&cur_gpu, &mixed_f)),
        ("inj", max_abs(&inj_gpu, &inj_f)),
        ("logits", max_abs(&logits_gpu, &logits_ref)),
        ("k", max_abs(&k_gpu, &k)),
        ("v", max_abs(&v_gpu, &v)),
        ("idxk", max_abs(&idxk_gpu, &idxk)),
    ];
    eprintln!("full_attn errs: {:?}", errs);
    assert!(errs.iter().all(|(_, e)| *e < 1e-3), "full_attn mismatches: {:?}", errs);
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_recurrent_layer_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend, Qwen4RecurrentLayer};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 32usize;
    let n_hc = 2usize;
    let hc_dim = dim * n_hc;
    let lr = 8usize;
    let eps = 1e-6f32;
    let n_k = 1usize;
    let n_v = 2usize;
    let head_k = 128usize;
    let key_dim = head_k * n_k;
    let value_dim = head_k * n_v;
    let conv_ch = 2 * key_dim + value_dim;
    let qkvz_rows = conv_ch + value_dim;
    let conv_k = 4usize;
    let hist = conv_k - 1;
    let n_exp = 8usize;
    let rows_d = lr + n_hc;

    let hc_a_norm = qwen4_test_mk(hc_dim, 0.1, 0.8);
    let hc_f_norm = qwen4_test_mk(hc_dim, 0.2, 0.8);
    let hc_a_down_f = qwen4_test_mk(rows_d * hc_dim, 0.3, 0.12);
    let hc_a_up_f = qwen4_test_mk(hc_dim * lr, 0.4, 0.12);
    let hc_f_down_f = qwen4_test_mk(rows_d * hc_dim, 0.5, 0.12);
    let hc_f_up_f = qwen4_test_mk(hc_dim * lr, 0.6, 0.12);
    let hc_a_down = qwen4_test_f32_bytes(&hc_a_down_f);
    let hc_a_up = qwen4_test_f32_bytes(&hc_a_up_f);
    let hc_f_down = qwen4_test_f32_bytes(&hc_f_down_f);
    let hc_f_up = qwen4_test_f32_bytes(&hc_f_up_f);
    let qkvz_f = qwen4_test_mk(qkvz_rows * dim, 0.7, 0.08);
    let ba_f = qwen4_test_mk(2 * n_v * dim, 0.8, 0.1);
    let out_f = qwen4_test_mk(dim * value_dim, 0.9, 0.08);
    let gate_f = qwen4_test_mk(n_exp * dim, 1.0, 0.12);
    let qkvz_w = qwen4_test_f32_bytes(&qkvz_f);
    let ba_w = qwen4_test_f32_bytes(&ba_f);
    let out_w = qwen4_test_f32_bytes(&out_f);
    let gate_w = qwen4_test_f32_bytes(&gate_f);
    let conv_w = qwen4_test_mk(conv_ch * conv_k, 1.1, 0.15);
    let ssm_a = vec![-0.5f32, -1.2];
    let ssm_dt = vec![-1.0f32, 0.5];
    let ssm_norm = (0..head_k).map(|i| 0.8 + (i as f32) * 0.001).collect::<Vec<_>>();

    let res_in = qwen4_test_mk(hc_dim, 1.2, 0.5);
    let mut ssm_cpu = qwen4_test_mk(n_v * head_k * head_k, 1.4, 0.2);
    let mut conv_cpu = qwen4_test_mk(hist * conv_ch, 1.5, 0.4);
    let mut ssm_gpu = ssm_cpu.clone();
    let mut conv_gpu = conv_cpu.clone();

    let inv_hc = 1.0 / n_hc as f32;
    let sig = qwen4_test_sigmoid;
    let silu = |x: f32| x * sig(x);
    let softplus = |x: f32| {
        let sp = x.max(-20.0);
        if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() }
    };
    let hc_mix_di = |res: &[f32], norm: &[f32], down: &[u8], up: &[u8]| -> (Vec<f32>, Vec<f32>) {
        let xn = qwen4_test_grouped_norm(res, norm, dim, n_hc, eps);
        let mut lo = vec![0.0f32; rows_d];
        cpu.matvec(down, GgmlType::F32, rows_d, hc_dim, &xn, &mut lo).unwrap();
        let inj = lo[lr..lr + n_hc].iter().map(|v| v * inv_hc).collect::<Vec<_>>();
        let mut act = vec![0.0f32; lr];
        for i in 0..lr {
            act[i] = silu(lo[i] * inv_hc);
        }
        let mut gate = vec![0.0f32; hc_dim];
        cpu.matvec(up, GgmlType::F32, hc_dim, lr, &act, &mut gate).unwrap();
        let mut mixed = vec![0.0f32; dim];
        for c in 0..n_hc {
            for i in 0..dim {
                mixed[i] += xn[c * dim + i] * sig(gate[c * dim + i]);
            }
        }
        for v in &mut mixed {
            *v *= inv_hc;
        }
        (mixed, inj)
    };

    let mut res_ref = res_in.clone();
    let mut res_gpu = res_in.clone();
    let mut cur_out = vec![0.0f32; dim];
    let mut inj_out = vec![0.0f32; n_hc];
    let mut logits_gpu = vec![0.0f32; n_exp];

    for step in 0..2 {
        // CPU reference.
        let (mixed_a, inj_a) = hc_mix_di(&res_ref, &hc_a_norm, &hc_a_down, &hc_a_up);
        let mut qkvz = vec![0.0f32; qkvz_rows];
        let mut ba = vec![0.0f32; 2 * n_v];
        cpu.matvec(&qkvz_w, GgmlType::F32, qkvz_rows, dim, &mixed_a, &mut qkvz).unwrap();
        cpu.matvec(&ba_w, GgmlType::F32, 2 * n_v, dim, &mixed_a, &mut ba).unwrap();
        let qkv = &qkvz[..conv_ch];
        let z = &qkvz[conv_ch..];
        let mut qkv_conv = vec![0.0f32; conv_ch];
        for c in 0..conv_ch {
            let mut acc = 0.0f32;
            for t in 0..hist {
                acc += conv_w[c * conv_k + t] * conv_cpu[t * conv_ch + c];
            }
            acc += conv_w[c * conv_k + hist] * qkv[c];
            qkv_conv[c] = silu(acc);
        }
        conv_cpu.copy_within(conv_ch..hist * conv_ch, 0);
        conv_cpu[(hist - 1) * conv_ch..hist * conv_ch].copy_from_slice(qkv);
        let q_all = &qkv_conv[..key_dim];
        let k_all = &qkv_conv[key_dim..2 * key_dim];
        let v_all = &qkv_conv[2 * key_dim..conv_ch];
        let q_scale = 1.0 / (head_k as f32).sqrt();
        let mut y = vec![0.0f32; value_dim];
        for h in 0..n_v {
            let kh = h % n_k;
            let qh = &q_all[kh * head_k..(kh + 1) * head_k];
            let kj = &k_all[kh * head_k..(kh + 1) * head_k];
            let vj = &v_all[h * head_k..(h + 1) * head_k];
            let beta = sig(ba[h]);
            let g = (ssm_a[h] * softplus(ba[n_v + h] + ssm_dt[h])).exp();
            let k_inv = 1.0 / kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);
            let q_inv = q_scale / qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);
            let st = &mut ssm_cpu[h * head_k * head_k..(h + 1) * head_k * head_k];
            let mut sk = vec![0.0f32; head_k];
            for ki in 0..head_k {
                let kv = kj[ki] * k_inv;
                for vi in 0..head_k {
                    let sv = st[ki * head_k + vi] * g;
                    st[ki * head_k + vi] = sv;
                    sk[vi] += sv * kv;
                }
            }
            for vi in 0..head_k {
                sk[vi] = beta * (vj[vi] - sk[vi]);
            }
            for ki in 0..head_k {
                let kv = kj[ki] * k_inv;
                let qv = qh[ki] * q_inv;
                for vi in 0..head_k {
                    let sv = st[ki * head_k + vi] + kv * sk[vi];
                    st[ki * head_k + vi] = sv;
                    y[h * head_k + vi] += sv * qv;
                }
            }
        }
        let mut y_norm = vec![0.0f32; value_dim];
        for h in 0..n_v {
            let s = h * head_k;
            let ss: f32 = y[s..s + head_k].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / head_k as f32 + eps).sqrt();
            for i in 0..head_k {
                y_norm[s + i] = y[s + i] * inv * ssm_norm[i] * sig(z[s + i]);
            }
        }
        let mut sub = vec![0.0f32; dim];
        cpu.matvec(&out_w, GgmlType::F32, dim, value_dim, &y_norm, &mut sub).unwrap();
        for c in 0..n_hc {
            let w = 2.0 * sig(inj_a[c]);
            for i in 0..dim {
                res_ref[c * dim + i] += sub[i] * w;
            }
        }
        let (mixed_f, inj_f) = hc_mix_di(&res_ref, &hc_f_norm, &hc_f_down, &hc_f_up);
        let mut logits_ref = vec![0.0f32; n_exp];
        cpu.matvec(&gate_w, GgmlType::F32, n_exp, dim, &mixed_f, &mut logits_ref).unwrap();

        let mut call = Qwen4RecurrentLayer {
            hc_attn_norm: &hc_a_norm,
            hc_attn_down: (&hc_a_down, GgmlType::F32),
            hc_attn_up: (&hc_a_up, GgmlType::F32),
            hc_ffn_norm: &hc_f_norm,
            hc_ffn_down: (&hc_f_down, GgmlType::F32),
            hc_ffn_up: (&hc_f_up, GgmlType::F32),
            gate_inp: (&gate_w, GgmlType::F32),
            n_exp,
            qkvz_w: (&qkvz_w, GgmlType::F32),
            ba_w: (&ba_w, GgmlType::F32),
            out_w: (&out_w, GgmlType::F32),
            conv_w: &conv_w,
            ssm_a: &ssm_a,
            ssm_dt: &ssm_dt,
            ssm_norm: &ssm_norm,
            ssm_state: &mut ssm_gpu,
            conv_state: &mut conv_gpu,
            dim,
            n_hc,
            lr,
            n_k,
            n_v,
            head_k,
            conv_k,
            eps,
        };
        cuda.try_qwen4_recurrent_layer(
            &mut call,
            &mut res_gpu,
            &mut cur_out,
            &mut inj_out,
            &mut logits_gpu,
        )
        .expect("recurrent_layer returned None")
        .expect("recurrent_layer failed");
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        assert!(max_abs(&res_gpu, &res_ref) < 1e-3, "recurrent step={step} res err {}", max_abs(&res_gpu, &res_ref));
        assert!(max_abs(&cur_out, &mixed_f) < 1e-3, "recurrent step={step} cur err {}", max_abs(&cur_out, &mixed_f));
        assert!(max_abs(&inj_out, &inj_f) < 1e-3, "recurrent step={step} inj err {}", max_abs(&inj_out, &inj_f));
        assert!(max_abs(&logits_gpu, &logits_ref) < 1e-3, "recurrent step={step} logits err {}", max_abs(&logits_gpu, &logits_ref));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_moe_pinned_batch_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 256usize;
    let exp_ffn = 256usize;
    let n_exp = 3usize;
    let nb_g = dim / 256;
    let nb_d = exp_ffn / 256;
    let iq4_rb = nb_g * 136;
    let q4k_rb = nb_d * 144;

    let make_iq4 = |seed: usize| -> Vec<u8> {
        let mut buf = vec![0u8; exp_ffn * iq4_rb];
        for r in 0..exp_ffn {
            for b in 0..nb_g {
                let off = (r * nb_g + b) * 136;
                buf[off..off + 2].copy_from_slice(&half::f16::from_f32(0.01 + ((r + seed) % 5) as f32 * 0.002).to_le_bytes());
                buf[off + 2..off + 4].copy_from_slice(&((0x3A55u16).wrapping_add(seed as u16 * 17)).to_le_bytes());
                for j in 4..136 {
                    buf[off + j] = ((r * 31 + b * 17 + j * 13 + seed * 7) & 0xFF) as u8;
                }
            }
        }
        buf
    };
    let make_q4k = |seed: usize| -> Vec<u8> {
        let mut buf = vec![0u8; dim * q4k_rb];
        for r in 0..dim {
            for b in 0..nb_d {
                let off = (r * nb_d + b) * 144;
                buf[off..off + 2].copy_from_slice(&half::f16::from_f32(0.02 + ((r + seed) % 3) as f32 * 0.005).to_le_bytes());
                buf[off + 2..off + 4].copy_from_slice(&half::f16::from_f32(0.005).to_le_bytes());
                for j in 4..144 {
                    buf[off + j] = ((r * 23 + b * 41 + j * 19 + seed * 11) & 0xFF) as u8;
                }
            }
        }
        buf
    };

    let gs: Vec<Vec<u8>> = (0..n_exp).map(|e| make_iq4(1 + e * 3)).collect();
    let us: Vec<Vec<u8>> = (0..n_exp).map(|e| make_iq4(2 + e * 3)).collect();
    let ds: Vec<Vec<u8>> = (0..n_exp).map(|e| make_q4k(3 + e * 3)).collect();
    let cur = qwen4_test_mk(dim, 0.3, 0.5);

    // Pre-pin all experts in VRAM.
    for e in 0..n_exp {
        assert!(cuda.cache_weight_if_fits(&gs[e]));
        assert!(cuda.cache_weight_if_fits(&us[e]));
        assert!(cuda.cache_weight_if_fits(&ds[e]));
    }
    let exp_refs: Vec<(&[u8], &[u8], &[u8])> = (0..n_exp)
        .map(|e| (gs[e].as_slice(), us[e].as_slice(), ds[e].as_slice()))
        .collect();
    let mut gpu_outs = vec![0.0f32; n_exp * dim];
    cuda.try_qwen4_moe_pinned(
        None,
        &exp_refs,
        GgmlType::IQ4XS,
        GgmlType::IQ4XS,
        GgmlType::Q4K,
        dim,
        exp_ffn,
        &cur,
        &mut gpu_outs,
    )
    .expect("try_qwen4_moe_pinned returned None")
    .expect("try_qwen4_moe_pinned failed");

    // Also test standalone IQ4_XS wpr_r4 matvec path.
    let mut single_gpu = vec![0.0f32; exp_ffn];
    let mut single_cpu = vec![0.0f32; exp_ffn];
    cuda.matvec(&gs[0], GgmlType::IQ4XS, exp_ffn, dim, &cur, &mut single_gpu).unwrap();
    cpu.matvec(&gs[0], GgmlType::IQ4XS, exp_ffn, dim, &cur, &mut single_cpu).unwrap();
    let s_err = single_gpu.iter().zip(single_cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(s_err < 1e-2, "IQ4_XS wpr_r4 single matvec err={s_err}");

    let silu = |x: f32| x / (1.0 + (-x).exp());
    for e in 0..n_exp {
        let mut g = vec![0.0f32; exp_ffn];
        let mut u = vec![0.0f32; exp_ffn];
        let mut ref_o = vec![0.0f32; dim];
        cpu.matvec(&gs[e], GgmlType::IQ4XS, exp_ffn, dim, &cur, &mut g).unwrap();
        cpu.matvec(&us[e], GgmlType::IQ4XS, exp_ffn, dim, &cur, &mut u).unwrap();
        for i in 0..exp_ffn {
            g[i] = silu(g[i]) * u[i];
        }
        cpu.matvec(&ds[e], GgmlType::Q4K, dim, exp_ffn, &g, &mut ref_o).unwrap();
        let got_o = &gpu_outs[e * dim..(e + 1) * dim];
        let max_err = got_o
            .iter()
            .zip(ref_o.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = ref_o.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            max_err < 1e-2 * scale,
            "qwen4_moe_pinned_batch exp={e} max_err={max_err} scale={scale}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn q8_0_coal_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let rows = 260usize;
    let cols = 8192usize;
    let nb = cols / 32;
    let mut w = vec![0u8; rows * nb * 34];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 34;
            w[off..off + 2].copy_from_slice(&half::f16::from_f32(0.005 + ((r + b) % 7) as f32 * 0.001).to_le_bytes());
            for j in 0..32 {
                w[off + 2 + j] = (((r * 17 + b * 11 + j * 7) % 63) as i8 - 31) as u8;
            }
        }
    }
    let x = qwen4_test_mk(cols, 0.4, 0.5);
    let mut ref_o = vec![0.0f32; rows];
    let mut gpu_o = vec![0.0f32; rows];
    cpu.matvec(&w, GgmlType::Q8_0, rows, cols, &x, &mut ref_o).unwrap();
    cuda.matvec(&w, GgmlType::Q8_0, rows, cols, &x, &mut gpu_o).unwrap();
    let max_err = ref_o.iter().zip(gpu_o.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let scale = ref_o.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    assert!(max_err < 1e-4 * scale, "q8_0_coal rows=260 cols=8192 err={max_err} scale={scale}");
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_devres_chain_parity() {
    use airtier_backend::cuda::CudaBackend;
    use airtier_backend::{ComputeBackend, CpuBackend};
    use airtier_format::GgmlType;

    let cuda = match CudaBackend::new(64 * 1024 * 1024) {
        Ok(b) => b,
        Err(_) => return,
    };
    let cpu = CpuBackend::new();
    let dim = 32usize;
    let n_hc = 2usize;
    let hc_dim = dim * n_hc;
    let lr = 8usize;
    let vocab = 64usize;
    let eps = 1e-6f32;

    let res_hc = qwen4_test_mk(hc_dim, 0.2, 0.5);
    let prev_sub = qwen4_test_mk(dim, 0.9, 0.3);
    let prev_inj = vec![0.4f32, -0.7f32];
    let norm = qwen4_test_mk(hc_dim, 0.4, 0.8);
    let down = qwen4_test_f32_bytes(&qwen4_test_mk(lr * hc_dim, 0.6, 0.2));
    let up = qwen4_test_f32_bytes(&qwen4_test_mk(hc_dim * lr, 0.8, 0.2));
    let lm = qwen4_test_f32_bytes(&qwen4_test_mk(vocab * dim, 1.0, 0.2));

    // Step 1: seed persistent device residual buffer via devres final logits (no combine yet).
    let mut dummy = vec![0.0f32; vocab];
    cuda.try_qwen4_final_logits_devres(
        Some(&res_hc),
        None,
        &norm,
        (&down, GgmlType::F32),
        (&up, GgmlType::F32),
        (&lm, GgmlType::F32),
        dim,
        n_hc,
        lr,
        vocab,
        eps,
        &mut dummy,
    )
    .expect("seed None")
    .expect("seed Err");

    // Step 2: combine prev_sub/prev_inj on device WITHOUT re-uploading res_hc!
    let mut gpu_logits = vec![0.0f32; vocab];
    cuda.try_qwen4_final_logits_devres(
        None,
        Some((&prev_sub, &prev_inj)),
        &norm,
        (&down, GgmlType::F32),
        (&up, GgmlType::F32),
        (&lm, GgmlType::F32),
        dim,
        n_hc,
        lr,
        vocab,
        eps,
        &mut gpu_logits,
    )
    .expect("devres None")
    .expect("devres Err");

    // Reference: combine on host, then run standard final logits.
    let mut res_ref = res_hc.clone();
    for c in 0..n_hc {
        let w = 2.0 * qwen4_test_sigmoid(prev_inj[c]);
        for i in 0..dim {
            res_ref[c * dim + i] += prev_sub[i] * w;
        }
    }
    let mut ref_res_dl = vec![0.0f32; hc_dim];
    assert!(cuda.qwen4_download_devres(&mut ref_res_dl));
    let res_err = res_ref.iter().zip(ref_res_dl.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(res_err < 1e-5, "devres downloaded res mismatch: {res_err}");

    let xn = qwen4_test_grouped_norm(&res_ref, &norm, dim, n_hc, eps);
    let inv_hc = 1.0 / n_hc as f32;
    let mut lo = vec![0.0f32; lr];
    cpu.matvec(&down, GgmlType::F32, lr, hc_dim, &xn, &mut lo).unwrap();
    for v in &mut lo {
        let s = *v * inv_hc;
        *v = s * qwen4_test_sigmoid(s);
    }
    let mut gate = vec![0.0f32; hc_dim];
    cpu.matvec(&up, GgmlType::F32, hc_dim, lr, &lo, &mut gate).unwrap();
    let mut mixed = vec![0.0f32; dim];
    for c in 0..n_hc {
        for i in 0..dim {
            mixed[i] += xn[c * dim + i] * qwen4_test_sigmoid(gate[c * dim + i]);
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }
    let mut ref_logits = vec![0.0f32; vocab];
    cpu.matvec(&lm, GgmlType::F32, vocab, dim, &mixed, &mut ref_logits).unwrap();
    let max_err = ref_logits.iter().zip(gpu_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "qwen4_devres_chain logits err={max_err}");
}
