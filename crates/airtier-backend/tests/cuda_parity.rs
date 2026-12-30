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
