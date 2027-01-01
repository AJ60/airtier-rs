//! Standalone Qwen4 CPU-expert bandwidth probe: replicates the engine's chunked
//! `matvec_q8k_serial` pattern against the real IQ4_XS GGUF. Persistent workers,
//! barrier-synchronized rounds, so thread spawn costs don't pollute timings.

use airtier_backend::iq_quants::{self, Q8KRow};
use airtier_backend::matvec_q8k_serial;
use airtier_format::{GgmlType, MultipartGguf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

const MODEL: &str = r"D:\Models\unslowth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";

#[test]
fn qwen4_expert_bw_probe() {
    let gguf = match MultipartGguf::open_auto_split(MODEL) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: model not found ({e})");
            return;
        }
    };
    let (g_name, u_name, d_name) = (
        "blk.5.ffn_gate_exps.weight",
        "blk.5.ffn_up_exps.weight",
        "blk.5.ffn_down_exps.weight",
    );
    let (gi, _ui, di) = match (
        gguf.tensor_info(g_name),
        gguf.tensor_info(u_name),
        gguf.tensor_info(d_name),
    ) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => {
            eprintln!("SKIP: expert tensors not found");
            return;
        }
    };
    eprintln!(
        "gate dims={:?} ty={:?} bytes={}",
        gi.dims, gi.ggml_type, gi.byte_len
    );
    // GGUF ne order: dims[0] = cols (fastest), dims[1] = rows.
    let ffn = gi.dims[1] as usize; // gate rows per expert
    let dim = gi.dims[0] as usize; // gate cols = model dim
    let rb_gate = (dim / 256) * 136;
    let rb_down = (ffn / 256) * 136;
    assert_eq!(di.dims[0] as usize, ffn);
    assert_eq!(di.dims[1] as usize, dim);

    let mut x = vec![0.0f32; dim];
    let mut s: u64 = 0x12345678;
    for v in &mut x {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = ((s >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0;
    }
    let mut y = Q8KRow::with_capacity_cols(dim);
    iq_quants::quantize_row_q8_k_into(&x, &mut y);
    let y = &y;
    let x = &x;

    // ---- 1) Single-thread gate (ffn x dim), mmap bytes ----
    {
        let w = gguf.tensor_bytes(g_name).unwrap();
        let mut out = vec![0.0f32; ffn];
        matvec_q8k_serial(&w[..ffn * rb_gate], GgmlType::IQ4XS, ffn, dim, x, y, &mut out).unwrap();
        let mut best = f64::MAX;
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            matvec_q8k_serial(&w[..ffn * rb_gate], GgmlType::IQ4XS, ffn, dim, x, y, &mut out).unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        eprintln!(
            "1T mmap gate {ffn}x{dim}: {:.2} us  {:.2} GB/s",
            best * 1e6,
            (ffn * rb_gate) as f64 / best / 1e9
        );
    }

    // ---- 2) Engine-like: N experts' gate+up+down with 4 chunks per phase, 16 persistent threads ----
    let gate_all: Arc<[u8]> = gguf.tensor_bytes(g_name).unwrap().to_vec().into();
    let up_all: Arc<[u8]> = gguf.tensor_bytes(u_name).unwrap().to_vec().into();
    let down_all: Arc<[u8]> = gguf.tensor_bytes(d_name).unwrap().to_vec().into();

    for n_act in [4usize, 6, 8] {
        let gs = ffn * rb_gate; // bytes per expert (gate or up)
        let ds = dim * rb_down; // bytes per expert (down)
        let gu_chunk = (ffn / 4).max(64);
        let gu_chunks = (ffn + gu_chunk - 1) / gu_chunk;
        let dn_chunk = (dim / 4).max(128);
        let dn_chunks = (dim + dn_chunk - 1) / dn_chunk;
        let gu_tasks = n_act * gu_chunks;
        let dn_tasks = n_act * dn_chunks;

        // Disjoint per-task writes into one shared buffer (as the engine does via raw pointers).
        let inter_buf = vec![0.0f32; n_act * ffn];
        let inter_ptr = inter_buf.as_ptr() as usize;
        // Pre-quantized q8 for the down pass (bandwidth probe only; reuses gate activation).
        let mut qrow = Q8KRow::with_capacity_cols(ffn);
        let xffn: Vec<f32> = (0..ffn).map(|i| x[i % dim]).collect();
        iq_quants::quantize_row_q8_k_into(&xffn, &mut qrow);
        let qrow_ref = &qrow;

        let barrier = Arc::new(Barrier::new(17));
        let best = Arc::new(AtomicU64::new(u64::MAX));
        let rounds = 30usize;

        std::thread::scope(|scope| {
            for w in 0..16usize {
                let barrier = barrier.clone();
                let best = best.clone();
                let gate_all = gate_all.clone();
                let up_all = up_all.clone();
                let down_all = down_all.clone();
                scope.spawn(move || {
                    let mut r = 0usize;
                    loop {
                        barrier.wait();
                        if r >= rounds {
                            break;
                        }
                        let t0 = std::time::Instant::now();
                        // Phase 1: gate+up fused, chunked like the engine.
                        {
                            let mut i = w;
                            while i < gu_tasks {
                                let ci = i / gu_chunks;
                                let c_idx = i % gu_chunks;
                                let r0 = c_idx * gu_chunk;
                                let nr = gu_chunk.min(ffn - r0);
                                let g_slice =
                                    &gate_all[ci * gs + r0 * rb_gate..ci * gs + (r0 + nr) * rb_gate];
                                let u_slice =
                                    &up_all[ci * gs + r0 * rb_gate..ci * gs + (r0 + nr) * rb_gate];
                                let mut dst = [0.0f32; 256];
                                let mut du = [0.0f32; 256];
                                let _ = matvec_q8k_serial(
                                    g_slice, GgmlType::IQ4XS, nr, dim, x, y, &mut dst[..nr],
                                );
                                let _ = matvec_q8k_serial(
                                    u_slice, GgmlType::IQ4XS, nr, dim, x, y, &mut du[..nr],
                                );
                                for j in 0..nr {
                                    // silu(g)*u with a cheap stand-in (bandwidth probe only)
                                    unsafe {
                                        *(inter_ptr as *mut f32).add(ci * ffn + r0 + j) =
                                            dst[j] * du[j]
                                    };
                                }
                                i += 16;
                            }
                        }
                        // Phase 2: down (dim x ffn), chunked like the engine.
                        {
                            let mut i = w;
                            while i < dn_tasks {
                                let ci = i / dn_chunks;
                                let c_idx = i % dn_chunks;
                                let r0 = c_idx * dn_chunk;
                                let nr = dn_chunk.min(dim - r0);
                                let d_slice =
                                    &down_all[ci * ds + r0 * rb_down..ci * ds + (r0 + nr) * rb_down];
                                let mut dst = [0.0f32; 512];
                                let inter_slice = unsafe {
                                    std::slice::from_raw_parts(
                                        (inter_ptr as *const f32).add(ci * ffn),
                                        ffn,
                                    )
                                };
                                let _ = matvec_q8k_serial(
                                    d_slice,
                                    GgmlType::IQ4XS,
                                    nr,
                                    ffn,
                                    inter_slice,
                                    qrow_ref,
                                    &mut dst[..nr],
                                );
                                i += 16;
                            }
                        }
                        let dt = t0.elapsed().as_nanos() as u64;
                        best.fetch_min(dt, Ordering::Relaxed);
                        r += 1;
                    }
                });
            }
            for _ in 0..=rounds {
                barrier.wait();
            }
        });
        let secs = best.load(Ordering::Relaxed) as f64 / 1e9;
        let gu_mib = (n_act * 2 * ffn * rb_gate) as f64 / 1048576.0;
        let dn_mib = (n_act * dim * rb_down) as f64 / 1048576.0;
        eprintln!(
            "16T {n_act} experts gu+dn: best {:.2} ms  gu {gu_mib:.2} MiB + dn {dn_mib:.2} MiB  => {:.2} GB/s",
            secs * 1000.0,
            (gu_mib + dn_mib) / secs / 1024.0
        );
    }
}
