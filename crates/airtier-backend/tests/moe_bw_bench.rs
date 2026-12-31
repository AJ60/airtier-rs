use airtier_backend::{ComputeBackend, CpuBackend};
use airtier_format::GgmlType;
use rayon::prelude::*;
use std::time::Instant;

#[test]
#[ignore]
fn bench_iq2xs_iq1s_cpu_vs_ram() {
    let n_exp = 10usize;
    let latent = 768usize;
    let ffn = 4096usize;
    let up_row_bytes = (latent / 256) * 74;
    let dn_row_bytes = (ffn / 256) * 50;
    let up_exp_bytes = ffn * up_row_bytes;
    let dn_exp_bytes = latent * dn_row_bytes;
    let tot_bytes = n_exp * (up_exp_bytes + dn_exp_bytes);

    let mut up_w = vec![0x33u8; n_exp * up_exp_bytes];
    let mut dn_w = vec![0x55u8; n_exp * dn_exp_bytes];
    // Valid f16 scales (0.01) so no denormal slowdowns.
    let d = half::f16::from_f32(0.01).to_le_bytes();
    for blk in up_w.chunks_exact_mut(74) { blk[0..2].copy_from_slice(&d); }
    for blk in dn_w.chunks_exact_mut(50) { blk[0..2].copy_from_slice(&d); }

    let x_lat = vec![0.1f32; latent];
    let x_ffn = vec![0.1f32; ffn];
    let mut out_up = vec![0.0f32; n_exp * ffn];
    let mut out_dn = vec![0.0f32; n_exp * latent];

    // Warmup
    let cpu = CpuBackend::new();
    cpu.matvec(&up_w[..up_exp_bytes], GgmlType::IQ2XS, ffn, latent, &x_lat, &mut out_up[..ffn]).unwrap();
    cpu.matvec(&dn_w[..dn_exp_bytes], GgmlType::IQ1S, latent, ffn, &x_ffn, &mut out_dn[..latent]).unwrap();

    // Measure 1-layer 10-expert parallel up + dn across 40 iterations (cold-ish working set = 14.5 MiB * 4 = 58 MiB > L3 16 MiB)
    let iters = 30usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        out_up.par_chunks_mut(ffn).enumerate().for_each(|(e, dst)| {
            let w = &up_w[e * up_exp_bytes..(e + 1) * up_exp_bytes];
            let _ = airtier_backend::matvec_serial(w, GgmlType::IQ2XS, ffn, latent, &x_lat, dst);
        });
        out_dn.par_chunks_mut(latent).enumerate().for_each(|(e, dst)| {
            let w = &dn_w[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];
            let _ = airtier_backend::matvec_serial(w, GgmlType::IQ1S, latent, ffn, &x_ffn, dst);
        });
    }
    let dt = t0.elapsed().as_secs_f64();
    let ms_per_layer = dt * 1000.0 / iters as f64;
    let gbps = (tot_bytes as f64 * iters as f64) / dt / 1e9;
    eprintln!("10-expert layer ({:.2} MiB): {:.3} ms/layer => {:.2} GB/s", tot_bytes as f64 / 1048576.0, ms_per_layer, gbps);

    // Separate up (IQ2_XS) vs dn (IQ1_S)
    let t1 = Instant::now();
    for _ in 0..iters {
        out_up.par_chunks_mut(ffn).enumerate().for_each(|(e, dst)| {
            let w = &up_w[e * up_exp_bytes..(e + 1) * up_exp_bytes];
            let _ = airtier_backend::matvec_serial(w, GgmlType::IQ2XS, ffn, latent, &x_lat, dst);
        });
    }
    let dt1 = t1.elapsed().as_secs_f64();
    eprintln!("  up IQ2_XS ({:.2} MiB): {:.3} ms => {:.2} GB/s", (n_exp * up_exp_bytes) as f64 / 1048576.0, dt1 * 1000.0 / iters as f64, (n_exp * up_exp_bytes) as f64 * iters as f64 / dt1 / 1e9);

    let t2 = Instant::now();
    for _ in 0..iters {
        out_dn.par_chunks_mut(latent).enumerate().for_each(|(e, dst)| {
            let w = &dn_w[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];
            let _ = airtier_backend::matvec_serial(w, GgmlType::IQ1S, latent, ffn, &x_ffn, dst);
        });
    }
    let dt2 = t2.elapsed().as_secs_f64();
    eprintln!("  dn IQ1_S  ({:.2} MiB): {:.3} ms => {:.2} GB/s", (n_exp * dn_exp_bytes) as f64 / 1048576.0, dt2 * 1000.0 / iters as f64, (n_exp * dn_exp_bytes) as f64 * iters as f64 / dt2 / 1e9);

    // Now test 100 MiB working set (strictly DRAM-bound, > 16 MiB L3)
    let n_threads = rayon::current_num_threads().max(1);
    let slices = ((n_threads * 3 + n_exp - 1) / n_exp).clamp(2, 32);
    let up_chunk = (ffn + slices - 1) / slices;
    let up_cpe = (ffn + up_chunk - 1) / up_chunk;
    let dn_chunk = (latent + slices - 1) / slices;
    let dn_cpe = (latent + dn_chunk - 1) / dn_chunk;
    let sets = 8usize;
    let up_big: Vec<Vec<u8>> = (0..sets).map(|_| up_w.clone()).collect();
    let dn_big: Vec<Vec<u8>> = (0..sets).map(|_| dn_w.clone()).collect();
    let t3 = Instant::now();
    for i in 0..iters {
        let uw = &up_big[i % sets];
        let dw = &dn_big[i % sets];
        out_up.par_chunks_mut(up_chunk).enumerate().for_each(|(tid, dst)| {
            let e = tid / up_cpe;
            if e >= n_exp { return; }
            let rs = (tid % up_cpe) * up_chunk;
            let rows = dst.len().min(ffn - rs);
            let off = e * up_exp_bytes + rs * up_row_bytes;
            let _ = airtier_backend::matvec_serial(&uw[off..off + rows * up_row_bytes], GgmlType::IQ2XS, rows, latent, &x_lat, &mut dst[..rows]);
        });
        out_dn.par_chunks_mut(dn_chunk).enumerate().for_each(|(tid, dst)| {
            let e = tid / dn_cpe;
            if e >= n_exp { return; }
            let rs = (tid % dn_cpe) * dn_chunk;
            let rows = dst.len().min(latent - rs);
            let off = e * dn_exp_bytes + rs * dn_row_bytes;
            let _ = airtier_backend::matvec_serial(&dw[off..off + rows * dn_row_bytes], GgmlType::IQ1S, rows, ffn, &x_ffn, &mut dst[..rows]);
        });
    }
    let dt3 = t3.elapsed().as_secs_f64();
    eprintln!("DRAM-bound 10-exp load-bal ({:.2} MiB, slices={slices}): {:.3} ms/layer => {:.2} GB/s", tot_bytes as f64 / 1048576.0, dt3 * 1000.0 / iters as f64, (tot_bytes as f64 * iters as f64) / dt3 / 1e9);

    // Also benchmark Q2_0 (Ternary-Bonsai ffn_gate 17408x5120 = 23.9 MiB) f32 LUT vs Q8_K integer AVX2
    let (q2_rows, q2_cols) = (17408usize, 5120usize);
    let q2_rb = (q2_cols / 64) * 18;
    let q2_bytes = q2_rows * q2_rb;
    let mut q2_w = vec![0x6Cu8; q2_bytes];
    for blk in q2_w.chunks_exact_mut(18) { blk[0..2].copy_from_slice(&d); }
    let x_q2 = vec![0.1f32; q2_cols];
    let y_q2 = airtier_backend::iq_quants::quantize_row_q8_k(&x_q2);
    let mut out_q2 = vec![0.0f32; q2_rows];
    let q2_iters = 20usize;
    let t_q2_f32 = Instant::now();
    for _ in 0..q2_iters {
        out_q2.par_chunks_mut(256).enumerate().for_each(|(ci, dst)| {
            let r0 = ci * 256;
            let nr = dst.len();
            let off = r0 * q2_rb;
            let _ = airtier_backend::matvec_serial(&q2_w[off..off + nr * q2_rb], GgmlType::Q2_0, nr, q2_cols, &x_q2, dst);
        });
    }
    let dt_q2_f32 = t_q2_f32.elapsed().as_secs_f64();
    eprintln!("Q2_0 f32 LUT ({:.2} MiB): {:.3} ms => {:.2} GB/s", q2_bytes as f64 / 1048576.0, dt_q2_f32 * 1000.0 / q2_iters as f64, q2_bytes as f64 * q2_iters as f64 / dt_q2_f32 / 1e9);

    let t_q2_q8k = Instant::now();
    for _ in 0..q2_iters {
        out_q2.par_chunks_mut(256).enumerate().for_each(|(ci, dst)| {
            let r0 = ci * 256;
            let nr = dst.len();
            let off = r0 * q2_rb;
            let _ = airtier_backend::matvec_q8k_serial(&q2_w[off..off + nr * q2_rb], GgmlType::Q2_0, nr, q2_cols, &x_q2, &y_q2, dst);
        });
    }
    let dt_q2_q8k = t_q2_q8k.elapsed().as_secs_f64();
    eprintln!("Q2_0 Q8_K AVX2 ({:.2} MiB): {:.3} ms => {:.2} GB/s", q2_bytes as f64 / 1048576.0, dt_q2_q8k * 1000.0 / q2_iters as f64, q2_bytes as f64 * q2_iters as f64 / dt_q2_q8k / 1e9);

    // Test fused per-expert (up -> relu2 -> q8k -> dn) with ZERO intermediate barriers!
    let y_lat_f = airtier_backend::iq_quants::quantize_row_q8_k(&x_lat);
    let y_ffn_f = airtier_backend::iq_quants::quantize_row_q8_k(&x_ffn);
    let t_fused = Instant::now();
    for i in 0..iters {
        let uw = &up_big[i % sets];
        let dw = &dn_big[i % sets];
        out_dn.par_chunks_mut(latent).enumerate().for_each(|(e, dst)| {
            let mut h_loc = [0.0f32; 4096];
            let u = &uw[e * up_exp_bytes..(e + 1) * up_exp_bytes];
            let _ = airtier_backend::matvec_q8k_serial(u, GgmlType::IQ2XS, ffn, latent, &x_lat, &y_lat_f, &mut h_loc);
            for v in &mut h_loc {
                let r = if *v > 0.0 { *v } else { 0.0 };
                *v = r * r;
            }
            let h_q = airtier_backend::iq_quants::quantize_row_q8_k(&h_loc);
            let d_s = &dw[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];
            let _ = airtier_backend::matvec_q8k_serial(d_s, GgmlType::IQ1S, latent, ffn, &h_loc, &h_q, dst);
        });
    }
    let dt_fused = t_fused.elapsed().as_secs_f64();
    eprintln!("DRAM-bound 10-exp FUSED 1-barrier Q8K ({:.2} MiB): {:.3} ms/layer => {:.2} GB/s", tot_bytes as f64 / 1048576.0, dt_fused * 1000.0 / iters as f64, tot_bytes as f64 * iters as f64 / dt_fused / 1e9);

    // Test 8-thread pool (1 per physical Zen 3 core, avoiding SMT L1d thrashing of 16 KiB IQ1S_GRID!).
    let pool8 = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let t_8t = Instant::now();
    pool8.install(|| {
        for i in 0..iters {
            let uw = &up_big[i % sets];
            let dw = &dn_big[i % sets];
            out_dn.par_chunks_mut(latent).enumerate().for_each(|(e, dst)| {
                let mut h_loc = [0.0f32; 4096];
                let u = &uw[e * up_exp_bytes..(e + 1) * up_exp_bytes];
                let _ = airtier_backend::matvec_q8k_serial(u, GgmlType::IQ2XS, ffn, latent, &x_lat, &y_lat_f, &mut h_loc);
                for v in &mut h_loc {
                    let r = if *v > 0.0 { *v } else { 0.0 };
                    *v = r * r;
                }
                let h_q = airtier_backend::iq_quants::quantize_row_q8_k(&h_loc);
                let d_s = &dw[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];
                let _ = airtier_backend::matvec_q8k_serial(d_s, GgmlType::IQ1S, latent, ffn, &h_loc, &h_q, dst);
            });
        }
    });
    let dt_8t = t_8t.elapsed().as_secs_f64();
    eprintln!("DRAM-bound 10-exp FUSED 8-core (no SMT!) Q8K ({:.2} MiB): {:.3} ms/layer => {:.2} GB/s", tot_bytes as f64 / 1048576.0, dt_8t * 1000.0 / iters as f64, tot_bytes as f64 * iters as f64 / dt_8t / 1e9);

    let t_8t_lb = Instant::now();
    let up_c8 = (ffn + 3) / 4;
    let up_cpe8 = (ffn + up_c8 - 1) / up_c8;
    let dn_c8 = (latent + 3) / 4;
    let dn_cpe8 = (latent + dn_c8 - 1) / dn_c8;
    pool8.install(|| {
        for i in 0..iters {
            let uw = &up_big[i % sets];
            let dw = &dn_big[i % sets];
            out_up.par_chunks_mut(up_c8).enumerate().for_each(|(tid, dst)| {
                let e = tid / up_cpe8;
                if e >= n_exp { return; }
                let rs = (tid % up_cpe8) * up_c8;
                let rows = dst.len().min(ffn - rs);
                let off = e * up_exp_bytes + rs * up_row_bytes;
                let _ = airtier_backend::matvec_q8k_serial(&uw[off..off + rows * up_row_bytes], GgmlType::IQ2XS, rows, latent, &x_lat, &y_lat_f, &mut dst[..rows]);
            });
            out_dn.par_chunks_mut(dn_c8).enumerate().for_each(|(tid, dst)| {
                let e = tid / dn_cpe8;
                if e >= n_exp { return; }
                let rs = (tid % dn_cpe8) * dn_c8;
                let rows = dst.len().min(latent - rs);
                let off = e * dn_exp_bytes + rs * dn_row_bytes;
                let _ = airtier_backend::matvec_q8k_serial(&dw[off..off + rows * dn_row_bytes], GgmlType::IQ1S, rows, ffn, &x_ffn, &y_ffn_f, &mut dst[..rows]);
            });
        }
    });
    let dt_8t_lb = t_8t_lb.elapsed().as_secs_f64();
    eprintln!("DRAM-bound 10-exp 8-core LB Q8K ({:.2} MiB): {:.3} ms/layer => {:.2} GB/s", tot_bytes as f64 / 1048576.0, dt_8t_lb * 1000.0 / iters as f64, tot_bytes as f64 * iters as f64 / dt_8t_lb / 1e9);

    let y_lat = airtier_backend::iq_quants::quantize_row_q8_k(&x_lat);
    let y_ffn = airtier_backend::iq_quants::quantize_row_q8_k(&x_ffn);
    let t4 = Instant::now();
    for i in 0..iters {
        let uw = &up_big[i % sets];
        let dw = &dn_big[i % sets];
        out_up.par_chunks_mut(up_chunk).enumerate().for_each(|(tid, dst)| {
            let e = tid / up_cpe;
            if e >= n_exp { return; }
            let rs = (tid % up_cpe) * up_chunk;
            let rows = dst.len().min(ffn - rs);
            let off = e * up_exp_bytes + rs * up_row_bytes;
            let _ = airtier_backend::matvec_q8k_serial(&uw[off..off + rows * up_row_bytes], GgmlType::IQ2XS, rows, latent, &x_lat, &y_lat, &mut dst[..rows]);
        });
        out_dn.par_chunks_mut(dn_chunk).enumerate().for_each(|(tid, dst)| {
            let e = tid / dn_cpe;
            if e >= n_exp { return; }
            let rs = (tid % dn_cpe) * dn_chunk;
            let rows = dst.len().min(latent - rs);
            let off = e * dn_exp_bytes + rs * dn_row_bytes;
            let _ = airtier_backend::matvec_q8k_serial(&dw[off..off + rows * dn_row_bytes], GgmlType::IQ1S, rows, ffn, &x_ffn, &y_ffn, &mut dst[..rows]);
        });
    }
    let dt4 = t4.elapsed().as_secs_f64();
    eprintln!("DRAM-bound 10-exp 1-row Q8K ({:.2} MiB, slices={slices}): {:.3} ms/layer => {:.2} GB/s", tot_bytes as f64 / 1048576.0, dt4 * 1000.0 / iters as f64, (tot_bytes as f64 * iters as f64) / dt4 / 1e9);
}

#[test]
#[ignore]
fn bench_all_iq_formats_dram() {
    let n_exp = 10usize;
    let d = half::f16::from_f32(0.01).to_le_bytes();
    let n_threads = rayon::current_num_threads().max(1);
    let iters = 30usize;
    let sets = 8usize;

    let cases = [
        ("up IQ2_XXS (20/28L)", GgmlType::IQ2XXS, 4096usize, 768usize, 66usize),
        ("up IQ2_XS  ( 8/28L)", GgmlType::IQ2XS,  4096usize, 768usize, 74usize),
        ("dn IQ1_S   (13/28L)", GgmlType::IQ1S,   768usize, 4096usize, 50usize),
        ("dn IQ2_S   ( 9/28L)", GgmlType::IQ2S,   768usize, 4096usize, 82usize),
        ("dn IQ2_XXS ( 5/28L)", GgmlType::IQ2XXS, 768usize, 4096usize, 66usize),
        ("dn IQ2_XS  ( 1/28L)", GgmlType::IQ2XS,  768usize, 4096usize, 74usize),
    ];

    for (label, ty, rows, cols, bb) in cases {
        let rb = (cols / 256) * bb;
        let exp_bytes = rows * rb;
        let tot_bytes = n_exp * exp_bytes;
        let mut w_one = vec![0u8; tot_bytes];
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (bb as u64);
        for b in &mut w_one {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *b = rng as u8;
        }
        for blk in w_one.chunks_exact_mut(bb) {
            blk[0..2].copy_from_slice(&d);
        }
        // Make working set strictly > L3 (16 MiB)
        let w_sets: Vec<Vec<u8>> = (0..sets).map(|_| w_one.clone()).collect();
        let x = vec![0.1f32; cols];
        let y = airtier_backend::iq_quants::quantize_row_q8_k(&x);
        let mut out = vec![0.0f32; n_exp * rows];

        let slices = ((n_threads * 3 + n_exp - 1) / n_exp).clamp(2, 32);
        let chunk = (rows + slices - 1) / slices;
        let cpe = (rows + chunk - 1) / chunk;

        // Warmup
        for _ in 0..2 {
            out.par_chunks_mut(chunk).enumerate().for_each(|(tid, dst)| {
                let e = tid / cpe;
                if e >= n_exp { return; }
                let rs = (tid % cpe) * chunk;
                let nr = dst.len().min(rows - rs);
                let off = e * exp_bytes + rs * rb;
                let _ = airtier_backend::matvec_q8k_serial(&w_sets[0][off..off + nr * rb], ty, nr, cols, &x, &y, &mut dst[..nr]);
            });
        }

        let t0 = Instant::now();
        for i in 0..iters {
            let w = &w_sets[i % sets];
            out.par_chunks_mut(chunk).enumerate().for_each(|(tid, dst)| {
                let e = tid / cpe;
                if e >= n_exp { return; }
                let rs = (tid % cpe) * chunk;
                let nr = dst.len().min(rows - rs);
                let off = e * exp_bytes + rs * rb;
                let _ = airtier_backend::matvec_q8k_serial(&w[off..off + nr * rb], ty, nr, cols, &x, &y, &mut dst[..nr]);
            });
        }
        let dt = t0.elapsed().as_secs_f64();
        let ms = dt * 1000.0 / iters as f64;
        let gbps = (tot_bytes as f64 * iters as f64) / dt / 1e9;
        eprintln!("{label}  {:.2} MiB => {:.3} ms  ({:.2} GB/s)", tot_bytes as f64 / 1048576.0, ms, gbps);
    }
}
