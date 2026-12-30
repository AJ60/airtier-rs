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
