//! x86-64 AVX2 + FMA accelerated dot-product kernels for CPU/RAM-spilled layers.
//!
//! Dispatched automatically at runtime when the host CPU supports `avx2` and `fma`
//! (e.g. AMD Ryzen 7 5800H), with exact fallback to scalar implementations.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    unsafe {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
}

/// Fast AVX2+FMA dot product for `F32` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(w: &[f32], x: &[f32]) -> f32 {
    unsafe {
        let n = w.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let vw = _mm256_loadu_ps(w.as_ptr().add(i));
            let vx = _mm256_loadu_ps(x.as_ptr().add(i));
            acc = _mm256_fmadd_ps(vw, vx, acc);
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < n {
            sum += w[i] * x[i];
            i += 1;
        }
        sum
    }
}

/// Fast AVX2+FMA dot product for `Q8_0` blocks (32 elements / 34 bytes per block).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(32).enumerate() {
            let base = bi * 34;
            let d = half::f16::from_le_bytes([row_bytes[base], row_bytes[base + 1]]).to_f32();
            let vd = _mm256_set1_ps(d);
            let qp = row_bytes.as_ptr().add(base + 2) as *const i8;
            let mut bacc = _mm256_setzero_ps();

            for g in 0..4 {
                let q8 = _mm_loadl_epi64(qp.add(g * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                let qf = _mm256_cvtepi32_ps(q32);
                let vx = _mm256_loadu_ps(xb.as_ptr().add(g * 8));
                bacc = _mm256_fmadd_ps(qf, vx, bacc);
            }
            total = _mm256_fmadd_ps(vd, bacc, total);
        }
        hsum256_ps(total)
    }
}

/// Fast AVX2+FMA dot product for `Q4_K` super-blocks (256 elements / 144 bytes per block).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mask_low = _mm256_set1_epi32(0x0F);
        let mut total = _mm256_setzero_ps();

        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 144..(bi + 1) * 144];
            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
            let scales = &b[4..16];
            let qs = &b[16..144];

            let mut is = 0usize;
            let mut q_off = 0usize;
            for j in (0..256).step_by(64) {
                let (sc0, m0) = super::get_scale_min_k4(is, scales);
                let (sc1, m1) = super::get_scale_min_k4(is + 1, scales);
                let d1 = _mm256_set1_ps(d * (sc0 as f32));
                let min1 = _mm256_set1_ps(dmin * (m0 as f32));
                let d2 = _mm256_set1_ps(d * (sc1 as f32));
                let min2 = _mm256_set1_ps(dmin * (m1 as f32));

                for l in (0..32).step_by(8) {
                    let raw = _mm_loadl_epi64(qs.as_ptr().add(q_off + l) as *const __m128i);
                    let raw32 = _mm256_cvtepu8_epi32(raw);

                    let q_lo = _mm256_cvtepi32_ps(_mm256_and_si256(raw32, mask_low));
                    let w_lo = _mm256_fmsub_ps(d1, q_lo, min1);
                    let x_lo = _mm256_loadu_ps(xb.as_ptr().add(j + l));
                    total = _mm256_fmadd_ps(w_lo, x_lo, total);

                    let q_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(raw32, 4));
                    let w_hi = _mm256_fmsub_ps(d2, q_hi, min2);
                    let x_hi = _mm256_loadu_ps(xb.as_ptr().add(j + 32 + l));
                    total = _mm256_fmadd_ps(w_hi, x_hi, total);
                }
                q_off += 32;
                is += 2;
            }
        }
        hsum256_ps(total)
    }
}

/// Fast AVX2 dot product for `Q4_K` super-blocks against `Q8_K`-quantized activations.
///
/// Mirrors llama.cpp's `ggml_vec_dot_q4_K_q8_K` AVX2 kernel: unsigned nibble × signed int8
/// pairwise dot products, scaled per 32-element group, minus the Q4_K min correction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_q8_k_avx2(row_bytes: &[u8], y: &[super::Q8KBlock]) -> f32 {
    unsafe {
        let mask_low = _mm256_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut acc_min = 0.0f32;
        for (bi, yb) in y.iter().enumerate() {
            let b = &row_bytes[bi * 144..(bi + 1) * 144];
            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
            let scales = &b[4..16];
            let qs_ptr = b[16..].as_ptr();
            let q8_ptr = yb.qs.as_ptr() as *const i8;

            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let q4bits = _mm256_loadu_si256(qs_ptr.add(j * 32) as *const __m256i);
                let q4l = _mm256_and_si256(q4bits, mask_low);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), mask_low);

                let q8l = _mm256_loadu_si256(q8_ptr.add(j * 64) as *const __m256i);
                let q8h = _mm256_loadu_si256(q8_ptr.add(j * 64 + 32) as *const __m256i);

                let (sc_l, _) = super::get_scale_min_k4(2 * j, scales);
                let (sc_h, _) = super::get_scale_min_k4(2 * j + 1, scales);
                let scale_l = _mm256_set1_epi16(sc_l as i16);
                let scale_h = _mm256_set1_epi16(sc_h as i16);

                let p16l = _mm256_maddubs_epi16(q4l, q8l);
                let p16h = _mm256_maddubs_epi16(q4h, q8h);
                let p32l = _mm256_madd_epi16(scale_l, p16l);
                let p32h = _mm256_madd_epi16(scale_h, p16h);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p32l, p32h));
            }

            let yd = yb.d;
            let vd = _mm256_set1_ps(yd * d);
            acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);

            let mut sum_min = 0i32;
            for g in 0..8 {
                let (_, m) = super::get_scale_min_k4(g, scales);
                sum_min += m as i32 * (yb.bsums[2 * g] as i32 + yb.bsums[2 * g + 1] as i32);
            }
            acc_min += yd * dmin * sum_min as f32;
        }
        hsum256_ps(acc) - acc_min
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_q8_0_matches_scalar() {
        if !has_avx2_fma() {
            return;
        }
        let mut row = Vec::with_capacity(34 * 4);
        for b in 0..4u8 {
            row.extend_from_slice(&half::f16::from_f32(0.25 * (b + 1) as f32).to_le_bytes());
            for i in 0..32i8 {
                row.push((i - 16) as u8);
            }
        }
        let x: Vec<f32> = (0..128).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let scalar = crate::dot_q8_0_f32(&row, &x);
        let simd = unsafe { dot_q8_0_f32_avx2(&row, &x) };
        assert!((scalar - simd).abs() < 1e-3, "scalar={scalar} vs simd={simd}");
    }

    #[test]
    fn q8_k_kernels_match_scalar_and_dequant_dot() {
        // Deterministic pseudo-random Q4_K super-blocks (2 blocks = 512 cols) and activation.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut row = vec![0u8; 144 * 2];
        for (bi, block) in row.chunks_exact_mut(144).enumerate() {
            block[0..2].copy_from_slice(&half::f16::from_f32(0.02 + 0.01 * bi as f32).to_le_bytes());
            block[2..4].copy_from_slice(&half::f16::from_f32(0.01 + 0.005 * bi as f32).to_le_bytes());
            for b in &mut block[4..] {
                *b = (next() & 0xFF) as u8;
            }
        }
        let x: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.137).sin() * 2.0) + ((i as f32 * 0.031).cos()))
            .collect();

        // Dequantized reference dot.
        let mut deq = vec![0.0f32; 512];
        crate::dequant_q4_k_row(&row, &mut deq);
        let deq_dot: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        let scalar_f32 = crate::dot_q4_k_f32(&row, &x);
        assert!((deq_dot - scalar_f32).abs() < 1e-2, "deq={deq_dot} scalar={scalar_f32}");
        if has_avx2_fma() {
            let avx_f32 = unsafe { dot_q4_k_f32_avx2(&row, &x) };
            assert!((avx_f32 - scalar_f32).abs() < 1e-2, "avx={avx_f32} scalar={scalar_f32}");
        }

        // Q8_K path: the integer kernel must equal the exact dot of the dequantized activation
        // (`d * qs`) against the dequantized weights, and scalar/AVX2 must agree.
        let mut q8 = Vec::new();
        crate::quantize_row_q8_k(&x, &mut q8);
        let mut x_deq = Vec::with_capacity(512);
        for blk in &q8 {
            for &q in &blk.qs {
                x_deq.push(q as f32 * blk.d);
            }
        }
        let ref_dot: f32 = deq.iter().zip(&x_deq).map(|(a, b)| a * b).sum();
        let q8_scalar = crate::dot_q4_k_q8_k(&row, &q8);
        assert!(
            (q8_scalar - ref_dot).abs() < 1e-2,
            "q8={q8_scalar} ref={ref_dot} exact={scalar_f32}"
        );
        if has_avx2_fma() {
            let q8_avx = unsafe { dot_q4_k_q8_k_avx2(&row, &q8) };
            assert!(
                (q8_avx - q8_scalar).abs() < 1e-3,
                "q8 avx={q8_avx} scalar={q8_scalar}"
            );
        }
    }

    #[test]
    fn avx2_q4_k_matches_scalar() {
        if !has_avx2_fma() {
            return;
        }
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&half::f16::from_f32(0.1).to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes());
        for i in 4..16 {
            block[i] = (i as u8) & 0x3F;
        }
        for i in 16..144 {
            block[i] = ((i * 13) & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();
        let scalar = crate::dot_q4_k_f32(&block, &x);
        let simd = unsafe { dot_q4_k_f32_avx2(&block, &x) };
        assert!((scalar - simd).abs() < 1e-2, "scalar={scalar} vs simd={simd}");
    }
}
