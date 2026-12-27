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
