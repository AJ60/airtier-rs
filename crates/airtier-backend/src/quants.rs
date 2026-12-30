use half::{bf16, f16};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Standard llama.cpp non-linear 4-bit lookup table shared by `IQ4_NL` and `IQ4_XS`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Precomputed 2-bit ternary LUT (`[[f32; 4]; 256]` = 4 KiB, L1-resident) for `Q2_0`.
const fn build_q2_lut() -> [[f32; 4]; 256] {
    let mut lut = [[0.0f32; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        lut[b][0] = ((b & 0x03) as i8 - 1) as f32;
        lut[b][1] = (((b >> 2) & 0x03) as i8 - 1) as f32;
        lut[b][2] = (((b >> 4) & 0x03) as i8 - 1) as f32;
        lut[b][3] = (((b >> 6) & 0x03) as i8 - 1) as f32;
        b += 1;
    }
    lut
}

static Q2_LUT: [[f32; 4]; 256] = build_q2_lut();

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_0_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(64).enumerate() {
            let b = &row_bytes[bi * 18..(bi + 1) * 18];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let vd = _mm256_set1_ps(d);
            let qs = &b[2..18];
            let mut bacc = _mm256_setzero_ps();
            let xp = xb.as_ptr();
            for pair in 0..8 {
                let lo = _mm_loadu_ps(Q2_LUT[qs[pair * 2] as usize].as_ptr());
                let hi = _mm_loadu_ps(Q2_LUT[qs[pair * 2 + 1] as usize].as_ptr());
                let vq = _mm256_set_m128(hi, lo);
                let vx = _mm256_loadu_ps(xp.add(pair * 8));
                bacc = _mm256_fmadd_ps(vq, vx, bacc);
            }
            total = _mm256_fmadd_ps(vd, bacc, total);
        }
        hsum256_ps(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_sub32_avx2(q_sub: *const u8, x_sub: *const f32, lut: __m128i) -> __m256 {
    unsafe {
        let q16 = _mm_loadu_si128(q_sub as *const __m128i);
        let mask = _mm_set1_epi8(0x0F);
        let lo_idx = _mm_and_si128(q16, mask);
        let hi_idx = _mm_and_si128(_mm_srli_epi16(q16, 4), mask);
        let lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
        let hi_i8 = _mm_shuffle_epi8(lut, hi_idx);

        let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

        let mut acc = _mm256_mul_ps(v0, _mm256_loadu_ps(x_sub));
        acc = _mm256_fmadd_ps(v1, _mm256_loadu_ps(x_sub.add(8)), acc);
        acc = _mm256_fmadd_ps(v2, _mm256_loadu_ps(x_sub.add(16)), acc);
        acc = _mm256_fmadd_ps(v3, _mm256_loadu_ps(x_sub.add(24)), acc);
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_nl_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(32).enumerate() {
            let b = &row_bytes[bi * 18..(bi + 1) * 18];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let acc = dot_iq4_sub32_avx2(b.as_ptr().add(2), xb.as_ptr(), lut);
            total = _mm256_fmadd_ps(_mm256_set1_ps(d), acc, total);
        }
        hsum256_ps(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 136..(bi + 1) * 136];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let scales_h = u16::from_le_bytes([b[2], b[3]]);
            let scales_l = &b[4..8];
            let qp = b.as_ptr().add(8);
            let xp = xb.as_ptr();
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                    | (((scales_h >> (2 * ib)) & 3) as u8) << 4;
                let dl = d * ((ls as i32 - 32) as f32);
                let acc = dot_iq4_sub32_avx2(qp.add(ib * 16), xp.add(ib * 32), lut);
                total = _mm256_fmadd_ps(_mm256_set1_ps(dl), acc, total);
            }
        }
        hsum256_ps(total)
    }
}

#[inline]
pub fn dot_bf16_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (c, &xv) in x.iter().enumerate() {
        let w = bf16::from_le_bytes([row_bytes[c * 2], row_bytes[c * 2 + 1]]).to_f32();
        sum += w * xv;
    }
    sum
}

/// `Q4_0`: 32 elems / 18 bytes (2B f16 scale + 16B packed 4-bit signed offset -8).
#[inline]
pub fn dot_q4_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(32).enumerate() {
        let b = &row_bytes[bi * 18..(bi + 1) * 18];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..18];
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let x0 = ((qs[j] & 0x0F) as i8 - 8) as f32;
            let x1 = ((qs[j] >> 4) as i8 - 8) as f32;
            bsum += x0 * xb[j] + x1 * xb[j + 16];
        }
        sum += d * bsum;
    }
    sum
}

/// `Q4_1`: 32 elems / 20 bytes (2B f16 scale + 2B f16 min + 16B packed 4-bit unsigned).
#[inline]
pub fn dot_q4_1_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(32).enumerate() {
        let b = &row_bytes[bi * 20..(bi + 1) * 20];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let qs = &b[4..20];
        for j in 0..16 {
            let x0 = (qs[j] & 0x0F) as f32;
            let x1 = (qs[j] >> 4) as f32;
            sum += (x0 * d + m) * xb[j] + (x1 * d + m) * xb[j + 16];
        }
    }
    sum
}

/// `Q2_0`: 64 elems / 18 bytes (2B f16 scale + 16B packed 2-bit ternary/low-bit values).
#[inline]
pub fn dot_q2_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_q2_0_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(64).enumerate() {
        let b = &row_bytes[bi * 18..(bi + 1) * 18];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..18];
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            let q0 = ((byte & 0x03) as i8 - 1) as f32;
            let q1 = (((byte >> 2) & 0x03) as i8 - 1) as f32;
            let q2 = (((byte >> 4) & 0x03) as i8 - 1) as f32;
            let q3 = (((byte >> 6) & 0x03) as i8 - 1) as f32;
            bsum += q0 * xb[j * 4]
                + q1 * xb[j * 4 + 1]
                + q2 * xb[j * 4 + 2]
                + q3 * xb[j * 4 + 3];
        }
        sum += d * bsum;
    }
    sum
}

/// `IQ4_NL`: 32 elems / 18 bytes (2B f16 scale + 16B non-linear 4-bit indices).
#[inline]
pub fn dot_iq4_nl_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_iq4_nl_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(32).enumerate() {
        let b = &row_bytes[bi * 18..(bi + 1) * 18];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..18];
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let q0 = KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
            let q1 = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            bsum += q0 * xb[j] + q1 * xb[j + 16];
        }
        sum += d * bsum;
    }
    sum
}

/// `IQ4_XS`: 256 elems / 136 bytes (2B f16 d + 2B scales_h + 4B scales_l + 128B qs).
#[inline]
pub fn dot_iq4_xs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_iq4_xs_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 136..(bi + 1) * 136];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let scales_h = u16::from_le_bytes([b[2], b[3]]);
        let scales_l = &b[4..8];
        let qs = &b[8..136];
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | (((scales_h >> (2 * ib)) & 3) as u8) << 4;
            let dl = d * ((ls as i32 - 32) as f32);
            let q_sub = &qs[ib * 16..(ib + 1) * 16];
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            let mut bsum = 0.0f32;
            for j in 0..16 {
                let q0 = KVALUES_IQ4NL[(q_sub[j] & 0x0F) as usize] as f32;
                let q1 = KVALUES_IQ4NL[(q_sub[j] >> 4) as usize] as f32;
                bsum += q0 * x_sub[j] + q1 * x_sub[j + 16];
            }
            sum += dl * bsum;
        }
    }
    sum
}

/// `Q5_K`: 256 elems / 176 bytes (2B d + 2B dmin + 12B scales + 32B qh + 128B qs).
#[inline]
pub fn dot_q5_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 176..(bi + 1) * 176];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];

        let mut is = 0usize;
        let mut q_off = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in (0..256).step_by(64) {
            let (sc0, m0) = super::get_scale_min_k4(is, scales);
            let (sc1, m1) = super::get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            for l in 0..32 {
                let q = ((qs[q_off + l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32;
                sum += (d1 * q - min1) * xb[j + l];
            }
            for l in 0..32 {
                let q = ((qs[q_off + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32;
                sum += (d2 * q - min2) * xb[j + 32 + l];
            }
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    sum
}

/// Dequantize a `Q4_0` row (32 elements / 18 bytes per block) into `out`.
pub fn dequant_q4_0_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (bi, ob) in out.chunks_exact_mut(32).enumerate() {
        let b = &row_bytes[bi * 18..(bi + 1) * 18];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..18];
        for j in 0..16 {
            ob[j] = d * (((qs[j] & 0x0F) as i8) - 8) as f32;
            ob[j + 16] = d * (((qs[j] >> 4) as i8) - 8) as f32;
        }
    }
}

/// Dequantize a `Q4_1` row (32 elements / 20 bytes per block) into `out`.
pub fn dequant_q4_1_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (bi, ob) in out.chunks_exact_mut(32).enumerate() {
        let b = &row_bytes[bi * 20..(bi + 1) * 20];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let qs = &b[4..20];
        for j in 0..16 {
            ob[j] = (qs[j] & 0x0F) as f32 * d + m;
            ob[j + 16] = (qs[j] >> 4) as f32 * d + m;
        }
    }
}

/// Dequantize an `IQ4_NL` row (32 elements / 18 bytes per block) into `out`.
pub fn dequant_iq4_nl_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (bi, ob) in out.chunks_exact_mut(32).enumerate() {
        let b = &row_bytes[bi * 18..(bi + 1) * 18];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..18];
        for j in 0..16 {
            ob[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
            ob[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

/// Dequantize an `IQ4_XS` row (256 elements / 136 bytes per block) into `out`.
pub fn dequant_iq4_xs_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (bi, ob) in out.chunks_exact_mut(256).enumerate() {
        let b = &row_bytes[bi * 136..(bi + 1) * 136];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let scales_h = u16::from_le_bytes([b[2], b[3]]);
        let scales_l = &b[4..8];
        let qs = &b[8..136];
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | (((scales_h >> (2 * ib)) & 3) as u8) << 4;
            let dl = d * ((ls as i32 - 32) as f32);
            let q_sub = &qs[ib * 16..(ib + 1) * 16];
            let o_sub = &mut ob[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                o_sub[j] = dl * KVALUES_IQ4NL[(q_sub[j] & 0x0F) as usize] as f32;
                o_sub[j + 16] = dl * KVALUES_IQ4NL[(q_sub[j] >> 4) as usize] as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_and_q4_1_dot_match_reference() {
        let mut row40 = vec![0u8; 18];
        row40[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        // nibble 10 => (10 - 8) = 2 => weight = 1.0
        for i in 2..18 {
            row40[i] = 0xAA;
        }
        let x = vec![2.0f32; 32];
        assert!((dot_q4_0_f32(&row40, &x) - 64.0).abs() < 1e-3);

        let mut row41 = vec![0u8; 20];
        row41[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        row41[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        // nibble 2 => 2 * 0.5 + 1.0 = 2.0
        for i in 4..20 {
            row41[i] = 0x22;
        }
        assert!((dot_q4_1_f32(&row41, &x) - 128.0).abs() < 1e-3);
    }

    #[test]
    fn iq4_nl_and_q2_0_dot_match_reference() {
        let mut row_nl = vec![0u8; 18];
        row_nl[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        // index 8 => KVALUES_IQ4NL[8] == 1
        for i in 2..18 {
            row_nl[i] = 0x88;
        }
        let x32 = vec![3.0f32; 32];
        assert!((dot_iq4_nl_f32(&row_nl, &x32) - 96.0).abs() < 1e-3);

        let mut row_q2 = vec![0u8; 18];
        row_q2[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        // 0b10_10_10_10 = 0xAA => every 2-bit code is 2 => (2 - 1) = +1 => weight 2.0
        for i in 2..18 {
            row_q2[i] = 0xAA;
        }
        let x64 = vec![1.0f32; 64];
        assert!((dot_q2_0_f32(&row_q2, &x64) - 128.0).abs() < 1e-3);

        // Verify IQ4_XS with mixed non-zero indices and varying sub-block scales.
        let mut row_xs = vec![0u8; 136];
        row_xs[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        row_xs[2..4].copy_from_slice(&0x1234u16.to_le_bytes());
        row_xs[4..8].copy_from_slice(&[0x53, 0x97, 0x2A, 0xE1]);
        for i in 8..136 {
            row_xs[i] = ((i * 37) & 0xFF) as u8;
        }
        let x256: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.01).collect();
        let mut ref_xs = 0.0f32;
        let d = f16::from_le_bytes([row_xs[0], row_xs[1]]).to_f32();
        let sh = u16::from_le_bytes([row_xs[2], row_xs[3]]);
        for ib in 0..8 {
            let ls = ((row_xs[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | (((sh >> (2 * ib)) & 3) as u8) << 4;
            let dl = d * ((ls as i32 - 32) as f32);
            let mut bsum = 0.0f32;
            for j in 0..16 {
                let q = row_xs[8 + ib * 16 + j];
                bsum += (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32) * x256[ib * 32 + j]
                    + (KVALUES_IQ4NL[(q >> 4) as usize] as f32) * x256[ib * 32 + j + 16];
            }
            ref_xs += dl * bsum;
        }
        let got_xs = dot_iq4_xs_f32(&row_xs, &x256);
        assert!(
            (got_xs - ref_xs).abs() < 1e-2,
            "IQ4_XS mismatch: got {got_xs} vs ref {ref_xs}"
        );
    }

    #[test]
    fn mxfp4_dot_matches_dequant_reference() {
        let mut row = vec![0u8; 2 * 17];
        row[0] = 127; // E8M0 -> 0.5 * 2^0 = 0.5
        row[17] = 129; // E8M0 -> 0.5 * 2^2 = 2.0
        for i in 1..17 {
            row[i] = ((i * 29 + 5) & 0xFF) as u8;
            row[17 + i] = ((i * 53 + 11) & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.03).collect();
        let mut w_f32 = vec![0.0f32; 64];
        dequant_mxfp4_row(&row, &mut w_f32);
        let expected: f32 = w_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let got = dot_mxfp4_f32(&row, &x);
        assert!(
            (got - expected).abs() < 1e-4,
            "MXFP4 mismatch: got {got} vs expected {expected}"
        );
    }
}

/// Official `kvalues_mxfp4` / `kvalues_fp4` (doubled E2M1) from `ggml-common.h`.
pub const KVALUES_MXFP4: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

#[inline]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        ((e as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

/// Dequantize an `MXFP4` row (32 elements / 17 bytes per block) into `out`.
pub fn dequant_mxfp4_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (bi, ob) in out.chunks_exact_mut(32).enumerate() {
        let b = &row_bytes[bi * 17..(bi + 1) * 17];
        let d = e8m0_to_f32_half(b[0]);
        let qs = &b[1..17];
        for j in 0..16 {
            let q = qs[j];
            ob[j] = d * KVALUES_MXFP4[(q & 0x0F) as usize] as f32;
            ob[j + 16] = d * KVALUES_MXFP4[(q >> 4) as usize] as f32;
        }
    }
}

/// Dot product of an `MXFP4` row (32 elements / 17 bytes per block) against `f32`.
#[inline]
pub fn dot_mxfp4_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_mxfp4_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(32).enumerate() {
        let b = &row_bytes[bi * 17..(bi + 1) * 17];
        let d = e8m0_to_f32_half(b[0]);
        let qs = &b[1..17];
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let q = qs[j];
            bsum += KVALUES_MXFP4[(q & 0x0F) as usize] as f32 * xb[j]
                + KVALUES_MXFP4[(q >> 4) as usize] as f32 * xb[j + 16];
        }
        sum += d * bsum;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mxfp4_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let lut = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
        let mask_lo = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(32).enumerate() {
            let b = &row_bytes[bi * 17..(bi + 1) * 17];
            let vd = _mm256_set1_ps(e8m0_to_f32_half(b[0]));
            let q16 = _mm_loadu_si128(b.as_ptr().add(1) as *const __m128i);
            let q_lo = _mm_shuffle_epi8(lut, _mm_and_si128(q16, mask_lo));
            let q_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo));
            let xp = xb.as_ptr();
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
            let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
            let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
            let mut bsum = _mm256_mul_ps(v0, _mm256_loadu_ps(xp));
            bsum = _mm256_fmadd_ps(v1, _mm256_loadu_ps(xp.add(8)), bsum);
            bsum = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xp.add(16)), bsum);
            bsum = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xp.add(24)), bsum);
            acc = _mm256_fmadd_ps(vd, bsum, acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s128 = _mm_add_ps(lo, hi);
        let sh1 = _mm_movehdup_ps(s128);
        let s64 = _mm_add_ps(s128, sh1);
        let sh2 = _mm_movehl_ps(s64, s64);
        _mm_cvtss_f32(_mm_add_ss(s64, sh2))
    }
}
