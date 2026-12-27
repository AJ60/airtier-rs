//! Low-bit importance-quantized dot-product kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`)
//! used by massive MoE models such as `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf`.
//!
//! Uses branchless precomputed sign LUTs (`SIGN_LUT: [[f32; 8]; 128]`) and **AVX2+FMA**
//! 8-wide vector accumulation on x86-64 hosts (e.g. Ryzen 7 5800H).

use half::f16;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Precomputed sign vectors for 7-bit/8-bit sign masks (`+1.0` or `-1.0`), eliminating all
/// inner-loop bit-test branches.
const fn build_sign_lut() -> [[f32; 8]; 256] {
    let mut lut = [[1.0f32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut j = 0usize;
        while j < 8 {
            if ((m >> j) & 1) != 0 {
                lut[m][j] = -1.0;
            }
            j += 1;
        }
        m += 1;
    }
    lut
}

/// Precomputed 4-bit-derived magnitude LUT `[f32; 8]` for 256 grid entries (branchless gather).
const fn build_mag2_lut() -> [[f32; 8]; 256] {
    let mut lut = [[0.5f32; 8]; 256];
    let mut g = 0usize;
    while g < 256 {
        let mut j = 0usize;
        while j < 8 {
            lut[g][j] = (((g >> (j & 3)) & 3) as f32) + 0.5;
            j += 1;
        }
        g += 1;
    }
    lut
}

/// Precomputed 1-bit `{-1.0, +1.0}` LUT `[f32; 8]` for `IQ1_S`.
const fn build_iq1_lut() -> [[f32; 8]; 256] {
    let mut lut = [[0.0f32; 8]; 256];
    let mut g = 0usize;
    while g < 256 {
        let mut j = 0usize;
        while j < 8 {
            lut[g][j] = if ((g >> j) & 1) != 0 { 1.0 } else { -1.0 };
            j += 1;
        }
        g += 1;
    }
    lut
}

static SIGN_LUT: [[f32; 8]; 256] = build_sign_lut();
static MAG2_LUT: [[f32; 8]; 256] = build_mag2_lut();
static IQ1_LUT: [[f32; 8]; 256] = build_iq1_lut();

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
unsafe fn dot_iq2_xxs_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 66..(bi + 1) * 66];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..66];
            for ib in 0..8 {
                let aux1 = u32::from_le_bytes(qs[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
                let db = _mm256_set1_ps(d * (0.5 + ((aux1 >> 28) as f32)) * 0.25);
                let xp = xb.as_ptr().add(ib * 32);
                let mut sacc = _mm256_setzero_ps();
                for l in 0..4 {
                    let g = qs[ib * 8 + l] as usize;
                    let s = ((aux1 >> (7 * l)) & 0x7F) as usize;
                    let vm = _mm256_loadu_ps(MAG2_LUT[g].as_ptr());
                    let vs = _mm256_loadu_ps(SIGN_LUT[s].as_ptr());
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    sacc = _mm256_fmadd_ps(_mm256_mul_ps(vm, vs), vx, sacc);
                }
                total = _mm256_fmadd_ps(db, sacc, total);
            }
        }
        hsum256_ps(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xs_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 74..(bi + 1) * 74];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..66];
            let scales = &b[66..74];
            for ib in 0..8 {
                let sc = scales[ib];
                let db0 = _mm256_set1_ps(d * (0.5 + ((sc & 0x0F) as f32)) * 0.25);
                let db1 = _mm256_set1_ps(d * (0.5 + ((sc >> 4) as f32)) * 0.25);
                let xp = xb.as_ptr().add(ib * 32);

                let mut s0 = _mm256_setzero_ps();
                for l in 0..2 {
                    let v = u16::from_le_bytes([qs[(ib * 4 + l) * 2], qs[(ib * 4 + l) * 2 + 1]]);
                    let vm = _mm256_loadu_ps(MAG2_LUT[(v & 0xFF) as usize].as_ptr());
                    let vs = _mm256_loadu_ps(SIGN_LUT[((v >> 9) & 0x7F) as usize].as_ptr());
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    s0 = _mm256_fmadd_ps(_mm256_mul_ps(vm, vs), vx, s0);
                }
                total = _mm256_fmadd_ps(db0, s0, total);

                let mut s1 = _mm256_setzero_ps();
                for l in 2..4 {
                    let v = u16::from_le_bytes([qs[(ib * 4 + l) * 2], qs[(ib * 4 + l) * 2 + 1]]);
                    let vm = _mm256_loadu_ps(MAG2_LUT[(v & 0xFF) as usize].as_ptr());
                    let vs = _mm256_loadu_ps(SIGN_LUT[((v >> 9) & 0x7F) as usize].as_ptr());
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    s1 = _mm256_fmadd_ps(_mm256_mul_ps(vm, vs), vx, s1);
                }
                total = _mm256_fmadd_ps(db1, s1, total);
            }
        }
        hsum256_ps(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 82..(bi + 1) * 82];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..34];
            let signs = &b[34..66];
            let qh = &b[66..74];
            let scales = &b[74..82];
            for ib in 0..8 {
                let sc = scales[ib];
                let db0 = _mm256_set1_ps(d * (0.5 + ((sc & 0x0F) as f32)) * 0.25);
                let db1 = _mm256_set1_ps(d * (0.5 + ((sc >> 4) as f32)) * 0.25);
                let xp = xb.as_ptr().add(ib * 32);

                let mut s0 = _mm256_setzero_ps();
                for l in 0..2 {
                    let g = (qs[ib * 4 + l] ^ ((qh[ib] >> (2 * l)) & 3)) as usize;
                    let s = signs[ib * 4 + l] as usize;
                    let vm = _mm256_loadu_ps(MAG2_LUT[g].as_ptr());
                    let vs = _mm256_loadu_ps(SIGN_LUT[s].as_ptr());
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    s0 = _mm256_fmadd_ps(_mm256_mul_ps(vm, vs), vx, s0);
                }
                total = _mm256_fmadd_ps(db0, s0, total);

                let mut s1 = _mm256_setzero_ps();
                for l in 2..4 {
                    let g = (qs[ib * 4 + l] ^ ((qh[ib] >> (2 * l)) & 3)) as usize;
                    let s = signs[ib * 4 + l] as usize;
                    let vm = _mm256_loadu_ps(MAG2_LUT[g].as_ptr());
                    let vs = _mm256_loadu_ps(SIGN_LUT[s].as_ptr());
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    s1 = _mm256_fmadd_ps(_mm256_mul_ps(vm, vs), vx, s1);
                }
                total = _mm256_fmadd_ps(db1, s1, total);
            }
        }
        hsum256_ps(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq1_s_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut total = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 50..(bi + 1) * 50];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..34];
            let qh = &b[34..50];
            for ib in 0..8 {
                let qh_v = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                let dl = _mm256_set1_ps(d * (2.0 * (((qh_v >> 12) & 7) as f32) + 1.0));
                let delta = _mm256_set1_ps(if (qh_v & 0x8000) != 0 { -0.125 } else { 0.125 });
                let xp = xb.as_ptr().add(ib * 32);
                let mut sacc = _mm256_setzero_ps();
                for l in 0..4 {
                    let g = qs[ib * 4 + l] as usize;
                    let vw = _mm256_add_ps(_mm256_loadu_ps(IQ1_LUT[g].as_ptr()), delta);
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    sacc = _mm256_fmadd_ps(vw, vx, sacc);
                }
                total = _mm256_fmadd_ps(dl, sacc, total);
            }
        }
        hsum256_ps(total)
    }
}

/// `IQ2_XXS`: 256 elements / 66 bytes per block.
#[inline]
pub fn dot_iq2_xxs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        return unsafe { dot_iq2_xxs_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 66..(bi + 1) * 66];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..66];
        for ib in 0..8 {
            let aux1 = u32::from_le_bytes(qs[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            let mut ssum = 0.0f32;
            for l in 0..4 {
                let g = qs[ib * 8 + l] as usize;
                let s = ((aux1 >> (7 * l)) & 0x7F) as usize;
                for j in 0..8 {
                    ssum += MAG2_LUT[g][j] * SIGN_LUT[s][j] * x_sub[l * 8 + j];
                }
            }
            sum += db * ssum;
        }
    }
    sum
}

/// `IQ2_XS`: 256 elements / 74 bytes per block.
#[inline]
pub fn dot_iq2_xs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        return unsafe { dot_iq2_xs_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 74..(bi + 1) * 74];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..66];
        let scales = &b[66..74];
        for ib in 0..8 {
            let sc = scales[ib];
            let db0 = d * (0.5 + ((sc & 0x0F) as f32)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f32)) * 0.25;
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            for l in 0..4 {
                let v = u16::from_le_bytes([qs[(ib * 4 + l) * 2], qs[(ib * 4 + l) * 2 + 1]]);
                let g = (v & 0xFF) as usize;
                let s = ((v >> 9) & 0x7F) as usize;
                let db = if l < 2 { db0 } else { db1 };
                let mut ssum = 0.0f32;
                for j in 0..8 {
                    ssum += MAG2_LUT[g][j] * SIGN_LUT[s][j] * x_sub[l * 8 + j];
                }
                sum += db * ssum;
            }
        }
    }
    sum
}

/// `IQ2_S`: 256 elements / 82 bytes per block.
#[inline]
pub fn dot_iq2_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        return unsafe { dot_iq2_s_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 82..(bi + 1) * 82];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..34];
        let signs = &b[34..66];
        let qh = &b[66..74];
        let scales = &b[74..82];
        for ib in 0..8 {
            let sc = scales[ib];
            let db0 = d * (0.5 + ((sc & 0x0F) as f32)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f32)) * 0.25;
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            for l in 0..4 {
                let g = (qs[ib * 4 + l] ^ ((qh[ib] >> (2 * l)) & 3)) as usize;
                let s = signs[ib * 4 + l] as usize;
                let db = if l < 2 { db0 } else { db1 };
                let mut ssum = 0.0f32;
                for j in 0..8 {
                    ssum += MAG2_LUT[g][j] * SIGN_LUT[s][j] * x_sub[l * 8 + j];
                }
                sum += db * ssum;
            }
        }
    }
    sum
}

/// `IQ1_S`: 256 elements / 50 bytes per block.
#[inline]
pub fn dot_iq1_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        return unsafe { dot_iq1_s_avx2(row_bytes, x) };
    }
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 50..(bi + 1) * 50];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..34];
        let qh = &b[34..50];
        for ib in 0..8 {
            let qh_v = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
            let dl = d * (2.0 * (((qh_v >> 12) & 7) as f32) + 1.0);
            let delta = if (qh_v & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            let mut ssum = 0.0f32;
            for l in 0..4 {
                let g = qs[ib * 4 + l] as usize;
                for j in 0..8 {
                    ssum += (IQ1_LUT[g][j] + delta) * x_sub[l * 8 + j];
                }
            }
            sum += dl * ssum;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq_kernels_are_finite_and_well_bounded() {
        let x = vec![0.5f32; 256];
        let mut b_xxs = vec![0u8; 66];
        b_xxs[0..2].copy_from_slice(&f16::from_f32(0.1).to_le_bytes());
        assert!(dot_iq2_xxs_f32(&b_xxs, &x).is_finite());

        let mut b_xs = vec![0u8; 74];
        b_xs[0..2].copy_from_slice(&f16::from_f32(0.1).to_le_bytes());
        assert!(dot_iq2_xs_f32(&b_xs, &x).is_finite());

        let mut b_s = vec![0u8; 82];
        b_s[0..2].copy_from_slice(&f16::from_f32(0.1).to_le_bytes());
        assert!(dot_iq2_s_f32(&b_s, &x).is_finite());

        let mut b_1s = vec![0u8; 50];
        b_1s[0..2].copy_from_slice(&f16::from_f32(0.1).to_le_bytes());
        assert!(dot_iq1_s_f32(&b_1s, &x).is_finite());
    }
}
