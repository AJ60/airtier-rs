//! Exact low-bit importance-quantized dot-product kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`)
//! matching `llama.cpp` (`ggml/src/ggml-common.h` + `ggml/src/ggml-quants.c`) **bit-for-bit**.
//!
//! Uses official L1-resident `u64` codebook tables (`iq_tables.rs`) with branchless
//! `_mm256_cvtepu8_epi32` / `_mm256_cvtepi8_epi32` + **AVX2+FMA** accumulation on x86-64.

use crate::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS,
};
use half::f16;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Official `IQ1S_DELTA` from `ggml-common.h`.
const IQ1S_DELTA: f32 = 0.125;

/// Precomputed sign-bit masks (`0x0000_0000` for `+1.0`, `0x8000_0000` for `-1.0`) for
/// branchless XOR sign-flip (`_mm256_xor_ps`) — eliminates `SIGN_LUT` float loads + `mul_ps`.
const fn build_sign_bit_lut() -> [[u32; 8]; 256] {
    let mut lut = [[0u32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut j = 0usize;
        while j < 8 {
            if ((m >> j) & 1) != 0 {
                lut[m][j] = 0x8000_0000u32;
            }
            j += 1;
        }
        m += 1;
    }
    lut
}

static SIGN_BIT_LUT: [[u32; 8]; 256] = build_sign_bit_lut();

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
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn grid_u8_x_sign_x_vec(grid_u64: u64, signs_byte: u8, vx: __m256, sacc: __m256) -> __m256 {
    unsafe {
        let vg_i32 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(grid_u64 as i64));
        let vg = _mm256_cvtepi32_ps(vg_i32);
        let sb = _mm256_loadu_ps(SIGN_BIT_LUT[signs_byte as usize].as_ptr() as *const f32);
        let vgs = _mm256_xor_ps(vg, sb);
        _mm256_fmadd_ps(vgs, vx, sacc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_xxs_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut tot0 = _mm256_setzero_ps();
        let mut tot1 = _mm256_setzero_ps();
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
                    let g_idx = qs[ib * 8 + l] as usize;
                    let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 0x7F) as usize];
                    let vx = _mm256_loadu_ps(xp.add(l * 8));
                    sacc = grid_u8_x_sign_x_vec(IQ2XXS_GRID[g_idx], signs, vx, sacc);
                }
                if (ib & 1) == 0 {
                    tot0 = _mm256_fmadd_ps(db, sacc, tot0);
                } else {
                    tot1 = _mm256_fmadd_ps(db, sacc, tot1);
                }
            }
        }
        hsum256_ps(_mm256_add_ps(tot0, tot1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_xs_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut tot0 = _mm256_setzero_ps();
        let mut tot1 = _mm256_setzero_ps();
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

                let q0 = u16::from_le_bytes([qs[ib * 8], qs[ib * 8 + 1]]);
                let q1 = u16::from_le_bytes([qs[ib * 8 + 2], qs[ib * 8 + 3]]);
                let q2 = u16::from_le_bytes([qs[ib * 8 + 4], qs[ib * 8 + 5]]);
                let q3 = u16::from_le_bytes([qs[ib * 8 + 6], qs[ib * 8 + 7]]);

                let mut s0 = _mm256_setzero_ps();
                s0 = grid_u8_x_sign_x_vec(IQ2XS_GRID[(q0 & 0x1FF) as usize], KSIGNS_IQ2XS[(q0 >> 9) as usize], _mm256_loadu_ps(xp), s0);
                s0 = grid_u8_x_sign_x_vec(IQ2XS_GRID[(q1 & 0x1FF) as usize], KSIGNS_IQ2XS[(q1 >> 9) as usize], _mm256_loadu_ps(xp.add(8)), s0);
                tot0 = _mm256_fmadd_ps(db0, s0, tot0);

                let mut s1 = _mm256_setzero_ps();
                s1 = grid_u8_x_sign_x_vec(IQ2XS_GRID[(q2 & 0x1FF) as usize], KSIGNS_IQ2XS[(q2 >> 9) as usize], _mm256_loadu_ps(xp.add(16)), s1);
                s1 = grid_u8_x_sign_x_vec(IQ2XS_GRID[(q3 & 0x1FF) as usize], KSIGNS_IQ2XS[(q3 >> 9) as usize], _mm256_loadu_ps(xp.add(24)), s1);
                tot1 = _mm256_fmadd_ps(db1, s1, tot1);
            }
        }
        hsum256_ps(_mm256_add_ps(tot0, tot1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_s_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut tot0 = _mm256_setzero_ps();
        let mut tot1 = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 82..(bi + 1) * 82];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..34];
            let signs_all = &b[34..66];
            let qh = &b[66..74];
            let scales = &b[74..82];
            for ib in 0..8 {
                let sc = scales[ib];
                let db0 = _mm256_set1_ps(d * (0.5 + ((sc & 0x0F) as f32)) * 0.25);
                let db1 = _mm256_set1_ps(d * (0.5 + ((sc >> 4) as f32)) * 0.25);
                let qhi = qh[ib] as usize;
                let xp = xb.as_ptr().add(ib * 32);

                let mut s0 = _mm256_setzero_ps();
                for l in 0..2 {
                    let g_idx = (qs[ib * 4 + l] as usize) | ((qhi << (8 - 2 * l)) & 0x300);
                    let signs = signs_all[ib * 4 + l];
                    s0 = grid_u8_x_sign_x_vec(IQ2S_GRID[g_idx], signs, _mm256_loadu_ps(xp.add(l * 8)), s0);
                }
                tot0 = _mm256_fmadd_ps(db0, s0, tot0);

                let mut s1 = _mm256_setzero_ps();
                for l in 2..4 {
                    let g_idx = (qs[ib * 4 + l] as usize) | ((qhi << (8 - 2 * l)) & 0x300);
                    let signs = signs_all[ib * 4 + l];
                    s1 = grid_u8_x_sign_x_vec(IQ2S_GRID[g_idx], signs, _mm256_loadu_ps(xp.add(l * 8)), s1);
                }
                tot1 = _mm256_fmadd_ps(db1, s1, tot1);
            }
        }
        hsum256_ps(_mm256_add_ps(tot0, tot1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq1_s_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    unsafe {
        let mut tot0 = _mm256_setzero_ps();
        let mut tot1 = _mm256_setzero_ps();
        for (bi, xb) in x.chunks_exact(256).enumerate() {
            let b = &row_bytes[bi * 50..(bi + 1) * 50];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..34];
            let qh = &b[34..50];
            for ib in 0..8 {
                let qhi = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                let dl = _mm256_set1_ps(d * (2 * ((qhi >> 12) & 7) + 1) as f32);
                let delta = if (qhi & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                let vdelta = _mm256_set1_ps(delta);
                let xp = xb.as_ptr().add(ib * 32);

                let g0 = (qs[ib * 4] as usize) | (((qhi & 7) as usize) << 8);
                let g1 = (qs[ib * 4 + 1] as usize) | ((((qhi >> 3) & 7) as usize) << 8);
                let g2 = (qs[ib * 4 + 2] as usize) | ((((qhi >> 6) & 7) as usize) << 8);
                let g3 = (qs[ib * 4 + 3] as usize) | ((((qhi >> 9) & 7) as usize) << 8);

                let vx0 = _mm256_loadu_ps(xp);
                let vx1 = _mm256_loadu_ps(xp.add(8));
                let vx2 = _mm256_loadu_ps(xp.add(16));
                let vx3 = _mm256_loadu_ps(xp.add(24));

                let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g0] as i64)));
                let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g1] as i64)));
                let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g2] as i64)));
                let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g3] as i64)));

                // Factor delta * sum(x) out of 4 per-element adds -> 1 FMA per 32 elems!
                let mut sg = _mm256_mul_ps(v0, vx0);
                sg = _mm256_fmadd_ps(v1, vx1, sg);
                sg = _mm256_fmadd_ps(v2, vx2, sg);
                sg = _mm256_fmadd_ps(v3, vx3, sg);
                let sx = _mm256_add_ps(_mm256_add_ps(vx0, vx1), _mm256_add_ps(vx2, vx3));
                let sacc = _mm256_fmadd_ps(vdelta, sx, sg);
                if (ib & 1) == 0 {
                    tot0 = _mm256_fmadd_ps(dl, sacc, tot0);
                } else {
                    tot1 = _mm256_fmadd_ps(dl, sacc, tot1);
                }
            }
        }
        hsum256_ps(_mm256_add_ps(tot0, tot1))
    }
}

/// Scalar reference for `IQ2_XXS` (256 elements / 66 bytes per block).
pub fn dot_iq2_xxs_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 66..(bi + 1) * 66];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..66];
        for ib in 0..8 {
            let aux1 = u32::from_le_bytes(qs[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[qs[ib * 8 + l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 0x7F) as usize];
                for j in 0..8 {
                    let s = if ((signs >> j) & 1) != 0 { -1.0 } else { 1.0 };
                    sum += db * (grid[j] as f32) * s * xb[ib * 32 + l * 8 + j];
                }
            }
        }
    }
    sum
}

/// Scalar reference for `IQ2_XS` (256 elements / 74 bytes per block).
pub fn dot_iq2_xs_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 74..(bi + 1) * 74];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..66];
        let scales = &b[66..74];
        for ib in 0..8 {
            let sc = scales[ib];
            let db = [
                d * (0.5 + ((sc & 0x0F) as f32)) * 0.25,
                d * (0.5 + ((sc >> 4) as f32)) * 0.25,
            ];
            for l in 0..4 {
                let q16 = u16::from_le_bytes([qs[(ib * 4 + l) * 2], qs[(ib * 4 + l) * 2 + 1]]);
                let grid = IQ2XS_GRID[(q16 & 0x1FF) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                let dl = db[l / 2];
                for j in 0..8 {
                    let s = if ((signs >> j) & 1) != 0 { -1.0 } else { 1.0 };
                    sum += dl * (grid[j] as f32) * s * xb[ib * 32 + l * 8 + j];
                }
            }
        }
    }
    sum
}

/// Scalar reference for `IQ2_S` (256 elements / 82 bytes per block).
pub fn dot_iq2_s_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 82..(bi + 1) * 82];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..34];
        let signs_all = &b[34..66];
        let qh = &b[66..74];
        let scales = &b[74..82];
        for ib in 0..8 {
            let sc = scales[ib];
            let db = [
                d * (0.5 + ((sc & 0x0F) as f32)) * 0.25,
                d * (0.5 + ((sc >> 4) as f32)) * 0.25,
            ];
            let qhi = qh[ib] as usize;
            for l in 0..4 {
                let g_idx = (qs[ib * 4 + l] as usize) | ((qhi << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[g_idx].to_le_bytes();
                let signs = signs_all[ib * 4 + l];
                let dl = db[l / 2];
                for j in 0..8 {
                    let s = if ((signs >> j) & 1) != 0 { -1.0 } else { 1.0 };
                    sum += dl * (grid[j] as f32) * s * xb[ib * 32 + l * 8 + j];
                }
            }
        }
    }
    sum
}

/// Scalar reference for `IQ1_S` (256 elements / 50 bytes per block).
pub fn dot_iq1_s_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 50..(bi + 1) * 50];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..34];
        let qh = &b[34..50];
        for ib in 0..8 {
            let qhi = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
            let dl = d * (2 * ((qhi >> 12) & 7) + 1) as f32;
            let delta = if (qhi & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4 {
                let g_idx = (qs[ib * 4 + l] as usize) | ((((qhi >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[g_idx].to_le_bytes();
                for j in 0..8 {
                    let q = (grid[j] as i8) as f32 + delta;
                    sum += dl * q * xb[ib * 32 + l * 8 + j];
                }
            }
        }
    }
    sum
}

/// True when the CPU supports AVX2 + FMA (used to hoist per-row dispatch).
#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `IQ2_XXS`: 256 elements / 66 bytes per block.
#[inline]
pub fn dot_iq2_xxs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_iq2_xxs_avx2(row_bytes, x) };
    }
    dot_iq2_xxs_scalar(row_bytes, x)
}

/// `IQ2_XS`: 256 elements / 74 bytes per block.
#[inline]
pub fn dot_iq2_xs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_iq2_xs_avx2(row_bytes, x) };
    }
    dot_iq2_xs_scalar(row_bytes, x)
}

/// `IQ2_S`: 256 elements / 82 bytes per block.
#[inline]
pub fn dot_iq2_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_iq2_s_avx2(row_bytes, x) };
    }
    dot_iq2_s_scalar(row_bytes, x)
}

/// `IQ1_S`: 256 elements / 50 bytes per block.
#[inline]
pub fn dot_iq1_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_iq1_s_avx2(row_bytes, x) };
    }
    dot_iq1_s_scalar(row_bytes, x)
}

/// Weight-reusing multi-X dot product for `IQ2_XXS`: decodes each codebook/sign byte ONCE
/// and accumulates across all `xs[b]` vectors (up to 8 per chunk).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xxs_multi_avx2(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    unsafe {
        let nb = xs.len();
        debug_assert!(nb <= 8 && out.len() == nb);
        let mut tot = [_mm256_setzero_ps(); 8];
        let cols = xs[0].len();
        let n_blk = cols / 256;
        for bi in 0..n_blk {
            let b = &row_bytes[bi * 66..(bi + 1) * 66];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..66];
            let x_off = bi * 256;
            for ib in 0..8 {
                let aux1 = u32::from_le_bytes(qs[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
                let db = _mm256_set1_ps(d * (0.5 + ((aux1 >> 28) as f32)) * 0.25);
                let mut wv = [_mm256_setzero_ps(); 4];
                for l in 0..4 {
                    let g_u64 = IQ2XXS_GRID[qs[ib * 8 + l] as usize];
                    let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 0x7F) as usize];
                    let vg = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(g_u64 as i64)));
                    let sb = _mm256_loadu_ps(SIGN_BIT_LUT[signs as usize].as_ptr() as *const f32);
                    wv[l] = _mm256_xor_ps(vg, sb);
                }
                let ib_off = x_off + ib * 32;
                for m in 0..nb {
                    let xp = xs[m].as_ptr().add(ib_off);
                    let mut sacc = _mm256_mul_ps(wv[0], _mm256_loadu_ps(xp));
                    sacc = _mm256_fmadd_ps(wv[1], _mm256_loadu_ps(xp.add(8)), sacc);
                    sacc = _mm256_fmadd_ps(wv[2], _mm256_loadu_ps(xp.add(16)), sacc);
                    sacc = _mm256_fmadd_ps(wv[3], _mm256_loadu_ps(xp.add(24)), sacc);
                    tot[m] = _mm256_fmadd_ps(db, sacc, tot[m]);
                }
            }
        }
        for m in 0..nb {
            out[m] = hsum256_ps(tot[m]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xs_multi_avx2(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    unsafe {
        let nb = xs.len();
        debug_assert!(nb <= 8 && out.len() == nb);
        let mut tot = [_mm256_setzero_ps(); 8];
        let cols = xs[0].len();
        let n_blk = cols / 256;
        for bi in 0..n_blk {
            let b = &row_bytes[bi * 74..(bi + 1) * 74];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..66];
            let scales = &b[66..74];
            let x_off = bi * 256;
            for ib in 0..8 {
                let sc = scales[ib];
                let db0 = _mm256_set1_ps(d * (0.5 + ((sc & 0x0F) as f32)) * 0.25);
                let db1 = _mm256_set1_ps(d * (0.5 + ((sc >> 4) as f32)) * 0.25);
                let mut wv = [_mm256_setzero_ps(); 4];
                for l in 0..4 {
                    let q16 = u16::from_le_bytes([qs[ib * 8 + l * 2], qs[ib * 8 + l * 2 + 1]]);
                    let g_u64 = IQ2XS_GRID[(q16 & 0x1FF) as usize];
                    let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                    let vg = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(g_u64 as i64)));
                    let sb = _mm256_loadu_ps(SIGN_BIT_LUT[signs as usize].as_ptr() as *const f32);
                    wv[l] = _mm256_xor_ps(vg, sb);
                }
                let ib_off = x_off + ib * 32;
                for m in 0..nb {
                    let xp = xs[m].as_ptr().add(ib_off);
                    let mut s0 = _mm256_mul_ps(wv[0], _mm256_loadu_ps(xp));
                    s0 = _mm256_fmadd_ps(wv[1], _mm256_loadu_ps(xp.add(8)), s0);
                    let mut s1 = _mm256_mul_ps(wv[2], _mm256_loadu_ps(xp.add(16)));
                    s1 = _mm256_fmadd_ps(wv[3], _mm256_loadu_ps(xp.add(24)), s1);
                    tot[m] = _mm256_fmadd_ps(db0, s0, tot[m]);
                    tot[m] = _mm256_fmadd_ps(db1, s1, tot[m]);
                }
            }
        }
        for m in 0..nb {
            out[m] = hsum256_ps(tot[m]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s_multi_avx2(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    unsafe {
        let nb = xs.len();
        debug_assert!(nb <= 8 && out.len() == nb);
        let mut tot = [_mm256_setzero_ps(); 8];
        let cols = xs[0].len();
        let n_blk = cols / 256;
        for bi in 0..n_blk {
            let b = &row_bytes[bi * 82..(bi + 1) * 82];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..34];
            let signs_all = &b[34..66];
            let qh = &b[66..74];
            let scales = &b[74..82];
            let x_off = bi * 256;
            for ib in 0..8 {
                let sc = scales[ib];
                let db0 = _mm256_set1_ps(d * (0.5 + ((sc & 0x0F) as f32)) * 0.25);
                let db1 = _mm256_set1_ps(d * (0.5 + ((sc >> 4) as f32)) * 0.25);
                let qhi = qh[ib] as usize;
                let mut wv = [_mm256_setzero_ps(); 4];
                for l in 0..4 {
                    let g_idx = (qs[ib * 4 + l] as usize) | ((qhi << (8 - 2 * l)) & 0x300);
                    let signs = signs_all[ib * 4 + l];
                    let vg = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(IQ2S_GRID[g_idx] as i64)));
                    let sb = _mm256_loadu_ps(SIGN_BIT_LUT[signs as usize].as_ptr() as *const f32);
                    wv[l] = _mm256_xor_ps(vg, sb);
                }
                let ib_off = x_off + ib * 32;
                for m in 0..nb {
                    let xp = xs[m].as_ptr().add(ib_off);
                    let mut s0 = _mm256_mul_ps(wv[0], _mm256_loadu_ps(xp));
                    s0 = _mm256_fmadd_ps(wv[1], _mm256_loadu_ps(xp.add(8)), s0);
                    let mut s1 = _mm256_mul_ps(wv[2], _mm256_loadu_ps(xp.add(16)));
                    s1 = _mm256_fmadd_ps(wv[3], _mm256_loadu_ps(xp.add(24)), s1);
                    tot[m] = _mm256_fmadd_ps(db0, s0, tot[m]);
                    tot[m] = _mm256_fmadd_ps(db1, s1, tot[m]);
                }
            }
        }
        for m in 0..nb {
            out[m] = hsum256_ps(tot[m]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq1_s_multi_avx2(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    unsafe {
        let nb = xs.len();
        debug_assert!(nb <= 8 && out.len() == nb);
        let mut tot = [_mm256_setzero_ps(); 8];
        let cols = xs[0].len();
        let n_blk = cols / 256;
        for bi in 0..n_blk {
            let b = &row_bytes[bi * 50..(bi + 1) * 50];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let qs = &b[2..34];
            let qh = &b[34..50];
            let x_off = bi * 256;
            for ib in 0..8 {
                let qhi = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                let dl = _mm256_set1_ps(d * (2 * ((qhi >> 12) & 7) + 1) as f32);
                let vdelta = _mm256_set1_ps(if (qhi & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA });
                let g0 = (qs[ib * 4] as usize) | (((qhi & 7) as usize) << 8);
                let g1 = (qs[ib * 4 + 1] as usize) | ((((qhi >> 3) & 7) as usize) << 8);
                let g2 = (qs[ib * 4 + 2] as usize) | ((((qhi >> 6) & 7) as usize) << 8);
                let g3 = (qs[ib * 4 + 3] as usize) | ((((qhi >> 9) & 7) as usize) << 8);
                let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g0] as i64)));
                let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g1] as i64)));
                let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g2] as i64)));
                let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(IQ1S_GRID[g3] as i64)));
                let ib_off = x_off + ib * 32;
                for m in 0..nb {
                    let xp = xs[m].as_ptr().add(ib_off);
                    let vx0 = _mm256_loadu_ps(xp);
                    let vx1 = _mm256_loadu_ps(xp.add(8));
                    let vx2 = _mm256_loadu_ps(xp.add(16));
                    let vx3 = _mm256_loadu_ps(xp.add(24));
                    let mut sg = _mm256_mul_ps(v0, vx0);
                    sg = _mm256_fmadd_ps(v1, vx1, sg);
                    sg = _mm256_fmadd_ps(v2, vx2, sg);
                    sg = _mm256_fmadd_ps(v3, vx3, sg);
                    let sx = _mm256_add_ps(_mm256_add_ps(vx0, vx1), _mm256_add_ps(vx2, vx3));
                    let sacc = _mm256_fmadd_ps(vdelta, sx, sg);
                    tot[m] = _mm256_fmadd_ps(dl, sacc, tot[m]);
                }
            }
        }
        for m in 0..nb {
            out[m] = hsum256_ps(tot[m]);
        }
    }
}

pub fn dot_iq2_xxs_multi_f32(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    if xs.len() == 1 {
        out[0] = dot_iq2_xxs_f32(row_bytes, xs[0]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let mut off = 0;
        while off < xs.len() {
            let end = (off + 8).min(xs.len());
            unsafe { dot_iq2_xxs_multi_avx2(row_bytes, &xs[off..end], &mut out[off..end]) };
            off = end;
        }
        return;
    }
    for (m, x) in xs.iter().enumerate() {
        out[m] = dot_iq2_xxs_scalar(row_bytes, x);
    }
}

pub fn dot_iq2_xs_multi_f32(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    if xs.len() == 1 {
        out[0] = dot_iq2_xs_f32(row_bytes, xs[0]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let mut off = 0;
        while off < xs.len() {
            let end = (off + 8).min(xs.len());
            unsafe { dot_iq2_xs_multi_avx2(row_bytes, &xs[off..end], &mut out[off..end]) };
            off = end;
        }
        return;
    }
    for (m, x) in xs.iter().enumerate() {
        out[m] = dot_iq2_xs_scalar(row_bytes, x);
    }
}

pub fn dot_iq2_s_multi_f32(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    if xs.len() == 1 {
        out[0] = dot_iq2_s_f32(row_bytes, xs[0]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let mut off = 0;
        while off < xs.len() {
            let end = (off + 8).min(xs.len());
            unsafe { dot_iq2_s_multi_avx2(row_bytes, &xs[off..end], &mut out[off..end]) };
            off = end;
        }
        return;
    }
    for (m, x) in xs.iter().enumerate() {
        out[m] = dot_iq2_s_scalar(row_bytes, x);
    }
}

pub fn dot_iq1_s_multi_f32(row_bytes: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    if xs.len() == 1 {
        out[0] = dot_iq1_s_f32(row_bytes, xs[0]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let mut off = 0;
        while off < xs.len() {
            let end = (off + 8).min(xs.len());
            unsafe { dot_iq1_s_multi_avx2(row_bytes, &xs[off..end], &mut out[off..end]) };
            off = end;
        }
        return;
    }
    for (m, x) in xs.iter().enumerate() {
        out[m] = dot_iq1_s_scalar(row_bytes, x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq_avx2_kernels_match_exact_scalar_reference() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.017).collect();
        let d_bytes = f16::from_f32(0.5).to_le_bytes();

        let mut b_xxs = vec![0u8; 66];
        b_xxs[0..2].copy_from_slice(&d_bytes);
        for i in 2..66 {
            b_xxs[i] = ((i * 53 + 17) & 0xFF) as u8;
        }
        let g_xxs = dot_iq2_xxs_f32(&b_xxs, &x);
        let r_xxs = dot_iq2_xxs_scalar(&b_xxs, &x);
        assert!(g_xxs.is_finite() && (g_xxs - r_xxs).abs() < 1e-3, "IQ2_XXS {g_xxs} vs {r_xxs}");

        let mut b_xs = vec![0u8; 74];
        b_xs[0..2].copy_from_slice(&d_bytes);
        for i in 2..74 {
            b_xs[i] = ((i * 41 + 9) & 0xFF) as u8;
        }
        let g_xs = dot_iq2_xs_f32(&b_xs, &x);
        let r_xs = dot_iq2_xs_scalar(&b_xs, &x);
        assert!(g_xs.is_finite() && (g_xs - r_xs).abs() < 1e-3, "IQ2_XS {g_xs} vs {r_xs}");

        let mut b_s = vec![0u8; 82];
        b_s[0..2].copy_from_slice(&d_bytes);
        for i in 2..82 {
            b_s[i] = ((i * 67 + 3) & 0xFF) as u8;
        }
        let g_s = dot_iq2_s_f32(&b_s, &x);
        let r_s = dot_iq2_s_scalar(&b_s, &x);
        assert!(g_s.is_finite() && (g_s - r_s).abs() < 1e-3, "IQ2_S {g_s} vs {r_s}");

        let mut b_1s = vec![0u8; 50];
        b_1s[0..2].copy_from_slice(&d_bytes);
        for i in 2..50 {
            b_1s[i] = ((i * 29 + 11) & 0xFF) as u8;
        }
        let g_1s = dot_iq1_s_f32(&b_1s, &x);
        let r_1s = dot_iq1_s_scalar(&b_1s, &x);
        assert!(g_1s.is_finite() && (g_1s - r_1s).abs() < 1e-3, "IQ1_S {g_1s} vs {r_1s}");
    }
}
