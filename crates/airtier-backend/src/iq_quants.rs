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

/// Compact 2 KiB sign-mask LUT mapping an 8-bit sign mask to packed `+1`/`-1` `i8` bytes
/// for `_mm256_sign_epi8` (4x smaller than `SIGN_BIT_LUT` -> keeps L1d free for grids + `x`).
const fn build_signs_u64_lut() -> [u64; 256] {
    let mut lut = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut word = 0u64;
        let mut j = 0usize;
        while j < 8 {
            let b: u8 = if ((m >> j) & 1) != 0 { 0xFFu8 } else { 1u8 };
            word |= (b as u64) << (j * 8);
            j += 1;
        }
        lut[m] = word;
        m += 1;
    }
    lut
}

static SIGNS_U64_LUT: [u64; 256] = build_signs_u64_lut();

/// Pure-register AVX2 expansion of 4 packed sign-mask bytes (`s_packed` LE `u32`) into 32
/// bytes of `0x01` (`+1`) / `0xFF` (`-1`) for `_mm256_sign_epi8` — zero `SIGNS_U64_LUT` loads.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn expand_signs_32_avx2(
    s_packed: i32,
    shuf: __m256i,
    bit_mask: __m256i,
    ones: __m256i,
) -> __m256i {
    let rep = _mm256_shuffle_epi8(_mm256_set1_epi32(s_packed), shuf);
    let masked = _mm256_and_si256(rep, bit_mask);
    _mm256_or_si256(_mm256_cmpeq_epi8(masked, bit_mask), ones)
}

/// Pre-quantized `Q8_K`-like activation row (256-element super-blocks, `qs` in `[-127, 127]`
/// so `_mm256_sign_epi8` never wraps on `-128`, plus exact `bsums` per 16 elements).
pub struct Q8KRow {
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    pub bsums: Vec<i16>,
}

impl Q8KRow {
    /// Allocate an empty reusable row (no heap allocation until first `quantize_row_q8_k_into`).
    pub fn empty() -> Self {
        Self {
            d: Vec::new(),
            qs: Vec::new(),
            bsums: Vec::new(),
        }
    }

    /// Pre-allocate capacity for `cols` elements so steady-state quantization allocates zero times.
    pub fn with_capacity_cols(cols: usize) -> Self {
        let nb = cols / 256;
        Self {
            d: Vec::with_capacity(nb),
            qs: Vec::with_capacity(nb * 256),
            bsums: Vec::with_capacity(nb * 16),
        }
    }
}

/// Fast AVX2 `Q8_K` activation quantizer (256-element super-blocks, `qs` in `[-127, 127]`,
/// exact `bsums` per 16 elements). Cuts `Nemochonk` sequential `q8` quantization from
/// ~0.17 ms/layer (~4.8 ms/tok) down to <0.03 ms/layer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_k_into_avx2(x: &[f32], dst: &mut Q8KRow) {
    unsafe {
        let nb = x.len() / 256;
        dst.d.clear();
        dst.d.reserve(nb);
        dst.qs.resize(nb * 256, 0);
        dst.bsums.resize(nb * 16, 0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let vmin = _mm256_set1_ps(-127.0);
        let vmax = _mm256_set1_ps(127.0);
        let ones16 = _mm_set1_epi16(1);

        let xp = x.as_ptr();
        let qp = dst.qs.as_mut_ptr();
        let bp = dst.bsums.as_mut_ptr();

        for bi in 0..nb {
            let xb = xp.add(bi * 256);
            let mut m0 = _mm256_setzero_ps();
            let mut m1 = _mm256_setzero_ps();
            let mut m2 = _mm256_setzero_ps();
            let mut m3 = _mm256_setzero_ps();
            for j in (0..256).step_by(32) {
                let a0 = _mm256_and_ps(_mm256_loadu_ps(xb.add(j)), abs_mask);
                let a1 = _mm256_and_ps(_mm256_loadu_ps(xb.add(j + 8)), abs_mask);
                let a2 = _mm256_and_ps(_mm256_loadu_ps(xb.add(j + 16)), abs_mask);
                let a3 = _mm256_and_ps(_mm256_loadu_ps(xb.add(j + 24)), abs_mask);
                m0 = _mm256_max_ps(m0, a0);
                m1 = _mm256_max_ps(m1, a1);
                m2 = _mm256_max_ps(m2, a2);
                m3 = _mm256_max_ps(m3, a3);
            }
            let mmax = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
            let hi = _mm256_extractf128_ps(mmax, 1);
            let lo = _mm256_castps256_ps128(mmax);
            let s1 = _mm_max_ps(lo, hi);
            let s2 = _mm_max_ps(s1, _mm_movehdup_ps(s1));
            let s3 = _mm_max_ps(s2, _mm_movehl_ps(s2, s2));
            let amax = _mm_cvtss_f32(s3);

            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            dst.d.push(scale);

            let vinv = _mm256_set1_ps(inv);
            let q_dst = qp.add(bi * 256);
            let b_dst = bp.add(bi * 16);

            for g in 0..16 {
                let v0 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(g * 16)), vinv);
                let v1 = _mm256_mul_ps(_mm256_loadu_ps(xb.add(g * 16 + 8)), vinv);
                let r0 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        vmin,
                    ),
                    vmax,
                );
                let r1 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        vmin,
                    ),
                    vmax,
                );
                let i0 = _mm256_cvtps_epi32(r0);
                let i1 = _mm256_cvtps_epi32(r1);
                let p16_lo = _mm_packs_epi32(
                    _mm256_castsi256_si128(i0),
                    _mm256_extracti128_si256(i0, 1),
                );
                let p16_hi = _mm_packs_epi32(
                    _mm256_castsi256_si128(i1),
                    _mm256_extracti128_si256(i1, 1),
                );
                let p8 = _mm_packs_epi16(p16_lo, p16_hi);
                _mm_storeu_si128(q_dst.add(g * 16) as *mut __m128i, p8);

                let sum16 = _mm_add_epi16(p16_lo, p16_hi);
                let sum32 = _mm_madd_epi16(sum16, ones16);
                let sum64 = _mm_add_epi32(sum32, _mm_shuffle_epi32(sum32, 0b01_00_11_10));
                let sum_s = _mm_add_epi32(sum64, _mm_shuffle_epi32(sum64, 0b00_00_00_01));
                *b_dst.add(g) = _mm_cvtsi128_si32(sum_s) as i16;
            }
        }
    }
}

/// Quantize an `f32` activation vector (`cols % 256 == 0`) into a reusable `Q8KRow` buffer.
pub fn quantize_row_q8_k_into(x: &[f32], dst: &mut Q8KRow) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            quantize_row_q8_k_into_avx2(x, dst);
        }
        return;
    }
    quantize_row_q8_k_into_scalar(x, dst);
}

fn quantize_row_q8_k_into_scalar(x: &[f32], dst: &mut Q8KRow) {
    let nb = x.len() / 256;
    dst.d.clear();
    dst.d.reserve(nb);
    dst.qs.resize(nb * 256, 0);
    dst.bsums.resize(nb * 16, 0);
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        dst.d.push(scale);
        let q_dst = &mut dst.qs[bi * 256..(bi + 1) * 256];
        let b_dst = &mut dst.bsums[bi * 16..(bi + 1) * 16];
        for (g, (xc, qc)) in xb.chunks_exact(16).zip(q_dst.chunks_exact_mut(16)).enumerate() {
            let mut s = 0i32;
            for j in 0..16 {
                let q = (xc[j] * inv).round().clamp(-127.0, 127.0) as i8;
                qc[j] = q;
                s += q as i32;
            }
            b_dst[g] = s as i16;
        }
    }
}

/// Quantize an `f32` activation vector (`cols % 256 == 0`) once for reuse across all matrix rows.
pub fn quantize_row_q8_k(x: &[f32]) -> Q8KRow {
    let mut row = Q8KRow::with_capacity_cols(x.len());
    quantize_row_q8_k_into(x, &mut row);
    row
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    unsafe {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b00_00_00_01));
        _mm_cvtsi128_si32(s32)
    }
}

/// Exact integer AVX2 multi-X `Q2_0 x Q8_K` dot product: unpacks each 64-elem `Q2_0` block ONCE
/// and reuses it across `ys.len()` activation vectors simultaneously (dramatic prefill & speculative
/// verification speedup on CPU-tier `Q2_0` models like `Ternary-Bonsai-2.5-27B`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q2_0_q8_k_multi_avx2(row_bytes: &[u8], ys: &[Q8KRow], out: &mut [f32]) {
    unsafe {
        let m_cnt = ys.len();
        if m_cnt == 0 {
            return;
        }
        debug_assert!(out.len() >= m_cnt);
        let mask3 = _mm_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        for (chunk_idx, y_chunk) in ys.chunks(8).enumerate() {
            let base = chunk_idx * 8;
            let count = y_chunk.len();
            let out_chunk = &mut out[base..base + count];
            out_chunk.fill(0.0);
            let nb = y_chunk[0].d.len();
            for bi in 0..nb {
                let mut bsum_f = [0.0f32; 8];
                for sb in 0..4 {
                    let b = row_bytes.as_ptr().add((bi * 4 + sb) * 18);
                    let raw_d = u16::from_le_bytes([*b, *b.add(1)]);
                    let d = f16::from_bits(raw_d).to_f32();
                    if d == 0.0 {
                        continue;
                    }
                    let qs = _mm_loadu_si128(b.add(2) as *const __m128i);
                    let v0 = _mm_and_si128(qs, mask3);
                    let v1 = _mm_and_si128(_mm_srli_epi16(qs, 2), mask3);
                    let v2 = _mm_and_si128(_mm_srli_epi16(qs, 4), mask3);
                    let v3 = _mm_and_si128(_mm_srli_epi16(qs, 6), mask3);

                    let p01_lo = _mm_unpacklo_epi8(v0, v1);
                    let p01_hi = _mm_unpackhi_epi8(v0, v1);
                    let p23_lo = _mm_unpacklo_epi8(v2, v3);
                    let p23_hi = _mm_unpackhi_epi8(v2, v3);

                    let r0 = _mm_unpacklo_epi16(p01_lo, p23_lo);
                    let r1 = _mm_unpackhi_epi16(p01_lo, p23_lo);
                    let r2 = _mm_unpacklo_epi16(p01_hi, p23_hi);
                    let r3 = _mm_unpackhi_epi16(p01_hi, p23_hi);

                    let u0 = _mm256_set_m128i(r1, r0);
                    let u1 = _mm256_set_m128i(r3, r2);
                    let g = sb * 4;
                    for m in 0..count {
                        let y = &y_chunk[m];
                        let q8_base = y.qs.as_ptr().add(bi * 256 + sb * 64);
                        let x0 = _mm256_loadu_si256(q8_base as *const __m256i);
                        let x1 = _mm256_loadu_si256(q8_base.add(32) as *const __m256i);
                        let prod0 = _mm256_maddubs_epi16(u0, x0);
                        let prod1 = _mm256_maddubs_epi16(u1, x1);
                        let acc32 = _mm256_add_epi32(
                            _mm256_madd_epi16(prod0, ones16),
                            _mm256_madd_epi16(prod1, ones16),
                        );
                        let q_dot = hsum256_epi32(acc32);
                        let bsums = &y.bsums[bi * 16..(bi + 1) * 16];
                        let x_sum = bsums[g] as i32
                            + bsums[g + 1] as i32
                            + bsums[g + 2] as i32
                            + bsums[g + 3] as i32;
                        bsum_f[m] += d * ((q_dot - x_sum) as f32);
                    }
                }
                for m in 0..count {
                    out_chunk[m] += y_chunk[m].d[bi] * bsum_f[m];
                }
            }
        }
    }
}

/// Exact integer AVX2 `Q2_0 x Q8_K` dot product (64 elems / 18 bytes, zero LUT loads).
/// Signed `Q2_0` weights are `(q - 1)` for `q in 0..3`, so:
///   `sum((q - 1) * q8) = sum(q * q8) - sum(q8)`
/// where `sum(q8)` comes directly from precomputed `y.bsums[0..4]` (0 multiplies).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q2_0_q8_k_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    unsafe {
        let nb = y.d.len();
        let mask3 = _mm_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let mut total = 0.0f32;
        for bi in 0..nb {
            let d8 = y.d[bi];
            if d8 == 0.0 {
                continue;
            }
            let q8_base = y.qs.as_ptr().add(bi * 256);
            let bsums = &y.bsums[bi * 16..(bi + 1) * 16];
            let mut bsum_f = 0.0f32;
            for sb in 0..4 {
                let b = row_bytes.as_ptr().add((bi * 4 + sb) * 18);
                let raw_d = u16::from_le_bytes([*b, *b.add(1)]);
                let d = f16::from_bits(raw_d).to_f32();
                if d == 0.0 {
                    continue;
                }
                let qs = _mm_loadu_si128(b.add(2) as *const __m128i);
                let v0 = _mm_and_si128(qs, mask3);
                let v1 = _mm_and_si128(_mm_srli_epi16(qs, 2), mask3);
                let v2 = _mm_and_si128(_mm_srli_epi16(qs, 4), mask3);
                let v3 = _mm_and_si128(_mm_srli_epi16(qs, 6), mask3);

                let p01_lo = _mm_unpacklo_epi8(v0, v1);
                let p01_hi = _mm_unpackhi_epi8(v0, v1);
                let p23_lo = _mm_unpacklo_epi8(v2, v3);
                let p23_hi = _mm_unpackhi_epi8(v2, v3);

                let r0 = _mm_unpacklo_epi16(p01_lo, p23_lo);
                let r1 = _mm_unpackhi_epi16(p01_lo, p23_lo);
                let r2 = _mm_unpacklo_epi16(p01_hi, p23_hi);
                let r3 = _mm_unpackhi_epi16(p01_hi, p23_hi);

                let u0 = _mm256_set_m128i(r1, r0);
                let u1 = _mm256_set_m128i(r3, r2);
                let x0 = _mm256_loadu_si256(q8_base.add(sb * 64) as *const __m256i);
                let x1 = _mm256_loadu_si256(q8_base.add(sb * 64 + 32) as *const __m256i);

                let prod0 = _mm256_maddubs_epi16(u0, x0);
                let prod1 = _mm256_maddubs_epi16(u1, x1);
                let acc32 = _mm256_add_epi32(
                    _mm256_madd_epi16(prod0, ones16),
                    _mm256_madd_epi16(prod1, ones16),
                );
                let q_dot = hsum256_epi32(acc32);
                let g = sb * 4;
                let x_sum = bsums[g] as i32
                    + bsums[g + 1] as i32
                    + bsums[g + 2] as i32
                    + bsums[g + 3] as i32;
                bsum_f += d * ((q_dot - x_sum) as f32);
            }
            total += d8 * bsum_f;
        }
        total
    }
}

/// Exact integer AVX2 `IQ2_XXS x Q8_K` dot product (32 elems per `_mm256_maddubs_epi16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_xxs_q8_k_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    unsafe {
        let nb = y.d.len();
        let mut total = 0.0f32;
        for bi in 0..nb {
            let b = row_bytes.as_ptr().add(bi * 66);
            let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
            let qs = b.add(2);
            let yp = y.qs.as_ptr().add(bi * 256);
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let q = qs.add(ib * 8);
                let aux1 = u32::from_le_bytes([*q.add(4), *q.add(5), *q.add(6), *q.add(7)]);
                let g0 = *IQ2XXS_GRID.get_unchecked(*q as usize) as i64;
                let g1 = *IQ2XXS_GRID.get_unchecked(*q.add(1) as usize) as i64;
                let g2 = *IQ2XXS_GRID.get_unchecked(*q.add(2) as usize) as i64;
                let g3 = *IQ2XXS_GRID.get_unchecked(*q.add(3) as usize) as i64;
                let s0 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked((aux1 & 0x7F) as usize) as usize) as i64;
                let s1 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked(((aux1 >> 7) & 0x7F) as usize) as usize) as i64;
                let s2 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked(((aux1 >> 14) & 0x7F) as usize) as usize) as i64;
                let s3 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked(((aux1 >> 21) & 0x7F) as usize) as usize) as i64;
                let q_u8 = _mm256_set_epi64x(g3, g2, g1, g0);
                let s_i8 = _mm256_set_epi64x(s3, s2, s1, s0);
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);
                let ys = _mm256_sign_epi8(y_i8, s_i8);
                let p16 = _mm256_maddubs_epi16(q_u8, ys);
                let ls = _mm256_set1_epi16(((aux1 >> 28) as i16) * 2 + 1);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ls));
            }
            total += d * y.d[bi] * 0.125 * (hsum256_epi32(acc) as f32);
        }
        total
    }
}

/// 2-row ILP integer AVX2 `IQ2_XXS x Q8_K` dot product: loads `y` once across two rows
/// and prefetches the next block (covers the largest expert group in `NemoChonk-UD-IQ2_XXS`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_xxs_q8_k_2row_avx2(
    r0: &[u8],
    r1: &[u8],
    y: &Q8KRow,
) -> (f32, f32) {
    unsafe {
        let nb = y.d.len();
        let mut tot0 = 0.0f32;
        let mut tot1 = 0.0f32;
        let p0_base = r0.as_ptr();
        let p1_base = r1.as_ptr();
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3,
        );
        let bit_mask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones = _mm256_set1_epi8(1);
        for bi in 0..nb {
            if bi + 2 < nb {
                _mm_prefetch(p0_base.add((bi + 2) * 66) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1_base.add((bi + 2) * 66) as *const i8, _MM_HINT_T0);
            }
            let b0 = p0_base.add(bi * 66);
            let b1 = p1_base.add(bi * 66);
            let d0 = f16::from_le_bytes([*b0, *b0.add(1)]).to_f32();
            let d1 = f16::from_le_bytes([*b1, *b1.add(1)]).to_f32();
            let qs0 = b0.add(2);
            let qs1 = b1.add(2);
            let yp = y.qs.as_ptr().add(bi * 256);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);

                let q0 = qs0.add(ib * 8);
                let aux0 = u32::from_le_bytes([*q0.add(4), *q0.add(5), *q0.add(6), *q0.add(7)]);
                let g00 = *IQ2XXS_GRID.get_unchecked(*q0 as usize) as i64;
                let g01 = *IQ2XXS_GRID.get_unchecked(*q0.add(1) as usize) as i64;
                let g02 = *IQ2XXS_GRID.get_unchecked(*q0.add(2) as usize) as i64;
                let g03 = *IQ2XXS_GRID.get_unchecked(*q0.add(3) as usize) as i64;
                let sp0 = (*KSIGNS_IQ2XS.get_unchecked((aux0 & 0x7F) as usize) as i32)
                    | ((*KSIGNS_IQ2XS.get_unchecked(((aux0 >> 7) & 0x7F) as usize) as i32) << 8)
                    | ((*KSIGNS_IQ2XS.get_unchecked(((aux0 >> 14) & 0x7F) as usize) as i32) << 16)
                    | ((*KSIGNS_IQ2XS.get_unchecked(((aux0 >> 21) & 0x7F) as usize) as i32) << 24);
                let s0_i8 = expand_signs_32_avx2(sp0, shuf, bit_mask, ones);
                let p0 = _mm256_maddubs_epi16(
                    _mm256_set_epi64x(g03, g02, g01, g00),
                    _mm256_sign_epi8(y_i8, s0_i8),
                );
                let ls0 = _mm256_set1_epi16(((aux0 >> 28) as i16) * 2 + 1);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ls0));

                let q1 = qs1.add(ib * 8);
                let aux1 = u32::from_le_bytes([*q1.add(4), *q1.add(5), *q1.add(6), *q1.add(7)]);
                let g10 = *IQ2XXS_GRID.get_unchecked(*q1 as usize) as i64;
                let g11 = *IQ2XXS_GRID.get_unchecked(*q1.add(1) as usize) as i64;
                let g12 = *IQ2XXS_GRID.get_unchecked(*q1.add(2) as usize) as i64;
                let g13 = *IQ2XXS_GRID.get_unchecked(*q1.add(3) as usize) as i64;
                let sp1 = (*KSIGNS_IQ2XS.get_unchecked((aux1 & 0x7F) as usize) as i32)
                    | ((*KSIGNS_IQ2XS.get_unchecked(((aux1 >> 7) & 0x7F) as usize) as i32) << 8)
                    | ((*KSIGNS_IQ2XS.get_unchecked(((aux1 >> 14) & 0x7F) as usize) as i32) << 16)
                    | ((*KSIGNS_IQ2XS.get_unchecked(((aux1 >> 21) & 0x7F) as usize) as i32) << 24);
                let s1_i8 = expand_signs_32_avx2(sp1, shuf, bit_mask, ones);
                let p1 = _mm256_maddubs_epi16(
                    _mm256_set_epi64x(g13, g12, g11, g10),
                    _mm256_sign_epi8(y_i8, s1_i8),
                );
                let ls1 = _mm256_set1_epi16(((aux1 >> 28) as i16) * 2 + 1);
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ls1));
            }
            let yd = y.d[bi] * 0.125;
            tot0 += d0 * yd * (hsum256_epi32(acc0) as f32);
            tot1 += d1 * yd * (hsum256_epi32(acc1) as f32);
        }
        (tot0, tot1)
    }
}

/// 2-row ILP integer AVX2 `IQ2_S x Q8_K` dot product: loads `y` once across two rows
/// and prefetches the next block to hide DRAM and grid-LUT latency.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_s_q8_k_2row_avx2(
    r0: &[u8],
    r1: &[u8],
    y: &Q8KRow,
) -> (f32, f32) {
    unsafe {
        let nb = y.d.len();
        let mut tot0 = 0.0f32;
        let mut tot1 = 0.0f32;
        let p0_base = r0.as_ptr();
        let p1_base = r1.as_ptr();
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3,
        );
        let bit_mask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones = _mm256_set1_epi8(1);
        for bi in 0..nb {
            if bi + 2 < nb {
                _mm_prefetch(p0_base.add((bi + 2) * 82) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1_base.add((bi + 2) * 82) as *const i8, _MM_HINT_T0);
            }
            let b0 = p0_base.add(bi * 82);
            let b1 = p1_base.add(bi * 82);
            let d0 = f16::from_le_bytes([*b0, *b0.add(1)]).to_f32();
            let d1 = f16::from_le_bytes([*b1, *b1.add(1)]).to_f32();
            let qs0 = b0.add(2);
            let sg0 = b0.add(34);
            let qh0 = b0.add(66);
            let sc0_all = b0.add(74);
            let qs1 = b1.add(2);
            let sg1 = b1.add(34);
            let qh1 = b1.add(66);
            let sc1_all = b1.add(74);
            let yp = y.qs.as_ptr().add(bi * 256);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);

                let qhi0 = *qh0.add(ib) as usize;
                let qp0 = qs0.add(ib * 4);
                let sp0_packed = std::ptr::read_unaligned(sg0.add(ib * 4) as *const i32);
                let g00 = *IQ2S_GRID.get_unchecked((*qp0 as usize) | ((qhi0 << 8) & 0x300)) as i64;
                let g01 = *IQ2S_GRID.get_unchecked((*qp0.add(1) as usize) | ((qhi0 << 6) & 0x300)) as i64;
                let g02 = *IQ2S_GRID.get_unchecked((*qp0.add(2) as usize) | ((qhi0 << 4) & 0x300)) as i64;
                let g03 = *IQ2S_GRID.get_unchecked((*qp0.add(3) as usize) | ((qhi0 << 2) & 0x300)) as i64;
                let s0_i8 = expand_signs_32_avx2(sp0_packed, shuf, bit_mask, ones);
                let p0 = _mm256_maddubs_epi16(
                    _mm256_set_epi64x(g03, g02, g01, g00),
                    _mm256_sign_epi8(y_i8, s0_i8),
                );
                let sc0 = *sc0_all.add(ib);
                let sc0_v = _mm256_set_m128i(
                    _mm_set1_epi16(((sc0 >> 4) as i16) * 2 + 1),
                    _mm_set1_epi16(((sc0 & 0x0F) as i16) * 2 + 1),
                );
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, sc0_v));

                let qhi1 = *qh1.add(ib) as usize;
                let qp1 = qs1.add(ib * 4);
                let sp1_packed = std::ptr::read_unaligned(sg1.add(ib * 4) as *const i32);
                let g10 = *IQ2S_GRID.get_unchecked((*qp1 as usize) | ((qhi1 << 8) & 0x300)) as i64;
                let g11 = *IQ2S_GRID.get_unchecked((*qp1.add(1) as usize) | ((qhi1 << 6) & 0x300)) as i64;
                let g12 = *IQ2S_GRID.get_unchecked((*qp1.add(2) as usize) | ((qhi1 << 4) & 0x300)) as i64;
                let g13 = *IQ2S_GRID.get_unchecked((*qp1.add(3) as usize) | ((qhi1 << 2) & 0x300)) as i64;
                let s1_i8 = expand_signs_32_avx2(sp1_packed, shuf, bit_mask, ones);
                let p1 = _mm256_maddubs_epi16(
                    _mm256_set_epi64x(g13, g12, g11, g10),
                    _mm256_sign_epi8(y_i8, s1_i8),
                );
                let sc1 = *sc1_all.add(ib);
                let sc1_v = _mm256_set_m128i(
                    _mm_set1_epi16(((sc1 >> 4) as i16) * 2 + 1),
                    _mm_set1_epi16(((sc1 & 0x0F) as i16) * 2 + 1),
                );
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, sc1_v));
            }
            let yd = y.d[bi] * 0.125;
            tot0 += d0 * yd * (hsum256_epi32(acc0) as f32);
            tot1 += d1 * yd * (hsum256_epi32(acc1) as f32);
        }
        (tot0, tot1)
    }
}

/// 4-row ILP integer AVX2 `IQ2_XXS x Q8_K` dot product: reuses `y` and sign-expansion masks
/// weight rows and prefetches the next block to hide DRAM and grid-LUT latency on Zen 3+.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_xs_q8_k_2row_avx2(
    r0: &[u8],
    r1: &[u8],
    y: &Q8KRow,
) -> (f32, f32) {
    unsafe {
        let nb = y.d.len();
        let mut tot0 = 0.0f32;
        let mut tot1 = 0.0f32;
        let p0_base = r0.as_ptr();
        let p1_base = r1.as_ptr();
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3,
        );
        let bit_mask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
            1, 2, 4, 8, 16, 32, 64, -128,
        );
        let ones = _mm256_set1_epi8(1);
        for bi in 0..nb {
            if bi + 2 < nb {
                _mm_prefetch(p0_base.add((bi + 2) * 74) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1_base.add((bi + 2) * 74) as *const i8, _MM_HINT_T0);
            }
            let b0 = p0_base.add(bi * 74);
            let b1 = p1_base.add(bi * 74);
            let d0 = f16::from_le_bytes([*b0, *b0.add(1)]).to_f32();
            let d1 = f16::from_le_bytes([*b1, *b1.add(1)]).to_f32();
            let qs0 = b0.add(2);
            let qs1 = b1.add(2);
            let sc0_all = b0.add(66);
            let sc1_all = b1.add(66);
            let yp = y.qs.as_ptr().add(bi * 256);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);

                let q0p = qs0.add(ib * 8);
                let q00 = u16::from_le_bytes([*q0p, *q0p.add(1)]);
                let q01 = u16::from_le_bytes([*q0p.add(2), *q0p.add(3)]);
                let q02 = u16::from_le_bytes([*q0p.add(4), *q0p.add(5)]);
                let q03 = u16::from_le_bytes([*q0p.add(6), *q0p.add(7)]);
                let g00 = *IQ2XS_GRID.get_unchecked((q00 & 0x1FF) as usize) as i64;
                let g01 = *IQ2XS_GRID.get_unchecked((q01 & 0x1FF) as usize) as i64;
                let g02 = *IQ2XS_GRID.get_unchecked((q02 & 0x1FF) as usize) as i64;
                let g03 = *IQ2XS_GRID.get_unchecked((q03 & 0x1FF) as usize) as i64;
                let sp0 = (*KSIGNS_IQ2XS.get_unchecked((q00 >> 9) as usize) as i32)
                    | ((*KSIGNS_IQ2XS.get_unchecked((q01 >> 9) as usize) as i32) << 8)
                    | ((*KSIGNS_IQ2XS.get_unchecked((q02 >> 9) as usize) as i32) << 16)
                    | ((*KSIGNS_IQ2XS.get_unchecked((q03 >> 9) as usize) as i32) << 24);
                let s0_i8 = expand_signs_32_avx2(sp0, shuf, bit_mask, ones);
                let q0_u8 = _mm256_set_epi64x(g03, g02, g01, g00);
                let p0_16 = _mm256_maddubs_epi16(q0_u8, _mm256_sign_epi8(y_i8, s0_i8));
                let sc0 = *sc0_all.add(ib);
                let sc0_v = _mm256_set_m128i(
                    _mm_set1_epi16(((sc0 >> 4) as i16) * 2 + 1),
                    _mm_set1_epi16(((sc0 & 0x0F) as i16) * 2 + 1),
                );
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0_16, sc0_v));

                let q1p = qs1.add(ib * 8);
                let q10 = u16::from_le_bytes([*q1p, *q1p.add(1)]);
                let q11 = u16::from_le_bytes([*q1p.add(2), *q1p.add(3)]);
                let q12 = u16::from_le_bytes([*q1p.add(4), *q1p.add(5)]);
                let q13 = u16::from_le_bytes([*q1p.add(6), *q1p.add(7)]);
                let g10 = *IQ2XS_GRID.get_unchecked((q10 & 0x1FF) as usize) as i64;
                let g11 = *IQ2XS_GRID.get_unchecked((q11 & 0x1FF) as usize) as i64;
                let g12 = *IQ2XS_GRID.get_unchecked((q12 & 0x1FF) as usize) as i64;
                let g13 = *IQ2XS_GRID.get_unchecked((q13 & 0x1FF) as usize) as i64;
                let sp1 = (*KSIGNS_IQ2XS.get_unchecked((q10 >> 9) as usize) as i32)
                    | ((*KSIGNS_IQ2XS.get_unchecked((q11 >> 9) as usize) as i32) << 8)
                    | ((*KSIGNS_IQ2XS.get_unchecked((q12 >> 9) as usize) as i32) << 16)
                    | ((*KSIGNS_IQ2XS.get_unchecked((q13 >> 9) as usize) as i32) << 24);
                let s1_i8 = expand_signs_32_avx2(sp1, shuf, bit_mask, ones);
                let q1_u8 = _mm256_set_epi64x(g13, g12, g11, g10);
                let p1_16 = _mm256_maddubs_epi16(q1_u8, _mm256_sign_epi8(y_i8, s1_i8));
                let sc1 = *sc1_all.add(ib);
                let sc1_v = _mm256_set_m128i(
                    _mm_set1_epi16(((sc1 >> 4) as i16) * 2 + 1),
                    _mm_set1_epi16(((sc1 & 0x0F) as i16) * 2 + 1),
                );
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1_16, sc1_v));
            }
            let yd = y.d[bi] * 0.125;
            tot0 += d0 * yd * (hsum256_epi32(acc0) as f32);
            tot1 += d1 * yd * (hsum256_epi32(acc1) as f32);
        }
        (tot0, tot1)
    }
}

/// 4-row ILP integer AVX2 `IQ2_XXS x Q8_K` dot product: reuses `y` and sign-expansion masks
/// and prefetches the next block to hide DRAM and 16 KiB `IQ1S_GRID` LUT latency.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq1_s_q8_k_2row_avx2(
    r0: &[u8],
    r1: &[u8],
    y: &Q8KRow,
) -> (f32, f32) {
    unsafe {
        let nb = y.d.len();
        let ones_u8 = _mm256_set1_epi8(1);
        let mut tot0 = 0.0f32;
        let mut tot1 = 0.0f32;
        let p0_base = r0.as_ptr();
        let p1_base = r1.as_ptr();
        for bi in 0..nb {
            if bi + 2 < nb {
                _mm_prefetch(p0_base.add((bi + 2) * 50) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1_base.add((bi + 2) * 50) as *const i8, _MM_HINT_T0);
            }
            let b0 = p0_base.add(bi * 50);
            let b1 = p1_base.add(bi * 50);
            let d0 = f16::from_le_bytes([*b0, *b0.add(1)]).to_f32();
            let d1 = f16::from_le_bytes([*b1, *b1.add(1)]).to_f32();
            let qs0 = b0.add(2);
            let qh0 = b0.add(34);
            let qs1 = b1.add(2);
            let qh1 = b1.add(34);
            let yp = y.qs.as_ptr().add(bi * 256);
            let bp = y.bsums.as_ptr().add(bi * 16);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut ds0 = 0i32;
            let mut ds1 = 0i32;
            for ib in 0..8 {
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);
                let bsum = (*bp.add(ib * 2) as i32) + (*bp.add(ib * 2 + 1) as i32);

                let qh0i = u16::from_le_bytes([*qh0.add(ib * 2), *qh0.add(ib * 2 + 1)]);
                let q0p = qs0.add(ib * 4);
                let g00 = *IQ1S_GRID.get_unchecked((*q0p as usize) | (((qh0i & 7) as usize) << 8)) as i64;
                let g01 = *IQ1S_GRID.get_unchecked((*q0p.add(1) as usize) | ((((qh0i >> 3) & 7) as usize) << 8)) as i64;
                let g02 = *IQ1S_GRID.get_unchecked((*q0p.add(2) as usize) | ((((qh0i >> 6) & 7) as usize) << 8)) as i64;
                let g03 = *IQ1S_GRID.get_unchecked((*q0p.add(3) as usize) | ((((qh0i >> 9) & 7) as usize) << 8)) as i64;
                let p0_16 = _mm256_maddubs_epi16(ones_u8, _mm256_sign_epi8(y_i8, _mm256_set_epi64x(g03, g02, g01, g00)));
                let ls0 = (2 * ((qh0i >> 12) & 7) + 1) as i32;
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0_16, _mm256_set1_epi16(ls0 as i16)));
                ds0 += if (qh0i & 0x8000) != 0 { -ls0 } else { ls0 } * bsum;

                let qh1i = u16::from_le_bytes([*qh1.add(ib * 2), *qh1.add(ib * 2 + 1)]);
                let q1p = qs1.add(ib * 4);
                let g10 = *IQ1S_GRID.get_unchecked((*q1p as usize) | (((qh1i & 7) as usize) << 8)) as i64;
                let g11 = *IQ1S_GRID.get_unchecked((*q1p.add(1) as usize) | ((((qh1i >> 3) & 7) as usize) << 8)) as i64;
                let g12 = *IQ1S_GRID.get_unchecked((*q1p.add(2) as usize) | ((((qh1i >> 6) & 7) as usize) << 8)) as i64;
                let g13 = *IQ1S_GRID.get_unchecked((*q1p.add(3) as usize) | ((((qh1i >> 9) & 7) as usize) << 8)) as i64;
                let p1_16 = _mm256_maddubs_epi16(ones_u8, _mm256_sign_epi8(y_i8, _mm256_set_epi64x(g13, g12, g11, g10)));
                let ls1 = (2 * ((qh1i >> 12) & 7) + 1) as i32;
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1_16, _mm256_set1_epi16(ls1 as i16)));
                ds1 += if (qh1i & 0x8000) != 0 { -ls1 } else { ls1 } * bsum;
            }
            let yd = y.d[bi];
            tot0 += d0 * yd * ((hsum256_epi32(acc0) as f32) + IQ1S_DELTA * (ds0 as f32));
            tot1 += d1 * yd * ((hsum256_epi32(acc1) as f32) + IQ1S_DELTA * (ds1 as f32));
        }
        (tot0, tot1)
    }
}

/// 4-row ILP integer AVX2 `IQ1_S x Q8_K` dot product: shares `y` and `bsums` across 4 rows
/// with 4 independent accumulator chains to hide DRAM & 16 KiB `IQ1S_GRID` latency.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq1_s_q8_k_4row_avx2(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    y: &Q8KRow,
) -> (f32, f32, f32, f32) {
    unsafe {
        let nb = y.d.len();
        let ones_u8 = _mm256_set1_epi8(1);
        let mut tot0 = 0.0f32;
        let mut tot1 = 0.0f32;
        let mut tot2 = 0.0f32;
        let mut tot3 = 0.0f32;
        let p0_base = r0.as_ptr();
        let p1_base = r1.as_ptr();
        let p2_base = r2.as_ptr();
        let p3_base = r3.as_ptr();
        for bi in 0..nb {
            if bi + 2 < nb {
                let off = (bi + 2) * 50;
                _mm_prefetch(p0_base.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1_base.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p2_base.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p3_base.add(off) as *const i8, _MM_HINT_T0);
            }
            let b0 = p0_base.add(bi * 50);
            let b1 = p1_base.add(bi * 50);
            let b2 = p2_base.add(bi * 50);
            let b3 = p3_base.add(bi * 50);
            let d0 = f16::from_le_bytes([*b0, *b0.add(1)]).to_f32();
            let d1 = f16::from_le_bytes([*b1, *b1.add(1)]).to_f32();
            let d2 = f16::from_le_bytes([*b2, *b2.add(1)]).to_f32();
            let d3 = f16::from_le_bytes([*b3, *b3.add(1)]).to_f32();
            let (qs0, qh0) = (b0.add(2), b0.add(34));
            let (qs1, qh1) = (b1.add(2), b1.add(34));
            let (qs2, qh2) = (b2.add(2), b2.add(34));
            let (qs3, qh3) = (b3.add(2), b3.add(34));
            let yp = y.qs.as_ptr().add(bi * 256);
            let bp = y.bsums.as_ptr().add(bi * 16);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();
            let (mut ds0, mut ds1, mut ds2, mut ds3) = (0i32, 0i32, 0i32, 0i32);
            for ib in 0..8 {
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);
                let bsum = (*bp.add(ib * 2) as i32) + (*bp.add(ib * 2 + 1) as i32);
                macro_rules! step_row {
                    ($qs:expr, $qh:expr, $acc:expr, $ds:expr) => {{
                        let qhi = u16::from_le_bytes([*$qh.add(ib * 2), *$qh.add(ib * 2 + 1)]);
                        let qp = $qs.add(ib * 4);
                        let g0 = *IQ1S_GRID.get_unchecked((*qp as usize) | (((qhi & 7) as usize) << 8)) as i64;
                        let g1 = *IQ1S_GRID.get_unchecked((*qp.add(1) as usize) | ((((qhi >> 3) & 7) as usize) << 8)) as i64;
                        let g2 = *IQ1S_GRID.get_unchecked((*qp.add(2) as usize) | ((((qhi >> 6) & 7) as usize) << 8)) as i64;
                        let g3 = *IQ1S_GRID.get_unchecked((*qp.add(3) as usize) | ((((qhi >> 9) & 7) as usize) << 8)) as i64;
                        let p16 = _mm256_maddubs_epi16(ones_u8, _mm256_sign_epi8(y_i8, _mm256_set_epi64x(g3, g2, g1, g0)));
                        let ls = (2 * ((qhi >> 12) & 7) + 1) as i32;
                        $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(ls as i16)));
                        $ds += if (qhi & 0x8000) != 0 { -ls } else { ls } * bsum;
                    }};
                }
                step_row!(qs0, qh0, acc0, ds0);
                step_row!(qs1, qh1, acc1, ds1);
                step_row!(qs2, qh2, acc2, ds2);
                step_row!(qs3, qh3, acc3, ds3);
            }
            let yd = y.d[bi];
            tot0 += d0 * yd * ((hsum256_epi32(acc0) as f32) + IQ1S_DELTA * (ds0 as f32));
            tot1 += d1 * yd * ((hsum256_epi32(acc1) as f32) + IQ1S_DELTA * (ds1 as f32));
            tot2 += d2 * yd * ((hsum256_epi32(acc2) as f32) + IQ1S_DELTA * (ds2 as f32));
            tot3 += d3 * yd * ((hsum256_epi32(acc3) as f32) + IQ1S_DELTA * (ds3 as f32));
        }
        (tot0, tot1, tot2, tot3)
    }
}

/// Exact integer AVX2 `IQ2_XS x Q8_K` dot product (32 elems per `_mm256_maddubs_epi16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_xs_q8_k_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    unsafe {
        let nb = y.d.len();
        let mut total = 0.0f32;
        for bi in 0..nb {
            let b = row_bytes.as_ptr().add(bi * 74);
            let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
            let qs = b.add(2);
            let scales = b.add(66);
            let yp = y.qs.as_ptr().add(bi * 256);
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let q = qs.add(ib * 8);
                let q0 = u16::from_le_bytes([*q, *q.add(1)]);
                let q1 = u16::from_le_bytes([*q.add(2), *q.add(3)]);
                let q2 = u16::from_le_bytes([*q.add(4), *q.add(5)]);
                let q3 = u16::from_le_bytes([*q.add(6), *q.add(7)]);
                let g0 = *IQ2XS_GRID.get_unchecked((q0 & 0x1FF) as usize) as i64;
                let g1 = *IQ2XS_GRID.get_unchecked((q1 & 0x1FF) as usize) as i64;
                let g2 = *IQ2XS_GRID.get_unchecked((q2 & 0x1FF) as usize) as i64;
                let g3 = *IQ2XS_GRID.get_unchecked((q3 & 0x1FF) as usize) as i64;
                let s0 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked((q0 >> 9) as usize) as usize) as i64;
                let s1 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked((q1 >> 9) as usize) as usize) as i64;
                let s2 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked((q2 >> 9) as usize) as usize) as i64;
                let s3 = *SIGNS_U64_LUT.get_unchecked(*KSIGNS_IQ2XS.get_unchecked((q3 >> 9) as usize) as usize) as i64;
                let q_u8 = _mm256_set_epi64x(g3, g2, g1, g0);
                let s_i8 = _mm256_set_epi64x(s3, s2, s1, s0);
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);
                let ys = _mm256_sign_epi8(y_i8, s_i8);
                let p16 = _mm256_maddubs_epi16(q_u8, ys);
                let sc = *scales.add(ib);
                let sc_vec = _mm256_set_m128i(
                    _mm_set1_epi16(((sc >> 4) as i16) * 2 + 1),
                    _mm_set1_epi16(((sc & 0x0F) as i16) * 2 + 1),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc_vec));
            }
            total += d * y.d[bi] * 0.125 * (hsum256_epi32(acc) as f32);
        }
        total
    }
}

/// Exact integer AVX2 `IQ2_S x Q8_K` dot product (32 elems per `_mm256_maddubs_epi16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq2_s_q8_k_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    unsafe {
        let nb = y.d.len();
        let mut total = 0.0f32;
        for bi in 0..nb {
            let b = row_bytes.as_ptr().add(bi * 82);
            let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
            let qs = b.add(2);
            let signs_all = b.add(34);
            let qh = b.add(66);
            let scales = b.add(74);
            let yp = y.qs.as_ptr().add(bi * 256);
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let qhi = *qh.add(ib) as usize;
                let qp = qs.add(ib * 4);
                let sp = signs_all.add(ib * 4);
                let g0 = *IQ2S_GRID.get_unchecked((*qp as usize) | ((qhi << 8) & 0x300)) as i64;
                let g1 = *IQ2S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhi << 6) & 0x300)) as i64;
                let g2 = *IQ2S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhi << 4) & 0x300)) as i64;
                let g3 = *IQ2S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhi << 2) & 0x300)) as i64;
                let s0 = *SIGNS_U64_LUT.get_unchecked(*sp as usize) as i64;
                let s1 = *SIGNS_U64_LUT.get_unchecked(*sp.add(1) as usize) as i64;
                let s2 = *SIGNS_U64_LUT.get_unchecked(*sp.add(2) as usize) as i64;
                let s3 = *SIGNS_U64_LUT.get_unchecked(*sp.add(3) as usize) as i64;
                let q_u8 = _mm256_set_epi64x(g3, g2, g1, g0);
                let s_i8 = _mm256_set_epi64x(s3, s2, s1, s0);
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);
                let ys = _mm256_sign_epi8(y_i8, s_i8);
                let p16 = _mm256_maddubs_epi16(q_u8, ys);
                let sc = *scales.add(ib);
                let sc_vec = _mm256_set_m128i(
                    _mm_set1_epi16(((sc >> 4) as i16) * 2 + 1),
                    _mm_set1_epi16(((sc & 0x0F) as i16) * 2 + 1),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc_vec));
            }
            total += d * y.d[bi] * 0.125 * (hsum256_epi32(acc) as f32);
        }
        total
    }
}

/// Exact integer AVX2 `IQ1_S x Q8_K` dot product (0 multiplies: `_mm256_sign_epi8` handles `{-1,0,+1}`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_iq1_s_q8_k_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    unsafe {
        let nb = y.d.len();
        let ones_u8 = _mm256_set1_epi8(1);
        let mut total = 0.0f32;
        for bi in 0..nb {
            let b = row_bytes.as_ptr().add(bi * 50);
            let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
            let qs = b.add(2);
            let qh = b.add(34);
            let yp = y.qs.as_ptr().add(bi * 256);
            let bp = y.bsums.as_ptr().add(bi * 16);
            let mut acc = _mm256_setzero_si256();
            let mut delta_sum = 0i32;
            for ib in 0..8 {
                let qhi = u16::from_le_bytes([*qh.add(ib * 2), *qh.add(ib * 2 + 1)]);
                let qp = qs.add(ib * 4);
                let g0 = *IQ1S_GRID.get_unchecked((*qp as usize) | (((qhi & 7) as usize) << 8)) as i64;
                let g1 = *IQ1S_GRID.get_unchecked((*qp.add(1) as usize) | ((((qhi >> 3) & 7) as usize) << 8)) as i64;
                let g2 = *IQ1S_GRID.get_unchecked((*qp.add(2) as usize) | ((((qhi >> 6) & 7) as usize) << 8)) as i64;
                let g3 = *IQ1S_GRID.get_unchecked((*qp.add(3) as usize) | ((((qhi >> 9) & 7) as usize) << 8)) as i64;
                let g_i8 = _mm256_set_epi64x(g3, g2, g1, g0);
                let y_i8 = _mm256_loadu_si256(yp.add(ib * 32) as *const __m256i);
                let prod_i8 = _mm256_sign_epi8(y_i8, g_i8);
                let p16 = _mm256_maddubs_epi16(ones_u8, prod_i8);
                let ls_i = (2 * ((qhi >> 12) & 7) + 1) as i32;
                let ls_vec = _mm256_set1_epi16(ls_i as i16);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ls_vec));
                let bsum = (*bp.add(ib * 2) as i32) + (*bp.add(ib * 2 + 1) as i32);
                delta_sum += if (qhi & 0x8000) != 0 { -ls_i } else { ls_i } * bsum;
            }
            total += d * y.d[bi] * ((hsum256_epi32(acc) as f32) + IQ1S_DELTA * (delta_sum as f32));
        }
        total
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

/// Fast AVX2 `IQ4_XS × Q8_K` integer dot product (256-elem super-blocks, 136 B/block).
///
/// Uses `|w| ∈ [1, 127]` + `_mm256_sign_epi8(q8, w_sgn)` so `_mm256_maddubs_epi16` never
/// saturates (`2 * 127 * 127 = 32,258 <= 32,767`) and needs zero `bsums` correction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_iq4_xs_q8_k_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    const ABS_LUT: [u8; 16] = [127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113];
    const SGN_LUT: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1];
    unsafe {
        let nb = y.d.len();
        let abs128 = _mm_loadu_si128(ABS_LUT.as_ptr() as *const __m128i);
        let sgn128 = _mm_loadu_si128(SGN_LUT.as_ptr() as *const __m128i);
        let abs256 = _mm256_set_m128i(abs128, abs128);
        let sgn256 = _mm256_set_m128i(sgn128, sgn128);
        let mask4 = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let q8_base = y.qs.as_ptr();
        for bi in 0..nb {
            let b = row_bytes.as_ptr().add(bi * 136);
            let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32() * y.d[bi];
            let scales_h = u16::from_le_bytes([*b.add(2), *b.add(3)]);
            let qp = b.add(8);
            let q8p = q8_base.add(bi * 256);
            let mut sumi = _mm256_setzero_si256();
            for ib in 0..8 {
                let ls = ((*b.add(4 + ib / 2) >> (4 * (ib % 2))) & 0x0F)
                    | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
                let sc = _mm256_set1_epi16((ls as i32 - 32) as i16);
                let q16 = _mm_loadu_si128(qp.add(ib * 16) as *const __m128i);
                let lo = _mm_and_si128(q16, mask4);
                let hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask4);
                let idx = _mm256_set_m128i(hi, lo);
                let w_abs = _mm256_shuffle_epi8(abs256, idx);
                let w_sgn = _mm256_shuffle_epi8(sgn256, idx);
                let q8 = _mm256_loadu_si256(q8p.add(ib * 32) as *const __m256i);
                let q8s = _mm256_sign_epi8(q8, w_sgn);
                let p16 = _mm256_maddubs_epi16(w_abs, q8s);
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p16, sc));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum256_ps(acc)
    }
}

/// 2-row fused `IQ4_XS × Q8_K` AVX2 dot product sharing each `q8` load across 2 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_iq4_xs_q8_k_2row_avx2(r0: &[u8], r1: &[u8], y: &Q8KRow) -> (f32, f32) {
    const ABS_LUT: [u8; 16] = [127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113];
    const SGN_LUT: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1];
    unsafe {
        let nb = y.d.len();
        let abs128 = _mm_loadu_si128(ABS_LUT.as_ptr() as *const __m128i);
        let sgn128 = _mm_loadu_si128(SGN_LUT.as_ptr() as *const __m128i);
        let abs256 = _mm256_set_m128i(abs128, abs128);
        let sgn256 = _mm256_set_m128i(sgn128, sgn128);
        let mask4 = _mm_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let q8_base = y.qs.as_ptr();
        for bi in 0..nb {
            let yd = y.d[bi];
            let b0 = r0.as_ptr().add(bi * 136);
            let b1 = r1.as_ptr().add(bi * 136);
            let d0 = f16::from_le_bytes([*b0, *b0.add(1)]).to_f32() * yd;
            let d1 = f16::from_le_bytes([*b1, *b1.add(1)]).to_f32() * yd;
            let sh0 = u16::from_le_bytes([*b0.add(2), *b0.add(3)]);
            let sh1 = u16::from_le_bytes([*b1.add(2), *b1.add(3)]);
            let qp0 = b0.add(8);
            let qp1 = b1.add(8);
            let q8p = q8_base.add(bi * 256);
            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();
            for ib in 0..8 {
                let q8 = _mm256_loadu_si256(q8p.add(ib * 32) as *const __m256i);
                let ls0 = ((*b0.add(4 + ib / 2) >> (4 * (ib % 2))) & 0x0F)
                    | ((((sh0 >> (2 * ib)) & 3) as u8) << 4);
                let ls1 = ((*b1.add(4 + ib / 2) >> (4 * (ib % 2))) & 0x0F)
                    | ((((sh1 >> (2 * ib)) & 3) as u8) << 4);
                let sc0 = _mm256_set1_epi16((ls0 as i32 - 32) as i16);
                let sc1 = _mm256_set1_epi16((ls1 as i32 - 32) as i16);

                let q16_0 = _mm_loadu_si128(qp0.add(ib * 16) as *const __m128i);
                let idx0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q16_0, 4), mask4),
                    _mm_and_si128(q16_0, mask4),
                );
                let p0 = _mm256_maddubs_epi16(
                    _mm256_shuffle_epi8(abs256, idx0),
                    _mm256_sign_epi8(q8, _mm256_shuffle_epi8(sgn256, idx0)),
                );
                sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(p0, sc0));

                let q16_1 = _mm_loadu_si128(qp1.add(ib * 16) as *const __m128i);
                let idx1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q16_1, 4), mask4),
                    _mm_and_si128(q16_1, mask4),
                );
                let p1 = _mm256_maddubs_epi16(
                    _mm256_shuffle_epi8(abs256, idx1),
                    _mm256_sign_epi8(q8, _mm256_shuffle_epi8(sgn256, idx1)),
                );
                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(p1, sc1));
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        }
        (hsum256_ps(acc0), hsum256_ps(acc1))
    }
}

/// Fast AVX2 `Q4_K × Q8KRow` dot product (256-elem super-blocks, 144 B/block).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_q8_k_row_avx2(row_bytes: &[u8], y: &Q8KRow) -> f32 {
    unsafe {
        let nb = y.d.len();
        let mask_low = _mm256_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut acc_min = 0.0f32;
        let q8_base = y.qs.as_ptr();
        let bs_base = y.bsums.as_ptr();
        for bi in 0..nb {
            let b = &row_bytes[bi * 144..(bi + 1) * 144];
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
            let scales = &b[4..16];
            let qs_ptr = b[16..].as_ptr();
            let q8_ptr = q8_base.add(bi * 256);
            let bs = std::slice::from_raw_parts(bs_base.add(bi * 16), 16);

            let mut sumi = _mm256_setzero_si256();
            let mut sum_min = 0i32;
            for j in 0..4 {
                let q4bits = _mm256_loadu_si256(qs_ptr.add(j * 32) as *const __m256i);
                let q4l = _mm256_and_si256(q4bits, mask_low);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), mask_low);

                let q8l = _mm256_loadu_si256(q8_ptr.add(j * 64) as *const __m256i);
                let q8h = _mm256_loadu_si256(q8_ptr.add(j * 64 + 32) as *const __m256i);

                let (sc_l, m_l) = crate::get_scale_min_k4(2 * j, scales);
                let (sc_h, m_h) = crate::get_scale_min_k4(2 * j + 1, scales);
                sum_min += m_l as i32 * (bs[4 * j] as i32 + bs[4 * j + 1] as i32)
                    + m_h as i32 * (bs[4 * j + 2] as i32 + bs[4 * j + 3] as i32);

                let p16l = _mm256_maddubs_epi16(q4l, q8l);
                let p16h = _mm256_maddubs_epi16(q4h, q8h);
                let p32l = _mm256_madd_epi16(_mm256_set1_epi16(sc_l as i16), p16l);
                let p32h = _mm256_madd_epi16(_mm256_set1_epi16(sc_h as i16), p16h);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p32l, p32h));
            }
            let yd = y.d[bi];
            acc = _mm256_fmadd_ps(_mm256_set1_ps(yd * d), _mm256_cvtepi32_ps(sumi), acc);
            acc_min += yd * dmin * sum_min as f32;
        }
        hsum256_ps(acc) - acc_min
    }
}

/// 2-row fused `Q4_K × Q8KRow` AVX2 dot product sharing each `q8` load across 2 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_q8_k_row_2row_avx2(r0: &[u8], r1: &[u8], y: &Q8KRow) -> (f32, f32) {
    unsafe {
        let nb = y.d.len();
        let mask_low = _mm256_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc_min0 = 0.0f32;
        let mut acc_min1 = 0.0f32;
        let q8_base = y.qs.as_ptr();
        let bs_base = y.bsums.as_ptr();
        for bi in 0..nb {
            let b0 = &r0[bi * 144..(bi + 1) * 144];
            let b1 = &r1[bi * 144..(bi + 1) * 144];
            let d0 = f16::from_le_bytes([b0[0], b0[1]]).to_f32();
            let dmin0 = f16::from_le_bytes([b0[2], b0[3]]).to_f32();
            let d1 = f16::from_le_bytes([b1[0], b1[1]]).to_f32();
            let dmin1 = f16::from_le_bytes([b1[2], b1[3]]).to_f32();
            let s0 = &b0[4..16];
            let s1 = &b1[4..16];
            let qp0 = b0[16..].as_ptr();
            let qp1 = b1[16..].as_ptr();
            let q8_ptr = q8_base.add(bi * 256);
            let bs = std::slice::from_raw_parts(bs_base.add(bi * 16), 16);

            let mut sumi0 = _mm256_setzero_si256();
            let mut sumi1 = _mm256_setzero_si256();
            let mut smin0 = 0i32;
            let mut smin1 = 0i32;
            for j in 0..4 {
                let q8l = _mm256_loadu_si256(q8_ptr.add(j * 64) as *const __m256i);
                let q8h = _mm256_loadu_si256(q8_ptr.add(j * 64 + 32) as *const __m256i);
                let bsl = bs[4 * j] as i32 + bs[4 * j + 1] as i32;
                let bsh = bs[4 * j + 2] as i32 + bs[4 * j + 3] as i32;

                let q4_0 = _mm256_loadu_si256(qp0.add(j * 32) as *const __m256i);
                let (sc0l, m0l) = crate::get_scale_min_k4(2 * j, s0);
                let (sc0h, m0h) = crate::get_scale_min_k4(2 * j + 1, s0);
                smin0 += m0l as i32 * bsl + m0h as i32 * bsh;
                let p0l = _mm256_madd_epi16(
                    _mm256_set1_epi16(sc0l as i16),
                    _mm256_maddubs_epi16(_mm256_and_si256(q4_0, mask_low), q8l),
                );
                let p0h = _mm256_madd_epi16(
                    _mm256_set1_epi16(sc0h as i16),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4_0, 4), mask_low), q8h),
                );
                sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p0l, p0h));

                let q4_1 = _mm256_loadu_si256(qp1.add(j * 32) as *const __m256i);
                let (sc1l, m1l) = crate::get_scale_min_k4(2 * j, s1);
                let (sc1h, m1h) = crate::get_scale_min_k4(2 * j + 1, s1);
                smin1 += m1l as i32 * bsl + m1h as i32 * bsh;
                let p1l = _mm256_madd_epi16(
                    _mm256_set1_epi16(sc1l as i16),
                    _mm256_maddubs_epi16(_mm256_and_si256(q4_1, mask_low), q8l),
                );
                let p1h = _mm256_madd_epi16(
                    _mm256_set1_epi16(sc1h as i16),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4_1, 4), mask_low), q8h),
                );
                sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1l, p1h));
            }
            let yd = y.d[bi];
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(yd * d0), _mm256_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(yd * d1), _mm256_cvtepi32_ps(sumi1), acc1);
            acc_min0 += yd * dmin0 * smin0 as f32;
            acc_min1 += yd * dmin1 * smin1 as f32;
        }
        (hsum256_ps(acc0) - acc_min0, hsum256_ps(acc1) - acc_min1)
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

    #[test]
    fn iq_q8k_multirow_distinct_multiblock_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            let n_blocks = 4usize; // 1024 cols
            let cols = n_blocks * 256;
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i as f32) * 0.37).sin()) * 0.75 + (((i as f32) * 0.11).cos()) * 0.25)
                .collect();
            let y = quantize_row_q8_k(&x);
            let x_dq: Vec<f32> = y
                .qs
                .iter()
                .enumerate()
                .map(|(i, &q)| q as f32 * y.d[i / 256])
                .collect();

            let mk_rows = |block_bytes: usize, seed_mul: usize| -> Vec<Vec<u8>> {
                (0..4)
                    .map(|r| {
                        let mut buf = vec![0u8; n_blocks * block_bytes];
                        for b in 0..n_blocks {
                            let off = b * block_bytes;
                            let d = f16::from_f32(0.15 + 0.07 * ((r * 3 + b) as f32));
                            buf[off..off + 2].copy_from_slice(&d.to_le_bytes());
                            for i in 2..block_bytes {
                                buf[off + i] = ((i * seed_mul + r * 73 + b * 41 + 19) & 0xFF) as u8;
                            }
                        }
                        buf
                    })
                    .collect()
            };
            let check = |name: &str, got: f32, exp: f32| {
                let scale = exp.abs().max(1.0);
                assert!(
                    got.is_finite() && (got - exp).abs() < 2e-2 * scale,
                    "{name} mismatch: got={got} exp={exp} diff={}",
                    (got - exp).abs()
                );
            };

            let r_xxs = mk_rows(66, 53);
            let (q0, q1) = unsafe { dot_iq2_xxs_q8_k_2row_avx2(&r_xxs[0], &r_xxs[1], &y) };
            check("IQ2_XXS 2row r0", q0, dot_iq2_xxs_scalar(&r_xxs[0], &x_dq));
            check("IQ2_XXS 2row r1", q1, dot_iq2_xxs_scalar(&r_xxs[1], &x_dq));

            let r_xs = mk_rows(74, 41);
            let (q0, q1) = unsafe { dot_iq2_xs_q8_k_2row_avx2(&r_xs[0], &r_xs[1], &y) };
            check("IQ2_XS 2row r0", q0, dot_iq2_xs_scalar(&r_xs[0], &x_dq));
            check("IQ2_XS 2row r1", q1, dot_iq2_xs_scalar(&r_xs[1], &x_dq));

            let r_s = mk_rows(82, 67);
            let (q0, q1) = unsafe { dot_iq2_s_q8_k_2row_avx2(&r_s[0], &r_s[1], &y) };
            check("IQ2_S 2row r0", q0, dot_iq2_s_scalar(&r_s[0], &x_dq));
            check("IQ2_S 2row r1", q1, dot_iq2_s_scalar(&r_s[1], &x_dq));

            let r_1s = mk_rows(50, 29);
            let (q0, q1) = unsafe { dot_iq1_s_q8_k_2row_avx2(&r_1s[0], &r_1s[1], &y) };
            check("IQ1_S 2row r0", q0, dot_iq1_s_scalar(&r_1s[0], &x_dq));
            check("IQ1_S 2row r1", q1, dot_iq1_s_scalar(&r_1s[1], &x_dq));
            let (p0, p1, p2, p3) = unsafe {
                dot_iq1_s_q8_k_4row_avx2(&r_1s[0], &r_1s[1], &r_1s[2], &r_1s[3], &y)
            };
            check("IQ1_S 4row r0", p0, dot_iq1_s_scalar(&r_1s[0], &x_dq));
            check("IQ1_S 4row r1", p1, dot_iq1_s_scalar(&r_1s[1], &x_dq));
            check("IQ1_S 4row r2", p2, dot_iq1_s_scalar(&r_1s[2], &x_dq));
            check("IQ1_S 4row r3", p3, dot_iq1_s_scalar(&r_1s[3], &x_dq));
        }
    }

    #[test]
    fn iq_avx2_kernels_match_exact_scalar_reference_q8k() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.017).collect();
        let d_bytes = f16::from_f32(0.5).to_le_bytes();
        let mut b_xxs = vec![0u8; 66];
        b_xxs[0..2].copy_from_slice(&d_bytes);
        for i in 2..66 { b_xxs[i] = ((i * 53 + 17) & 0xFF) as u8; }
        let mut b_xs = vec![0u8; 74];
        b_xs[0..2].copy_from_slice(&d_bytes);
        for i in 2..74 { b_xs[i] = ((i * 41 + 9) & 0xFF) as u8; }
        let mut b_s = vec![0u8; 82];
        b_s[0..2].copy_from_slice(&d_bytes);
        for i in 2..82 { b_s[i] = ((i * 67 + 3) & 0xFF) as u8; }
        let mut b_1s = vec![0u8; 50];
        b_1s[0..2].copy_from_slice(&d_bytes);
        for i in 2..50 { b_1s[i] = ((i * 29 + 11) & 0xFF) as u8; }

        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            let y = quantize_row_q8_k(&x);
            let x_dq: Vec<f32> = y.qs.iter().enumerate().map(|(i, &q)| q as f32 * y.d[i / 256]).collect();
            let q_xxs = unsafe { dot_iq2_xxs_q8_k_avx2(&b_xxs, &y) };
            let (q_xxs0, q_xxs1) = unsafe { dot_iq2_xxs_q8_k_2row_avx2(&b_xxs, &b_xxs, &y) };
            let q_xs = unsafe { dot_iq2_xs_q8_k_avx2(&b_xs, &y) };
            let (q_xs0, q_xs1) = unsafe { dot_iq2_xs_q8_k_2row_avx2(&b_xs, &b_xs, &y) };
            let q_s = unsafe { dot_iq2_s_q8_k_avx2(&b_s, &y) };
            let (q_s0, q_s1) = unsafe { dot_iq2_s_q8_k_2row_avx2(&b_s, &b_s, &y) };
            let q_1s = unsafe { dot_iq1_s_q8_k_avx2(&b_1s, &y) };
            let (q_1s0, q_1s1) = unsafe { dot_iq1_s_q8_k_2row_avx2(&b_1s, &b_1s, &y) };
            let (q_1s40, q_1s41, q_1s42, q_1s43) = unsafe { dot_iq1_s_q8_k_4row_avx2(&b_1s, &b_1s, &b_1s, &b_1s, &y) };
            assert_eq!(q_1s40, q_1s);
            assert_eq!(q_1s41, q_1s);
            assert_eq!(q_1s42, q_1s);
            assert_eq!(q_1s43, q_1s);
            assert_eq!(q_xxs0, q_xxs);
            assert_eq!(q_xxs1, q_xxs);
            assert_eq!(q_xs0, q_xs);
            assert_eq!(q_xs1, q_xs);
            assert_eq!(q_s0, q_s);
            assert_eq!(q_s1, q_s);
            assert_eq!(q_1s0, q_1s);
            assert_eq!(q_1s1, q_1s);
            let d_xxs = dot_iq2_xxs_scalar(&b_xxs, &x_dq);
            let d_xs = dot_iq2_xs_scalar(&b_xs, &x_dq);
            let d_s = dot_iq2_s_scalar(&b_s, &x_dq);
            let d_1s = dot_iq1_s_scalar(&b_1s, &x_dq);
            assert!((q_xxs - d_xxs).abs() < 1e-3, "IQ2_XXS Q8K {q_xxs} vs {d_xxs}");
            assert!((q_xs - d_xs).abs() < 1e-3, "IQ2_XS Q8K {q_xs} vs {d_xs}");
            assert!((q_s - d_s).abs() < 1e-3, "IQ2_S Q8K {q_s} vs {d_s}");
            assert!((q_1s - d_1s).abs() < 1e-3, "IQ1_S Q8K {q_1s} vs {d_1s}");

            let mut b_q2 = vec![0u8; 4 * 18];
            for sb in 0..4 {
                b_q2[sb * 18..sb * 18 + 2].copy_from_slice(&f16::from_f32(0.25 + sb as f32 * 0.1).to_le_bytes());
                for j in 2..18 {
                    b_q2[sb * 18 + j] = ((sb * 71 + j * 37 + 5) & 0xFF) as u8;
                }
            }
            let q_q2 = unsafe { dot_q2_0_q8_k_avx2(&b_q2, &y) };
            let d_q2 = crate::quants::dot_q2_0_f32(&b_q2, &x_dq);
            assert!((q_q2 - d_q2).abs() < 1e-3, "Q2_0 Q8K {q_q2} vs {d_q2}");

            // Reusable Q8KRow produces bit-exact output vs fresh allocation.
            let mut reused = Q8KRow::empty();
            quantize_row_q8_k_into(&x, &mut reused);
            assert_eq!(reused.d, y.d);
            assert_eq!(reused.qs, y.qs);
            assert_eq!(reused.bsums, y.bsums);

            // Verify AVX2 quantize_row_q8_k_into matches scalar reference (within 1 LSB on ties).
            let x_big: Vec<f32> = (0..1024)
                .map(|i| ((i as f32) * 0.137).sin() * 3.5 + ((i as f32) * 0.031).cos())
                .collect();
            let y_avx = quantize_row_q8_k(&x_big);
            let mut y_sc = Q8KRow::empty();
            quantize_row_q8_k_into_scalar(&x_big, &mut y_sc);
            assert_eq!(y_avx.d.len(), y_sc.d.len());
            for (bi, (&a, &b)) in y_avx.d.iter().zip(y_sc.d.iter()).enumerate() {
                assert!((a - b).abs() < 1e-6, "q8k d[{bi}]: {a} vs {b}");
            }
            for (i, (&a, &b)) in y_avx.qs.iter().zip(y_sc.qs.iter()).enumerate() {
                assert!((a as i32 - b as i32).abs() <= 1, "q8k qs[{i}]: {a} vs {b}");
            }
            for (g, (&a, &b)) in y_avx.bsums.iter().zip(y_sc.bsums.iter()).enumerate() {
                let expected: i16 = y_avx.qs[g * 16..(g + 1) * 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum();
                assert_eq!(a, expected, "q8k bsum[{g}]: {a} vs {expected}");
                assert!((a as i32 - b as i32).abs() <= 16, "q8k bsum[{g}] vs scalar: {a} vs {b}");
            }

            // Multi-X Q2_0 x Q8_K matches single-X across chunk boundary (m_cnt = 11 > 8).
            let ys_multi: Vec<Q8KRow> = (0..11)
                .map(|m| {
                    let xm: Vec<f32> = (0..256)
                        .map(|i| (((i + m * 17) as f32) * 0.19).sin() * (1.0 + m as f32 * 0.07))
                        .collect();
                    quantize_row_q8_k(&xm)
                })
                .collect();
            let mut outs_multi = vec![0.0f32; 11];
            unsafe { dot_q2_0_q8_k_multi_avx2(&b_q2, &ys_multi, &mut outs_multi) };
            for (m, ym) in ys_multi.iter().enumerate() {
                let ref_v = unsafe { dot_q2_0_q8_k_avx2(&b_q2, ym) };
                assert!(
                    (outs_multi[m] - ref_v).abs() < 1e-3,
                    "multi-X m={m}: got {} vs ref {ref_v}",
                    outs_multi[m]
                );
            }
        }
    }

    #[test]
    fn iq4xs_and_q4k_q8k_avx2_match_reference() {
        #[cfg(target_arch = "x86_64")]
        if !has_avx2_fma() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let x: Vec<f32> = (0..512)
                .map(|i| ((i as f32) * 0.173).sin() * 2.3 + ((i as f32) * 0.041).cos() * 0.7)
                .collect();
            let y = quantize_row_q8_k(&x);
            let mut x_dq = vec![0.0f32; 512];
            for bi in 0..2 {
                for j in 0..256 {
                    x_dq[bi * 256 + j] = y.d[bi] * y.qs[bi * 256 + j] as f32;
                }
            }

            // Two distinct IQ4_XS rows (2 super-blocks = 512 cols).
            let mut iq0 = vec![0u8; 2 * 136];
            let mut iq1 = vec![0u8; 2 * 136];
            for bi in 0..2 {
                iq0[bi * 136..bi * 136 + 2].copy_from_slice(&f16::from_f32(0.03 + bi as f32 * 0.02).to_le_bytes());
                iq1[bi * 136..bi * 136 + 2].copy_from_slice(&f16::from_f32(0.05 - bi as f32 * 0.01).to_le_bytes());
                iq0[bi * 136 + 2..bi * 136 + 4].copy_from_slice(&0x3A55u16.to_le_bytes());
                iq1[bi * 136 + 2..bi * 136 + 4].copy_from_slice(&0x9C1Eu16.to_le_bytes());
                for j in 4..136 {
                    iq0[bi * 136 + j] = ((bi * 97 + j * 31 + 11) & 0xFF) as u8;
                    iq1[bi * 136 + j] = ((bi * 53 + j * 73 + 29) & 0xFF) as u8;
                }
            }
            let iq0_q = unsafe { dot_iq4_xs_q8_k_avx2(&iq0, &y) };
            let iq1_q = unsafe { dot_iq4_xs_q8_k_avx2(&iq1, &y) };
            let (iq0_2, iq1_2) = unsafe { dot_iq4_xs_q8_k_2row_avx2(&iq0, &iq1, &y) };
            let iq0_r = crate::quants::dot_iq4_xs_f32(&iq0, &x_dq);
            let iq1_r = crate::quants::dot_iq4_xs_f32(&iq1, &x_dq);
            assert_eq!(iq0_2, iq0_q);
            assert_eq!(iq1_2, iq1_q);
            assert!((iq0_q - iq0_r).abs() < 1e-2, "IQ4_XS r0 {iq0_q} vs {iq0_r}");
            assert!((iq1_q - iq1_r).abs() < 1e-2, "IQ4_XS r1 {iq1_q} vs {iq1_r}");

            // Two distinct Q4_K rows (2 super-blocks = 512 cols).
            let mut q40 = vec![0u8; 2 * 144];
            let mut q41 = vec![0u8; 2 * 144];
            for bi in 0..2 {
                q40[bi * 144..bi * 144 + 2].copy_from_slice(&f16::from_f32(0.08 + bi as f32 * 0.03).to_le_bytes());
                q40[bi * 144 + 2..bi * 144 + 4].copy_from_slice(&f16::from_f32(0.04).to_le_bytes());
                q41[bi * 144..bi * 144 + 2].copy_from_slice(&f16::from_f32(0.11).to_le_bytes());
                q41[bi * 144 + 2..bi * 144 + 4].copy_from_slice(&f16::from_f32(0.02 + bi as f32 * 0.01).to_le_bytes());
                for j in 4..144 {
                    q40[bi * 144 + j] = ((bi * 41 + j * 19 + 7) & 0xFF) as u8;
                    q41[bi * 144 + j] = ((bi * 89 + j * 43 + 3) & 0xFF) as u8;
                }
            }
            let q40_q = unsafe { dot_q4_k_q8_k_row_avx2(&q40, &y) };
            let q41_q = unsafe { dot_q4_k_q8_k_row_avx2(&q41, &y) };
            let (q40_2, q41_2) = unsafe { dot_q4_k_q8_k_row_2row_avx2(&q40, &q41, &y) };
            let q40_r = crate::dot_q4_k_f32(&q40, &x_dq);
            let q41_r = crate::dot_q4_k_f32(&q41, &x_dq);
            assert_eq!(q40_2, q40_q);
            assert_eq!(q41_2, q41_q);
            assert!((q40_q - q40_r).abs() < 1e-2, "Q4_K r0 {q40_q} vs {q40_r}");
            assert!((q41_q - q41_r).abs() < 1e-2, "Q4_K r1 {q41_q} vs {q41_r}");
        }
    }
}
