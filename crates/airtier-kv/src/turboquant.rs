//! Pure-Rust `TurboQuant3` KV cache codec: deterministic Rademacher sign-flip +
//! Fast Walsh-Hadamard Transform (FWHT) rotation followed by 3-bit Lloyd-Max Gaussian
//! quantization with a single `f16` RMS scale per group (`group = min(dim, 128)`).
//!
//! Storage density for `group = 128`:
//! - 3-bit packed indices: `128 * 3 / 8 = 48 bytes`
//! - 1 `f16` RMS scale: `2 bytes`
//! - Total: `50 bytes / 128 elems = 12.5 bytes / 32 elems` (**~5.12x smaller than `F16`**).
//!
//! Orthogonality & linearity properties:
//! - `q · k == R(q) · R(k)`: attention scores can be computed directly in the rotated
//!   domain without inverse-transforming cached keys.
//! - `∑ w_t v_t == R^{-1}(∑ w_t R(v_t))`: only one inverse FWHT is needed on the final
//!   weighted value output vector instead of per token.

use half::f16;

/// Default rotation & normalization group size (matches standard Transformer `head_dim = 128`).
pub const TURBO3_GROUP_SIZE: usize = 128;

/// Optimal 8-level Lloyd-Max centroids for standard normal $\mathcal{N}(0, 1)$.
pub const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_992_7,
    -1.344_009_1,
    -0.756_005_3,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_3,
    1.344_009_1,
    2.151_992_7,
];

/// Midpoint decision boundaries between adjacent `LLOYD_MAX_3BIT` centroids.
const BOUNDARIES_3BIT: [f32; 7] = [
    0.5 * (LLOYD_MAX_3BIT[0] + LLOYD_MAX_3BIT[1]),
    0.5 * (LLOYD_MAX_3BIT[1] + LLOYD_MAX_3BIT[2]),
    0.5 * (LLOYD_MAX_3BIT[2] + LLOYD_MAX_3BIT[3]),
    0.5 * (LLOYD_MAX_3BIT[3] + LLOYD_MAX_3BIT[4]),
    0.5 * (LLOYD_MAX_3BIT[4] + LLOYD_MAX_3BIT[5]),
    0.5 * (LLOYD_MAX_3BIT[5] + LLOYD_MAX_3BIT[6]),
    0.5 * (LLOYD_MAX_3BIT[6] + LLOYD_MAX_3BIT[7]),
];

/// Exact packed byte count for `dim` elements in `TurboQuant3` format.
#[inline]
pub fn turbo3_packed_bytes(dim: usize) -> usize {
    // Pack 8 × 3-bit indices into 3 bytes (rounded up per group of 8).
    let n_octets = (dim + 7) / 8;
    n_octets * 3
}

/// Number of `f16` RMS scale values per `dim`-element vector.
#[inline]
pub fn turbo3_num_scales(dim: usize) -> usize {
    (dim + TURBO3_GROUP_SIZE - 1) / TURBO3_GROUP_SIZE
}

/// Total bytes per `dim`-element vector (packed 3-bit indices + `f16` RMS scales).
#[inline]
pub fn turbo3_bytes_per_vec(dim: usize) -> usize {
    turbo3_packed_bytes(dim) + turbo3_num_scales(dim) * 2
}

/// Deterministic Rademacher sign (`+1.0` or `-1.0`) for `(seed, idx)` via SplitMix64.
#[inline]
fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut z = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = z ^ (z >> 31);
    if (z & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Normalized in-place Fast Walsh-Hadamard Transform (`buf.len()` must be a power of 2).
#[inline]
pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "FWHT length must be a power of 2");
    if n <= 1 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Deterministic orthogonal rotation `R(x) = H * diag(s) * x` in-place.
/// Non-power-of-2 slices are left untouched (safe fallback).
#[inline]
pub fn rotate_inplace(buf: &mut [f32], seed: u64) {
    if !buf.len().is_power_of_two() {
        return;
    }
    for (i, v) in buf.iter_mut().enumerate() {
        *v *= rademacher_sign(seed, i);
    }
    fwht_inplace(buf);
}

/// Exact inverse orthogonal rotation `R^{-1}(y) = diag(s) * H * y` in-place.
#[inline]
pub fn inverse_rotate_inplace(buf: &mut [f32], seed: u64) {
    if !buf.len().is_power_of_two() {
        return;
    }
    fwht_inplace(buf);
    for (i, v) in buf.iter_mut().enumerate() {
        *v *= rademacher_sign(seed, i);
    }
}

#[inline]
fn quantize_scalar_3bit(z: f32) -> u8 {
    let mut idx = 0u8;
    while (idx as usize) < BOUNDARIES_3BIT.len() && z > BOUNDARIES_3BIT[idx as usize] {
        idx += 1;
    }
    idx
}

#[inline]
fn pack_8_3bit(q: [u8; 8]) -> [u8; 3] {
    let bits: u32 = (q[0] as u32 & 7)
        | ((q[1] as u32 & 7) << 3)
        | ((q[2] as u32 & 7) << 6)
        | ((q[3] as u32 & 7) << 9)
        | ((q[4] as u32 & 7) << 12)
        | ((q[5] as u32 & 7) << 15)
        | ((q[6] as u32 & 7) << 18)
        | ((q[7] as u32 & 7) << 21);
    [bits as u8, (bits >> 8) as u8, (bits >> 16) as u8]
}

#[inline]
fn unpack_8_3bit(b: [u8; 3]) -> [u8; 8] {
    let bits: u32 = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
    [
        (bits & 7) as u8,
        ((bits >> 3) & 7) as u8,
        ((bits >> 6) & 7) as u8,
        ((bits >> 9) & 7) as u8,
        ((bits >> 12) & 7) as u8,
        ((bits >> 15) & 7) as u8,
        ((bits >> 18) & 7) as u8,
        ((bits >> 21) & 7) as u8,
    ]
}

/// Derive a deterministic per-`(layer, group)` seed.
#[inline]
pub fn group_seed(layer: usize, group_idx: usize) -> u64 {
    0xA5A5_5A5A_1234_5678u64
        ^ (layer as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (group_idx as u64).wrapping_mul(0xA24B_AED4_963E_E407)
}

/// Encode one `dim`-element `f32` vector into `TurboQuant3` (`scales_out` + `packed_out`).
pub fn encode_turbo3_slot(
    layer: usize,
    src: &[f32],
    scales_out: &mut [f16],
    packed_out: &mut [u8],
) {
    let dim = src.len();
    let mut tmp = [0.0f32; TURBO3_GROUP_SIZE];
    let mut p_off = 0usize;
    for (g, chunk) in src.chunks(TURBO3_GROUP_SIZE).enumerate() {
        let len = chunk.len();
        tmp[..len].copy_from_slice(chunk);
        if len.is_power_of_two() {
            rotate_inplace(&mut tmp[..len], group_seed(layer, g));
        }
        let sum_sq: f32 = tmp[..len].iter().map(|&v| v * v).sum();
        let rms = (sum_sq / (len.max(1) as f32)).sqrt();
        scales_out[g] = f16::from_f32(rms);
        let inv_rms = if rms > 0.0 { 1.0 / rms } else { 0.0 };

        let mut i = 0usize;
        while i < len {
            let mut q = [3u8; 8];
            for k in 0..8 {
                if i + k < len {
                    q[k] = quantize_scalar_3bit(tmp[i + k] * inv_rms);
                }
            }
            let packed = pack_8_3bit(q);
            packed_out[p_off..p_off + 3].copy_from_slice(&packed);
            p_off += 3;
            i += 8;
        }
    }
    let _ = dim;
}

/// Decode one `TurboQuant3` slot back to original-domain `f32`.
pub fn decode_turbo3_slot(
    layer: usize,
    dim: usize,
    scales_in: &[f16],
    packed_in: &[u8],
    dst: &mut [f32],
) {
    let mut p_off = 0usize;
    let mut d_off = 0usize;
    let mut g = 0usize;
    while d_off < dim {
        let len = TURBO3_GROUP_SIZE.min(dim - d_off);
        let rms = scales_in[g].to_f32();
        let mut i = 0usize;
        while i < len {
            let q = unpack_8_3bit([packed_in[p_off], packed_in[p_off + 1], packed_in[p_off + 2]]);
            p_off += 3;
            for k in 0..8 {
                if i + k < len {
                    dst[d_off + i + k] = LLOYD_MAX_3BIT[q[k] as usize] * rms;
                }
            }
            i += 8;
        }
        if len.is_power_of_two() {
            inverse_rotate_inplace(&mut dst[d_off..d_off + len], group_seed(layer, g));
        }
        d_off += len;
        g += 1;
    }
}

/// Compute exact rotated-domain dot product `q · k` without inverse-transforming `k`.
/// Caller pre-rotates `q` once per query step with `rotate_query_turbo3`.
#[inline]
pub fn dot_rotated_turbo3(dim: usize, q_rot: &[f32], scales_k: &[f16], packed_k: &[u8]) -> f32 {
    let mut total = 0.0f32;
    let mut p_off = 0usize;
    let mut d_off = 0usize;
    let mut g = 0usize;
    while d_off < dim {
        let len = TURBO3_GROUP_SIZE.min(dim - d_off);
        let rms = scales_k[g].to_f32();
        let mut g_acc = 0.0f32;
        let mut i = 0usize;
        while i < len {
            let q_idx = unpack_8_3bit([packed_k[p_off], packed_k[p_off + 1], packed_k[p_off + 2]]);
            p_off += 3;
            for k in 0..8 {
                if i + k < len {
                    g_acc += q_rot[d_off + i + k] * LLOYD_MAX_3BIT[q_idx[k] as usize];
                }
            }
            i += 8;
        }
        total += g_acc * rms;
        d_off += len;
        g += 1;
    }
    total
}

/// Pre-rotate a query vector once per decoding step for reuse across all cached keys.
pub fn rotate_query_turbo3(layer: usize, q: &[f32], q_rot_out: &mut [f32]) {
    q_rot_out.copy_from_slice(q);
    for (g, chunk) in q_rot_out.chunks_mut(TURBO3_GROUP_SIZE).enumerate() {
        if chunk.len().is_power_of_two() {
            rotate_inplace(chunk, group_seed(layer, g));
        }
    }
}

/// Accumulate `weight * R(v_decoded)` in the rotated domain so the caller can invoke
/// `inverse_rotate_v_sum` exactly **once** after iterating over all cached tokens.
#[inline]
pub fn accum_rotated_turbo3_v(
    dim: usize,
    weight: f32,
    scales_v: &[f16],
    packed_v: &[u8],
    out_rot: &mut [f32],
) {
    let mut p_off = 0usize;
    let mut d_off = 0usize;
    let mut g = 0usize;
    while d_off < dim {
        let len = TURBO3_GROUP_SIZE.min(dim - d_off);
        let w_rms = weight * scales_v[g].to_f32();
        let mut i = 0usize;
        while i < len {
            let q_idx = unpack_8_3bit([packed_v[p_off], packed_v[p_off + 1], packed_v[p_off + 2]]);
            p_off += 3;
            for k in 0..8 {
                if i + k < len {
                    out_rot[d_off + i + k] += w_rms * LLOYD_MAX_3BIT[q_idx[k] as usize];
                }
            }
            i += 8;
        }
        d_off += len;
        g += 1;
    }
}

/// Apply the single inverse rotation to an accumulated weighted `V` output vector.
pub fn inverse_rotate_v_sum(layer: usize, out_rot: &mut [f32]) {
    for (g, chunk) in out_rot.chunks_mut(TURBO3_GROUP_SIZE).enumerate() {
        if chunk.len().is_power_of_two() {
            inverse_rotate_inplace(chunk, group_seed(layer, g));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_rotation_is_orthogonal_and_invertible() {
        let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let mut rot = orig.clone();
        rotate_inplace(&mut rot, 12345);
        // L2 norm preserved.
        let n0: f32 = orig.iter().map(|v| v * v).sum();
        let n1: f32 = rot.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-3, "norm drift: {n0} vs {n1}");
        // Inverse recovers original.
        inverse_rotate_inplace(&mut rot, 12345);
        let max_err = orig
            .iter()
            .zip(rot.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "max_err={max_err}");
    }

    #[test]
    fn turbo3_rotated_dot_and_linear_v_match_decoded() {
        let dim = 256usize;
        let q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.17).cos()).collect();
        let k: Vec<f32> = (0..dim)
            .map(|i| if i == 37 { 18.0 } else { ((i as f32) * 0.29).sin() })
            .collect();
        let mut scales = vec![f16::ZERO; turbo3_num_scales(dim)];
        let mut packed = vec![0u8; turbo3_packed_bytes(dim)];
        encode_turbo3_slot(3, &k, &mut scales, &mut packed);

        let mut decoded = vec![0.0f32; dim];
        decode_turbo3_slot(3, dim, &scales, &packed, &mut decoded);

        let mut q_rot = vec![0.0f32; dim];
        rotate_query_turbo3(3, &q, &mut q_rot);
        let dot_fast = dot_rotated_turbo3(dim, &q_rot, &scales, &packed);
        let dot_dec: f32 = q.iter().zip(decoded.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_fast - dot_dec).abs() < 1e-3, "dot {dot_fast} vs {dot_dec}");

        let mut v_rot = vec![0.0f32; dim];
        accum_rotated_turbo3_v(dim, 0.75, &scales, &packed, &mut v_rot);
        inverse_rotate_v_sum(3, &mut v_rot);
        let max_v_err = v_rot
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - 0.75 * b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_v_err < 1e-3, "max_v_err={max_v_err}");
    }
}
