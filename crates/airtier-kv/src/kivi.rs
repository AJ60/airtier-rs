//! Pure-Rust `Kivi4` asymmetric 4-bit KV cache codec:
//! - **Keys (`K`):** **per-channel** asymmetric 4-bit quantization across a full
//!   `block_size`-token page (isolates persistent channel outliers that dominate attention routing).
//!   Newest/active tokens stay lossless in an `f16` tail buffer until a slot group is closed.
//! - **Values (`V`):** **per-token** asymmetric 4-bit quantization with group size
//!   `KIVI_V_GROUP = 128` (`min`/`scale` in `f16`).
//!
//! Storage density (`kv_dim = 512`, `block_size = 16`, `group = 128`):
//! - Per-token `V`: `512 * 0.5 B` + `4 * 4 B` (`min`+`scale` `f16`) = `272 B` (`17.0 B / 32 elems`).
//! - Closed-page `K`: `512 * 16 * 0.5 B` + `512 * 4 B` = `6144 B / 16 toks` (`24.0 B / 32 elems` at `bs=16`,
//!   approaching `16 B / 32 elems` at larger pages). Note: open partial blocks retain exact `f16`.

use half::f16;

/// Per-token group size for asymmetric 4-bit `V` quantization.
pub const KIVI_V_GROUP: usize = 128;

#[inline]
pub fn kivi_v_num_groups(dim: usize) -> usize {
    (dim + KIVI_V_GROUP - 1) / KIVI_V_GROUP
}

#[inline]
pub fn kivi_packed_bytes(dim: usize) -> usize {
    (dim + 1) / 2
}

/// Approximate steady-state bytes per `dim`-element vector (averaged over `K` & `V`).
#[inline]
pub fn kivi4_bytes_per_vec(dim: usize) -> usize {
    let packed = kivi_packed_bytes(dim);
    let v_meta = kivi_v_num_groups(dim) * 4;
    packed + v_meta
}

/// Encode one token's `V` vector (per-token, group size `KIVI_V_GROUP`) into 4-bit asymmetric form.
pub fn encode_kivi4_v_slot(
    src: &[f32],
    mins_out: &mut [f16],
    scales_out: &mut [f16],
    packed_out: &mut [u8],
) {
    let mut p_off = 0usize;
    for (g, chunk) in src.chunks(KIVI_V_GROUP).enumerate() {
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &v in chunk {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let scale = if vmax > vmin {
            (vmax - vmin) / 15.0
        } else {
            0.0
        };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        mins_out[g] = f16::from_f32(vmin);
        scales_out[g] = f16::from_f32(scale);
        for pair in chunk.chunks(2) {
            let q0 = ((pair[0] - vmin) * inv_scale).round().clamp(0.0, 15.0) as u8;
            let q1 = pair
                .get(1)
                .map(|&v| ((v - vmin) * inv_scale).round().clamp(0.0, 15.0) as u8)
                .unwrap_or(0);
            packed_out[p_off] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            p_off += 1;
        }
    }
}

/// Decode one token's asymmetric 4-bit `V` slot back to `f32`.
pub fn decode_kivi4_v_slot(
    dim: usize,
    mins_in: &[f16],
    scales_in: &[f16],
    packed_in: &[u8],
    dst: &mut [f32],
) {
    let mut p_off = 0usize;
    let mut d_off = 0usize;
    let mut g = 0usize;
    while d_off < dim {
        let len = KIVI_V_GROUP.min(dim - d_off);
        let vmin = mins_in[g].to_f32();
        let scale = scales_in[g].to_f32();
        let mut i = 0usize;
        while i < len {
            let byte = packed_in[p_off];
            p_off += 1;
            dst[d_off + i] = vmin + (byte & 0x0F) as f32 * scale;
            if i + 1 < len {
                dst[d_off + i + 1] = vmin + ((byte >> 4) & 0x0F) as f32 * scale;
            }
            i += 2;
        }
        d_off += len;
        g += 1;
    }
}

/// Encode a full per-channel `K` page of `block_size` tokens (`src` layout: `[slot * kv_dim + ch]`).
/// Output `packed_out` layout: `[slot * packed_dim + byte]`, with `mins_out[ch]` and `scales_out[ch]`.
pub fn encode_kivi4_k_page_per_channel(
    kv_dim: usize,
    block_size: usize,
    tail_f16: &[f16],
    mins_out: &mut [f16],
    scales_out: &mut [f16],
    packed_out: &mut [u8],
) {
    let packed_dim = kivi_packed_bytes(kv_dim);
    // Pass 1: find per-channel min/max across all `block_size` tokens.
    for ch in 0..kv_dim {
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for slot in 0..block_size {
            let v = tail_f16[slot * kv_dim + ch].to_f32();
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let scale = if vmax > vmin {
            (vmax - vmin) / 15.0
        } else {
            0.0
        };
        mins_out[ch] = f16::from_f32(vmin);
        scales_out[ch] = f16::from_f32(scale);
    }
    // Pass 2: quantize and pack pairs of channels per slot.
    for slot in 0..block_size {
        let s_base = slot * kv_dim;
        let p_base = slot * packed_dim;
        let mut c = 0usize;
        let mut bi = 0usize;
        while c < kv_dim {
            let s0 = scales_out[c].to_f32();
            let inv0 = if s0 > 0.0 { 1.0 / s0 } else { 0.0 };
            let q0 = ((tail_f16[s_base + c].to_f32() - mins_out[c].to_f32()) * inv0)
                .round()
                .clamp(0.0, 15.0) as u8;
            let q1 = if c + 1 < kv_dim {
                let s1 = scales_out[c + 1].to_f32();
                let inv1 = if s1 > 0.0 { 1.0 / s1 } else { 0.0 };
                ((tail_f16[s_base + c + 1].to_f32() - mins_out[c + 1].to_f32()) * inv1)
                    .round()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            packed_out[p_base + bi] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            c += 2;
            bi += 1;
        }
    }
}

/// Decode one token's per-channel quantized `K` slot back to `f32`.
#[inline]
pub fn decode_kivi4_k_slot(
    kv_dim: usize,
    mins_in: &[f16],
    scales_in: &[f16],
    packed_slot: &[u8],
    dst: &mut [f32],
) {
    let mut c = 0usize;
    let mut bi = 0usize;
    while c < kv_dim {
        let byte = packed_slot[bi];
        bi += 1;
        dst[c] = mins_in[c].to_f32() + (byte & 0x0F) as f32 * scales_in[c].to_f32();
        if c + 1 < kv_dim {
            dst[c + 1] = mins_in[c + 1].to_f32()
                + ((byte >> 4) & 0x0F) as f32 * scales_in[c + 1].to_f32();
        }
        c += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kivi4_per_channel_preserves_extreme_outlier_channel() {
        let kv_dim = 128usize;
        let bs = 16usize;
        // Channel 7 is a persistent outlier (~40.0), other channels are ~[-0.5, 0.5].
        let mut tail = vec![f16::ZERO; bs * kv_dim];
        for s in 0..bs {
            for c in 0..kv_dim {
                let v = if c == 7 {
                    40.0 + (s as f32) * 0.1
                } else {
                    ((s * 17 + c * 3) as f32).sin() * 0.5
                };
                tail[s * kv_dim + c] = f16::from_f32(v);
            }
        }
        let mut mins = vec![f16::ZERO; kv_dim];
        let mut scales = vec![f16::ZERO; kv_dim];
        let mut packed = vec![0u8; bs * kivi_packed_bytes(kv_dim)];
        encode_kivi4_k_page_per_channel(kv_dim, bs, &tail, &mut mins, &mut scales, &mut packed);

        let pdim = kivi_packed_bytes(kv_dim);
        let mut out = vec![0.0f32; kv_dim];
        decode_kivi4_k_slot(kv_dim, &mins, &scales, &packed[5 * pdim..6 * pdim], &mut out);
        // Normal channels keep tiny error even though channel 7 is 40.5!
        for c in 0..kv_dim {
            let expected = tail[5 * kv_dim + c].to_f32();
            assert!((out[c] - expected).abs() < 0.08, "ch {c}: {} vs {}", out[c], expected);
        }
    }
}
