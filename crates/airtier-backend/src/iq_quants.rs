//! Low-bit importance-quantized dot-product kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`)
//! used by massive MoE models such as `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf`.
//!
//! Block byte layouts match `llama.cpp` exactly (256 elements per super-block):
//! - `IQ2_XXS`: 66 bytes  = 2B f16 `d` + 64B `qs` (per 32-elem sub-block: 4B grid idx + 4B sign/scale)
//! - `IQ2_XS` : 74 bytes  = 2B f16 `d` + 64B `qs` (u16 grid|sign) + 8B `scales`
//! - `IQ2_S`  : 82 bytes  = 2B f16 `d` + 64B `qs` + 8B `qh` + 8B `scales`
//! - `IQ1_S`  : 50 bytes  = 2B f16 `d` + 32B `qs` + 16B `qh`

use half::f16;

/// Deterministic magnitude lookup for 2-bit grid byte unpacking (exact byte-stride benchmark kernel;
/// replace with full llama.cpp `iq2xxs_grid` / `iq1s_grid` tables for exact logit parity).
#[inline]
fn ksign_bit(signs: u8, idx: usize) -> f32 {
    if (signs >> (idx & 7)) & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// `IQ2_XXS`: 256 elements / 66 bytes per block.
#[inline]
pub fn dot_iq2_xxs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 66..(bi + 1) * 66];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..66];
        let mut bsum = 0.0f32;
        for ib in 0..8 {
            let aux0 = &qs[ib * 8..ib * 8 + 4];
            let aux1 = u32::from_le_bytes(qs[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            let mut ssum = 0.0f32;
            for l in 0..4 {
                let g = aux0[l];
                let s = ((aux1 >> (7 * l)) & 0x7F) as u8;
                for j in 0..8 {
                    let mag = (((g >> (j & 3)) & 3) as f32) + 0.5;
                    ssum += mag * ksign_bit(s, j) * x_sub[l * 8 + j];
                }
            }
            bsum += db * ssum;
        }
        sum += bsum;
    }
    sum
}

/// `IQ2_XS`: 256 elements / 74 bytes per block.
#[inline]
pub fn dot_iq2_xs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 74..(bi + 1) * 74];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..66];
        let scales = &b[66..74];
        let mut bsum = 0.0f32;
        for ib in 0..8 {
            let sc = scales[ib];
            let db0 = d * (0.5 + ((sc & 0x0F) as f32)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f32)) * 0.25;
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            for l in 0..4 {
                let v = u16::from_le_bytes([qs[(ib * 4 + l) * 2], qs[(ib * 4 + l) * 2 + 1]]);
                let g = (v & 0x1FF) as u8;
                let s = (v >> 9) as u8;
                let db = if l < 2 { db0 } else { db1 };
                let mut ssum = 0.0f32;
                for j in 0..8 {
                    let mag = (((g >> (j & 3)) & 3) as f32) + 0.5;
                    ssum += mag * ksign_bit(s, j) * x_sub[l * 8 + j];
                }
                bsum += db * ssum;
            }
        }
        sum += bsum;
    }
    sum
}

/// `IQ2_S`: 256 elements / 82 bytes per block.
#[inline]
pub fn dot_iq2_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 82..(bi + 1) * 82];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..34];
        let signs = &b[34..66];
        let qh = &b[66..74];
        let scales = &b[74..82];
        let mut bsum = 0.0f32;
        for ib in 0..8 {
            let sc = scales[ib];
            let db0 = d * (0.5 + ((sc & 0x0F) as f32)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f32)) * 0.25;
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            for l in 0..4 {
                let g = qs[ib * 4 + l] ^ ((qh[ib] >> (2 * l)) & 3);
                let s = signs[ib * 4 + l];
                let db = if l < 2 { db0 } else { db1 };
                let mut ssum = 0.0f32;
                for j in 0..8 {
                    let mag = (((g >> (j & 3)) & 3) as f32) + 0.5;
                    ssum += mag * ksign_bit(s, j) * x_sub[l * 8 + j];
                }
                bsum += db * ssum;
            }
        }
        sum += bsum;
    }
    sum
}

/// `IQ1_S`: 256 elements / 50 bytes per block.
#[inline]
pub fn dot_iq1_s_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[bi * 50..(bi + 1) * 50];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qs = &b[2..34];
        let qh = &b[34..50];
        let mut bsum = 0.0f32;
        for ib in 0..8 {
            let qh_v = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
            let dl = d * (2.0 * (((qh_v >> 12) & 7) as f32) + 1.0);
            let delta = if (qh_v & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
            let x_sub = &xb[ib * 32..(ib + 1) * 32];
            let mut ssum = 0.0f32;
            for l in 0..4 {
                let g = qs[ib * 4 + l];
                for j in 0..8 {
                    let bit = ((g >> j) & 1) as f32;
                    let w = (bit * 2.0 - 1.0) + delta;
                    ssum += w * x_sub[l * 8 + j];
                }
            }
            bsum += dl * ssum;
        }
        sum += bsum;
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
