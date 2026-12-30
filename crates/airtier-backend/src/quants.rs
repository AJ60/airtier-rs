use half::{bf16, f16};

/// Standard llama.cpp non-linear 4-bit lookup table shared by `IQ4_NL` and `IQ4_XS`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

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
    }
}
