#[cfg(feature = "cuda")]
pub mod cuda;
pub mod iq_quants;
pub mod quants;
pub mod simd;

use airtier_format::GgmlType;
use half::f16;
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("unsupported tensor dtype for op: {0:?}")]
    UnsupportedType(GgmlType),
    #[error("shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: usize, got: usize },
    #[error("CUDA device unavailable")]
    CudaUnavailable,
}

/// Type-erased runtime backend selector so `airtier-server` can run on either CPU or CUDA.
pub enum DynamicBackend {
    Cpu(CpuBackend),
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaBackend),
}

impl ComputeBackend for DynamicBackend {
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.rmsnorm(x, weight, eps, out),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.rmsnorm(x, weight, eps, out),
        }
    }

    fn rope(&self, qk: &mut [f32], head_dim: usize, pos: usize, theta_base: f32) {
        match self {
            Self::Cpu(b) => b.rope(qk, head_dim, pos, theta_base),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.rope(qk, head_dim, pos, theta_base),
        }
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.swiglu(gate, up, out),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.swiglu(gate, up, out),
        }
    }

    fn softmax(&self, x: &mut [f32]) {
        match self {
            Self::Cpu(b) => b.softmax(x),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.softmax(x),
        }
    }

    fn matvec(
        &self,
        weight: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.matvec(weight, weight_type, rows, cols, x, out),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.matvec(weight, weight_type, rows, cols, x, out),
        }
    }
}

/// Hardware compute abstraction implemented by CPU (AVX2/rayon) and future CUDA (`sm_86+`).
pub trait ComputeBackend: Send + Sync {
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), BackendError>;
    fn rope(&self, qk: &mut [f32], head_dim: usize, pos: usize, theta_base: f32);
    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), BackendError>;
    fn softmax(&self, x: &mut [f32]);
    fn matvec(
        &self,
        weight: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError>;
}

/// Multi-threaded CPU reference backend using `rayon`.
#[derive(Debug, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

/// Dequantize a `Q4_K` super-block row (256 elements / 144 bytes per block) into `out`.
pub fn dequant_q4_k_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (block_idx, out_block) in out.chunks_exact_mut(256).enumerate() {
        let b = &row_bytes[block_idx * 144..(block_idx + 1) * 144];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qs = &b[16..144];
        let mut is = 0usize;
        let mut q_off = 0usize;
        for j in (0..256).step_by(64) {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            for l in 0..32 {
                out_block[j + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - min1;
            }
            for l in 0..32 {
                out_block[j + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
            }
            q_off += 32;
            is += 2;
        }
    }
}

/// Dequantize a single `Q6_K`-quantized row (256 elements / 210 bytes per block).
pub fn dequant_q6_k_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (block_idx, y) in out.chunks_exact_mut(256).enumerate() {
        let b = &row_bytes[block_idx * 210..(block_idx + 1) * 210];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        for n in (0..256).step_by(128) {
            let ql_b = &ql[n / 2..];
            let qh_b = &qh[n / 4..];
            let sc_b = &sc[n / 16..];
            let y_b = &mut y[n..n + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_b[l] & 0x0F) | (((qh_b[l] >> 0) & 3) << 4)) as i8) - 32;
                let q2 = (((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql_b[l] >> 4) | (((qh_b[l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql_b[l + 32] >> 4) | (((qh_b[l] >> 6) & 3) << 4)) as i8) - 32;
                y_b[l] = d * (sc_b[is] as i8 as f32) * (q1 as f32);
                y_b[l + 32] = d * (sc_b[is + 2] as i8 as f32) * (q2 as f32);
                y_b[l + 64] = d * (sc_b[is + 4] as i8 as f32) * (q3 as f32);
                y_b[l + 96] = d * (sc_b[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

/// Dot product of a `Q6_K`-quantized row against an `f32` vector without allocating.
#[inline]
pub fn dot_q6_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block_idx, xb) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[block_idx * 210..(block_idx + 1) * 210];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        for n in (0..256).step_by(128) {
            let ql_b = &ql[n / 2..];
            let qh_b = &qh[n / 4..];
            let sc_b = &sc[n / 16..];
            let x_b = &xb[n..n + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_b[l] & 0x0F) | (((qh_b[l] >> 0) & 3) << 4)) as i8) - 32;
                let q2 = (((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql_b[l] >> 4) | (((qh_b[l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql_b[l + 32] >> 4) | (((qh_b[l] >> 6) & 3) << 4)) as i8) - 32;
                sum += d * (sc_b[is] as i8 as f32) * (q1 as f32) * x_b[l];
                sum += d * (sc_b[is + 2] as i8 as f32) * (q2 as f32) * x_b[l + 32];
                sum += d * (sc_b[is + 4] as i8 as f32) * (q3 as f32) * x_b[l + 64];
                sum += d * (sc_b[is + 6] as i8 as f32) * (q4 as f32) * x_b[l + 96];
            }
        }
    }
    sum
}

/// Dequantize a single `Q8_0` block (32 elements, 2-byte f16 scale + 32 i8 quants = 34 bytes).
pub fn dequant_q8_0_row(bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    for (block_idx, out_chunk) in out.chunks_exact_mut(32).enumerate() {
        let base = block_idx * 34;
        let d = f16::from_le_bytes([bytes[base], bytes[base + 1]]).to_f32();
        for i in 0..32 {
            let q = bytes[base + 2 + i] as i8;
            out_chunk[i] = (q as f32) * d;
        }
    }
}

/// Dot product of a `Q8_0`-quantized row against an `f32` activation vector without allocating.
#[inline]
pub fn dot_q8_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block_idx, x_chunk) in x.chunks_exact(32).enumerate() {
        let base = block_idx * 34;
        let d = f16::from_le_bytes([row_bytes[base], row_bytes[base + 1]]).to_f32();
        let mut block_sum = 0.0f32;
        for i in 0..32 {
            let q = row_bytes[base + 2 + i] as i8;
            block_sum += (q as f32) * x_chunk[i];
        }
        sum += d * block_sum;
    }
    sum
}

/// Dot product of a `Q4_K` super-block row (256 elems / 144 bytes per block) against `f32`.
#[inline]
pub fn dot_q4_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block_idx, x_block) in x.chunks_exact(256).enumerate() {
        let b = &row_bytes[block_idx * 144..(block_idx + 1) * 144];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qs = &b[16..144];

        let mut is = 0usize;
        let mut q_off = 0usize;
        for j in (0..256).step_by(64) {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);

            for l in 0..32 {
                let q = (qs[q_off + l] & 0x0F) as f32;
                sum += (d1 * q - min1) * x_block[j + l];
            }
            for l in 0..32 {
                let q = (qs[q_off + l] >> 4) as f32;
                sum += (d2 * q - min2) * x_block[j + 32 + l];
            }
            q_off += 32;
            is += 2;
        }
    }
    sum
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

impl ComputeBackend for CpuBackend {
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), BackendError> {
        if x.len() != weight.len() || x.len() != out.len() {
            return Err(BackendError::ShapeMismatch {
                expected: x.len(),
                got: out.len(),
            });
        }
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * weight[i];
        }
        Ok(())
    }

    fn rope(&self, qk: &mut [f32], head_dim: usize, pos: usize, theta_base: f32) {
        // llama.cpp GGUF `llama` models permute Q/K weights for interleaved (even/odd) RoPE pairs.
        for head in qk.chunks_exact_mut(head_dim) {
            for i in (0..head_dim).step_by(2) {
                let freq = theta_base.powf(-(i as f32) / (head_dim as f32));
                let angle = (pos as f32) * freq;
                let (sin, cos) = angle.sin_cos();
                let x0 = head[i];
                let x1 = head[i + 1];
                head[i] = x0 * cos - x1 * sin;
                head[i + 1] = x0 * sin + x1 * cos;
            }
        }
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(BackendError::ShapeMismatch {
                expected: gate.len(),
                got: out.len(),
            });
        }
        for i in 0..gate.len() {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            out[i] = silu * up[i];
        }
        Ok(())
    }

    fn softmax(&self, x: &mut [f32]) {
        if x.is_empty() {
            return;
        }
        let max_val = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in x.iter_mut() {
            *v = (*v - max_val).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    fn matvec(
        &self,
        weight: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if x.len() != cols {
            return Err(BackendError::ShapeMismatch {
                expected: cols,
                got: x.len(),
            });
        }
        if out.len() != rows {
            return Err(BackendError::ShapeMismatch {
                expected: rows,
                got: out.len(),
            });
        }

        let (block_elems, block_bytes) = weight_type.block_layout();
        let row_bytes = ((cols as u64) / block_elems * block_bytes) as usize;

        let use_avx2 = simd::has_avx2_fma();
        match weight_type {
            GgmlType::F32 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        let wf = unsafe {
                            std::slice::from_raw_parts(row.as_ptr() as *const f32, cols)
                        };
                        *dst = unsafe { simd::dot_f32_avx2(wf, x) };
                        return;
                    }
                    let mut sum = 0.0f32;
                    for (c, &xv) in x.iter().enumerate() {
                        let wv = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap());
                        sum += wv * xv;
                    }
                    *dst = sum;
                });
            }
            GgmlType::F16 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    let mut sum = 0.0f32;
                    for (c, &xv) in x.iter().enumerate() {
                        let wv = f16::from_le_bytes([row[c * 2], row[c * 2 + 1]]).to_f32();
                        sum += wv * xv;
                    }
                    *dst = sum;
                });
            }
            GgmlType::Q8_0 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        *dst = unsafe { simd::dot_q8_0_f32_avx2(row, x) };
                        return;
                    }
                    *dst = dot_q8_0_f32(row, x);
                });
            }
            GgmlType::Q4K => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        *dst = unsafe { simd::dot_q4_k_f32_avx2(row, x) };
                        return;
                    }
                    *dst = dot_q4_k_f32(row, x);
                });
            }
            GgmlType::Q6K => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = dot_q6_k_f32(row, x);
                });
            }
            GgmlType::BF16 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_bf16_f32(row, x);
                });
            }
            GgmlType::Q4_0 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_q4_0_f32(row, x);
                });
            }
            GgmlType::Q4_1 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_q4_1_f32(row, x);
                });
            }
            GgmlType::Q5K => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_q5_k_f32(row, x);
                });
            }
            GgmlType::Q2_0 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_q2_0_f32(row, x);
                });
            }
            GgmlType::IQ4NL => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_iq4_nl_f32(row, x);
                });
            }
            GgmlType::IQ4XS => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_iq4_xs_f32(row, x);
                });
            }
            GgmlType::IQ2XXS => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = iq_quants::dot_iq2_xxs_f32(row, x);
                });
            }
            GgmlType::IQ2XS => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = iq_quants::dot_iq2_xs_f32(row, x);
                });
            }
            GgmlType::IQ2S => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = iq_quants::dot_iq2_s_f32(row, x);
                });
            }
            GgmlType::IQ1S => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = iq_quants::dot_iq1_s_f32(row, x);
                });
            }
            other => return Err(BackendError::UnsupportedType(other)),
        }

        Ok(())
    }
}

/// Single-threaded matvec without spawning nested `rayon` tasks.
/// Used inside parallel MoE expert fan-out so each expert owns one core cleanly.
pub fn matvec_serial(
    weight: &[u8],
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), BackendError> {
    let (block_elems, block_bytes) = weight_type.block_layout();
    let row_bytes = ((cols as u64) / block_elems * block_bytes) as usize;
    match weight_type {
        GgmlType::IQ2XXS => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = iq_quants::dot_iq2_xxs_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::IQ2XS => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = iq_quants::dot_iq2_xs_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::IQ2S => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = iq_quants::dot_iq2_s_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::IQ1S => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = iq_quants::dot_iq1_s_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        _ => return CpuBackend::new().matvec(weight, weight_type, rows, cols, x, out),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_unit_vector() {
        let backend = CpuBackend::new();
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut out = [0.0f32; 2];
        backend.rmsnorm(&x, &w, 1e-6, &mut out).unwrap();
        let rms = (25.0f32 / 2.0).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-4);
        assert!((out[1] - 4.0 / rms).abs() < 1e-4);
    }

    #[test]
    fn softmax_sums_to_one() {
        let backend = CpuBackend::new();
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        backend.softmax(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(x[3] > x[2] && x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn q8_0_matvec_matches_reference() {
        let backend = CpuBackend::new();
        // 1 row x 32 cols, scale = 0.5, all q = 2 => all weights = 1.0
        let mut row = Vec::with_capacity(34);
        row.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        row.extend(std::iter::repeat_n(2u8, 32));
        let x = vec![1.5f32; 32];
        let mut out = [0.0f32; 1];
        backend.matvec(&row, GgmlType::Q8_0, 1, 32, &x, &mut out).unwrap();
        assert!((out[0] - 48.0).abs() < 1e-3, "got {}", out[0]);
    }

    #[test]
    fn swiglu_matches_formula() {
        let backend = CpuBackend::new();
        let mut out = [0.0f32; 2];
        backend.swiglu(&[0.0, 2.0], &[5.0, 3.0], &mut out).unwrap();
        assert!(out[0].abs() < 1e-6);
        let expected = (2.0f32 / (1.0 + (-2.0f32).exp())) * 3.0;
        assert!((out[1] - expected).abs() < 1e-5);
    }
}
