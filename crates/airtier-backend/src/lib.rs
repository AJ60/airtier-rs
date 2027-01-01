#[cfg(feature = "cuda")]
pub mod cuda;
pub mod iq_quants;
mod iq_tables;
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
    #[error("column count {cols} is not a multiple of the {block_elems}-element quantization block for this tensor type")]
    InvalidBlockLayout { cols: usize, block_elems: usize },
}

/// Validate the declared matvec shape against the actual buffers and return the per-row byte
/// stride for `weight_type`.
///
/// Catches up front the two failure modes that previously panicked or silently produced garbage:
///  * `cols` not a multiple of the quantization block size — the truncating `cols / block_elems`
///    division would drop the tail and misalign every subsequent row (and disagree with
///    `GgmlType::byte_size`, which rounds up);
///  * a `weight` buffer shorter than `rows * row_bytes` — slice indexing would panic / read OOB.
fn validated_row_bytes(
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    weight: &[u8],
    x: &[f32],
    out: &[f32],
) -> Result<usize, BackendError> {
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
    if block_elems > 1 && cols % block_elems as usize != 0 {
        return Err(BackendError::InvalidBlockLayout {
            cols,
            block_elems: block_elems as usize,
        });
    }
    let row_bytes = (cols as u64 / block_elems * block_bytes) as usize;
    let required = rows.checked_mul(row_bytes).ok_or(BackendError::ShapeMismatch {
        expected: usize::MAX,
        got: weight.len(),
    })?;
    if weight.len() < required {
        return Err(BackendError::ShapeMismatch {
            expected: required,
            got: weight.len(),
        });
    }
    Ok(row_bytes)
}

/// Type-erased runtime backend selector so `airtier-server` can run on either CPU or CUDA.
pub enum DynamicBackend {
    Cpu(CpuBackend),
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaBackend),
}

#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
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

    fn matvec_batch_same_x(
        &self,
        x: &[f32],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.matvec_batch_same_x(x, ops),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.matvec_batch_same_x(x, ops),
        }
    }

    fn try_matvec_cached(
        &self,
        weight: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_matvec_cached(weight, weight_type, rows, cols, x, out),
        }
    }

    fn cache_weight_if_fits(&self, weight: &[u8]) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.cache_weight_if_fits(weight),
        }
    }

    fn remaining_vram_bytes(&self) -> usize {
        match self {
            Self::Cpu(_) => 0,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.remaining_vram_bytes(),
        }
    }

    fn free_weight(&self, weight: &[u8]) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.free_weight(weight),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_moe_shared_and_experts(
        &self,
        shared: Option<(&[u8], GgmlType, &[u8], GgmlType, usize, &[f32], &mut [f32])>,
        experts: &[(&[u8], &[u8])],
        ty_up: GgmlType,
        ty_dn: GgmlType,
        exp_ffn: usize,
        latent_dim: usize,
        latent_in: &[f32],
        gpu_eo_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_moe_shared_and_experts(
                shared, experts, ty_up, ty_dn, exp_ffn, latent_dim, latent_in, gpu_eo_out,
            ),
        }
    }

    fn matvec_batch_same_xs(
        &self,
        xs: &[&[f32]],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.matvec_batch_same_xs(xs, ops),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.matvec_batch_same_xs(xs, ops),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_moe_batch_gpu(
        &self,
        shared: Option<(&[u8], GgmlType, &[u8], GgmlType, usize, usize, &[f32], &mut [f32])>,
        experts: &[(&[u8], &[u8], usize)],
        ty_up: GgmlType,
        ty_dn: GgmlType,
        exp_ffn: usize,
        latent_dim: usize,
        exp_xs: &[f32],
        total_exp_x: usize,
        exp_outs: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_moe_batch_gpu(
                shared, experts, ty_up, ty_dn, exp_ffn, latent_dim, exp_xs, total_exp_x, exp_outs,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gdp_step(
        &self,
        q_w: (&[u8], GgmlType),
        k_w: (&[u8], GgmlType),
        v_w: (&[u8], GgmlType),
        a_w: (&[u8], GgmlType),
        b_w: (&[u8], GgmlType),
        g_w: (&[u8], GgmlType),
        out_w: (&[u8], GgmlType),
        conv_w: &[f32],
        ssm_a: &[f32],
        ssm_dt: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        conv_state: &mut [f32],
        x_norm: &[f32],
        x_out: &mut [f32],
        n_heads: usize,
        k_dim: usize,
        v_dim: usize,
        q_len: usize,
        k_len: usize,
        v_len: usize,
        conv_k: usize,
        order: usize,
        rms_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_gdp_step_cuda(
                q_w, k_w, v_w, a_w, b_w, g_w, out_w,
                conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
                x_norm, x_out, n_heads, k_dim, v_dim, q_len, k_len, v_len,
                conv_k, order, rms_eps,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gdp_batch(
        &self,
        q_w: (&[u8], GgmlType),
        k_w: (&[u8], GgmlType),
        v_w: (&[u8], GgmlType),
        a_w: (&[u8], GgmlType),
        b_w: (&[u8], GgmlType),
        g_w: (&[u8], GgmlType),
        out_w: (&[u8], GgmlType),
        conv_w: &[f32],
        ssm_a: &[f32],
        ssm_dt: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        conv_state: &mut [f32],
        xs_norm: &[f32],
        xs_out: &mut [f32],
        nb: usize,
        n_heads: usize,
        k_dim: usize,
        v_dim: usize,
        q_len: usize,
        k_len: usize,
        v_len: usize,
        conv_k: usize,
        order: usize,
        rms_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_gdp_batch_cuda(
                q_w, k_w, v_w, a_w, b_w, g_w, out_w,
                conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
                xs_norm, xs_out, nb, n_heads, k_dim, v_dim, q_len, k_len, v_len,
                conv_k, order, rms_eps,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gdp_batch_with_snaps(
        &self,
        q_w: (&[u8], GgmlType),
        k_w: (&[u8], GgmlType),
        v_w: (&[u8], GgmlType),
        a_w: (&[u8], GgmlType),
        b_w: (&[u8], GgmlType),
        g_w: (&[u8], GgmlType),
        out_w: (&[u8], GgmlType),
        conv_w: &[f32],
        ssm_a: &[f32],
        ssm_dt: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        conv_state: &mut [f32],
        xs_norm: &[f32],
        xs_out: &mut [f32],
        nb: usize,
        n_heads: usize,
        k_dim: usize,
        v_dim: usize,
        q_len: usize,
        k_len: usize,
        v_len: usize,
        conv_k: usize,
        order: usize,
        rms_eps: f32,
        ssm_snaps: &mut [&mut [f32]],
        conv_snaps: &mut [&mut [f32]],
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_gdp_batch_with_snaps_cuda(
                q_w, k_w, v_w, a_w, b_w, g_w, out_w,
                conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
                xs_norm, xs_out, nb, n_heads, k_dim, v_dim, q_len, k_len, v_len,
                conv_k, order, rms_eps, Some(ssm_snaps), Some(conv_snaps),
            ),
        }
    }

    fn sync_gdp_state_from_host(&self, ssm_state: &[f32], conv_state: &[f32]) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.sync_gdp_state_from_host(ssm_state, conv_state),
        }
    }

    fn sync_gdp_state_to_host(&self, ssm_state: &mut [f32], conv_state: &mut [f32]) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.sync_gdp_state_to_host(ssm_state, conv_state),
        }
    }

    fn try_matvec_resident(
        &self,
        layer: &str,
        tensor_name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(b) => b.try_matvec_resident(layer, tensor_name, rows, cols, x, out),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.try_matvec_resident(layer, tensor_name, rows, cols, x, out),
        }
    }

    fn upload_layer(&self, layer: &str, tensors: &[(String, &[u8], GgmlType)]) -> bool {
        match self {
            Self::Cpu(b) => b.upload_layer(layer, tensors),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.upload_layer(layer, tensors),
        }
    }

    fn layer_resident(&self, layer: &str) -> bool {
        match self {
            Self::Cpu(b) => b.layer_resident(layer),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.layer_resident(layer),
        }
    }

    fn evict_layer(&self, layer: &str) {
        match self {
            Self::Cpu(b) => b.evict_layer(layer),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.evict_layer(layer),
        }
    }

    fn fused_layer_forward_dev(
        &self,
        layer: usize,
        pos: usize,
        seq_len: usize,
        x_in_out: &mut [f32],
        attn_out: &[f32],
        dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        head_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        theta_base: f32,
        rms_norm_eps: f32,
        post_norm_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        match self {
            Self::Cpu(b) => {
                b.fused_layer_forward_dev(layer, pos, seq_len, x_in_out, attn_out, dim, q_dim, kv_dim, ffn_dim, head_dim, n_heads, n_kv_heads, theta_base, rms_norm_eps, post_norm_eps)
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => {
                b.fused_layer_forward_dev(layer, pos, seq_len, x_in_out, attn_out, dim, q_dim, kv_dim, ffn_dim, head_dim, n_heads, n_kv_heads, theta_base, rms_norm_eps, post_norm_eps)
            }
        }
    }

    fn mamba2_conv1d_step(
        &self,
        weight: &[f32],
        x: &[f32],
        conv_state: &mut [f32],
        x_conv: &mut [f32],
        conv_kernel: usize,
    ) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.mamba2_conv1d_step(weight, x, conv_state, x_conv, conv_kernel),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.mamba2_conv1d_step(weight, x, conv_state, x_conv, conv_kernel),
        }
    }

    #[allow(non_snake_case)]
    fn mamba2_ssm_step(
        &self,
        A: &[f32],
        D: &[f32],
        C: &[f32],
        dt: &[f32],
        B: &[f32],
        x_conv: &[f32],
        h: &mut [f32],
        z: Option<&[f32]>,
        out: &mut [f32],
        state_size: usize,
        n_groups: usize,
    ) -> Result<(), BackendError> {
        match self {
            Self::Cpu(b) => b.mamba2_ssm_step(A, D, C, dt, B, x_conv, h, z, out, state_size, n_groups),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => b.mamba2_ssm_step(A, D, C, dt, B, x_conv, h, z, out, state_size, n_groups),
        }
    }
}

/// Hardware compute abstraction implemented by CPU (AVX2/rayon) and future CUDA (`sm_86+`).
/// Parameters for a fused single-sync `qwen4exp` recurrent layer
/// (HC-attn mix -> GDN step -> device residual combine -> HC-ffn mix).
pub struct Qwen4RecurrentLayer<'a> {
    pub hc_attn_norm: &'a [f32],
    pub hc_attn_down: (&'a [u8], GgmlType),
    pub hc_attn_up: (&'a [u8], GgmlType),
    pub hc_ffn_norm: &'a [f32],
    pub hc_ffn_down: (&'a [u8], GgmlType),
    pub hc_ffn_up: (&'a [u8], GgmlType),
    pub gate_inp: (&'a [u8], GgmlType),
    pub n_exp: usize,
    pub qkvz_w: (&'a [u8], GgmlType),
    pub ba_w: (&'a [u8], GgmlType),
    pub out_w: (&'a [u8], GgmlType),
    pub conv_w: &'a [f32],
    pub ssm_a: &'a [f32],
    pub ssm_dt: &'a [f32],
    pub ssm_norm: &'a [f32],
    pub ssm_state: &'a mut [f32],
    pub conv_state: &'a mut [f32],
    pub dim: usize,
    pub n_hc: usize,
    pub lr: usize,
    pub n_k: usize,
    pub n_v: usize,
    pub head_k: usize,
    pub conv_k: usize,
    pub eps: f32,
}

/// Parameters for a fused single-sync `qwen4exp` full-attention layer
/// (HC-attn mix -> QKV -> norm/RoPE -> GPU decode attention -> O proj ->
/// device residual combine -> HC-ffn mix -> MoE router logits).
pub struct Qwen4FullAttnLayer<'a> {
    pub hc_attn_norm: &'a [f32],
    pub hc_attn_down: (&'a [u8], GgmlType),
    pub hc_attn_up: (&'a [u8], GgmlType),
    pub hc_ffn_norm: &'a [f32],
    pub hc_ffn_down: (&'a [u8], GgmlType),
    pub hc_ffn_up: (&'a [u8], GgmlType),
    pub gate_inp: (&'a [u8], GgmlType),
    pub n_exp: usize,
    pub attn_q: (&'a [u8], GgmlType),
    pub attn_k: (&'a [u8], GgmlType),
    pub attn_v: (&'a [u8], GgmlType),
    pub attn_o: (&'a [u8], GgmlType),
    pub idx_k_proj: Option<(&'a [u8], GgmlType)>,
    pub attn_q_norm: &'a [f32],
    pub attn_k_norm: &'a [f32],
    pub dim: usize,
    pub n_hc: usize,
    pub lr: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub pos: usize,
    pub eps: f32,
    pub kv_hist_cap: usize,
    pub idx_dim: usize,
}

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

    /// Execute multiple matvecs sharing the same input vector `x`.
    /// On CUDA this uploads `x` once and issues a single stream sync for the entire batch.
    fn matvec_batch_same_x(
        &self,
        x: &[f32],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        let cols = x.len();
        for (weight, ty, rows, out) in ops.iter_mut() {
            self.matvec(weight, *ty, *rows, cols, x, out)?;
        }
        Ok(())
    }

    /// Execute `matvec` on GPU ONLY if `weight` is already cached in VRAM (never uploads/evicts).
    fn try_matvec_cached(
        &self,
        _weight: &[u8],
        _weight_type: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Upload `weight` slice into VRAM if budget permits (returns true if now resident).
    fn cache_weight_if_fits(&self, _weight: &[u8]) -> bool {
        false
    }

    /// Remaining free VRAM cache budget in bytes.
    fn remaining_vram_bytes(&self) -> usize {
        0
    }

    /// Evict a previously cached weight slice from VRAM, reclaiming its budget for a hotter one.
    fn free_weight(&self, _weight: &[u8]) -> bool {
        false
    }

    /// Optional fused GPU execution of shared expert + VRAM-resident routed experts
    /// (single H2D, single D2H, single stream sync). Returns `None` if unsupported or not cached.
    #[allow(clippy::too_many_arguments)]
    fn try_moe_shared_and_experts(
        &self,
        _shared: Option<(&[u8], GgmlType, &[u8], GgmlType, usize, &[f32], &mut [f32])>,
        _experts: &[(&[u8], &[u8])],
        _ty_up: GgmlType,
        _ty_dn: GgmlType,
        _exp_ffn: usize,
        _latent_dim: usize,
        _latent_in: &[f32],
        _gpu_eo_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Batched multi-X projections sharing `xs`. Each op's flat output is `[xs.len() * rows]` row-major.
    fn matvec_batch_same_xs(
        &self,
        xs: &[&[f32]],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        let nb = xs.len();
        if nb == 0 || ops.is_empty() {
            return Ok(());
        }
        if nb == 1 {
            return self.matvec_batch_same_x(xs[0], ops);
        }
        let cols = xs[0].len();
        let cpu = CpuBackend::new();
        for (weight, ty, rows, out) in ops.iter_mut() {
            if matches!(*ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S) {
                let mut tmp_outs: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; *rows]).collect();
                let mut out_refs: Vec<&mut [f32]> = tmp_outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                matvec_multi_x_serial(weight, *ty, *rows, cols, xs, &mut out_refs)?;
                for b in 0..nb {
                    out[b * *rows..(b + 1) * *rows].copy_from_slice(&tmp_outs[b]);
                }
            } else {
                for b in 0..nb {
                    cpu.matvec(weight, *ty, *rows, cols, xs[b], &mut out[b * *rows..(b + 1) * *rows])?;
                }
            }
        }
        Ok(())
    }

    /// Batched shared expert + deduplicated VRAM-pinned routed experts in ONE sync.
    #[allow(clippy::too_many_arguments)]
    fn try_moe_batch_gpu(
        &self,
        _shared: Option<(&[u8], GgmlType, &[u8], GgmlType, usize, usize, &[f32], &mut [f32])>,
        _experts: &[(&[u8], &[u8], usize)],
        _ty_up: GgmlType,
        _ty_dn: GgmlType,
        _exp_ffn: usize,
        _latent_dim: usize,
        _exp_xs: &[f32],
        _total_exp_x: usize,
        _exp_outs: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Fused GPU Gated DeltaProduct (Mamba2) single-token step keeping `conv_state` & `ssm_state`
    /// resident in VRAM (zero intermediate D2H/H2D syncs). Returns `None` on CPU backend or if
    /// weights/state don't fit in VRAM so callers seamlessly fall back to CPU.
    #[allow(clippy::too_many_arguments)]
    fn try_gdp_step(
        &self,
        _q_w: (&[u8], GgmlType),
        _k_w: (&[u8], GgmlType),
        _v_w: (&[u8], GgmlType),
        _a_w: (&[u8], GgmlType),
        _b_w: (&[u8], GgmlType),
        _g_w: (&[u8], GgmlType),
        _out_w: (&[u8], GgmlType),
        _conv_w: &[f32],
        _ssm_a: &[f32],
        _ssm_dt: &[f32],
        _ssm_norm: &[f32],
        _ssm_state: &mut [f32],
        _conv_state: &mut [f32],
        _x_norm: &[f32],
        _x_out: &mut [f32],
        _n_heads: usize,
        _k_dim: usize,
        _v_dim: usize,
        _q_len: usize,
        _k_len: usize,
        _v_len: usize,
        _conv_k: usize,
        _order: usize,
        _rms_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Batched GPU Gated DeltaProduct (Mamba2) step for `nb` tokens (`1..=16`) keeping
    /// `conv_state` & `ssm_state` resident in VRAM with zero host sync between tokens.
    #[allow(clippy::too_many_arguments)]
    fn try_gdp_batch(
        &self,
        _q_w: (&[u8], GgmlType),
        _k_w: (&[u8], GgmlType),
        _v_w: (&[u8], GgmlType),
        _a_w: (&[u8], GgmlType),
        _b_w: (&[u8], GgmlType),
        _g_w: (&[u8], GgmlType),
        _out_w: (&[u8], GgmlType),
        _conv_w: &[f32],
        _ssm_a: &[f32],
        _ssm_dt: &[f32],
        _ssm_norm: &[f32],
        _ssm_state: &mut [f32],
        _conv_state: &mut [f32],
        _xs_norm: &[f32],
        _xs_out: &mut [f32],
        _nb: usize,
        _n_heads: usize,
        _k_dim: usize,
        _v_dim: usize,
        _q_len: usize,
        _k_len: usize,
        _v_len: usize,
        _conv_k: usize,
        _order: usize,
        _rms_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Batched GPU GDP step with per-token async D2H snapshots of `ssm_state` / `conv_state`
    /// (zero extra VRAM spent on snapshot buffers). Used by speculative verify (`save_states=true`).
    #[allow(clippy::too_many_arguments)]
    fn try_gdp_batch_with_snaps(
        &self,
        _q_w: (&[u8], GgmlType),
        _k_w: (&[u8], GgmlType),
        _v_w: (&[u8], GgmlType),
        _a_w: (&[u8], GgmlType),
        _b_w: (&[u8], GgmlType),
        _g_w: (&[u8], GgmlType),
        _out_w: (&[u8], GgmlType),
        _conv_w: &[f32],
        _ssm_a: &[f32],
        _ssm_dt: &[f32],
        _ssm_norm: &[f32],
        _ssm_state: &mut [f32],
        _conv_state: &mut [f32],
        _xs_norm: &[f32],
        _xs_out: &mut [f32],
        _nb: usize,
        _n_heads: usize,
        _k_dim: usize,
        _v_dim: usize,
        _q_len: usize,
        _k_len: usize,
        _v_len: usize,
        _conv_k: usize,
        _order: usize,
        _rms_eps: f32,
        _ssm_snaps: &mut [&mut [f32]],
        _conv_snaps: &mut [&mut [f32]],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Upload host GDP recurrent state (`ssm_state` / `conv_state`) to device-resident GPU state.
    /// Called before resuming GPU GDP steps after the host state changed externally (session import,
    /// snapshot restore, `reset_session`). Returns true if the device now matches the host.
    fn sync_gdp_state_from_host(&self, _ssm_state: &[f32], _conv_state: &[f32]) -> bool {
        false
    }

    /// Download device-resident GDP recurrent state back to the host slices if modified on device.
    /// Called before snapshots, session export, or any host-side read of recurrent state. Returns
    /// true if both host slices now reflect the device state.
    fn sync_gdp_state_to_host(&self, _ssm_state: &mut [f32], _conv_state: &mut [f32]) -> bool {
        false
    }

    /// Try a resident-tensor matvec (layer-sharded VRAM cache). Returns `Some(Ok(()))` if the
    /// tensor is resident and the matvec ran on device; `Some(Err(...))` on a device error;
    /// `None` if the tensor is not resident (caller falls back to the host-bytes path).
    fn try_matvec_resident(
        &self,
        _layer: &str,
        _tensor_name: &str,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Fused `qwen4exp` Hyper-Connections mixer (grouped RMSNorm -> down_inject -> scale+SiLU -> up -> sigmoid+mean).
    /// Returns `None` on CPU backend so callers fall back to the exact reference path.
    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_hc_mix(
        &self,
        _res_hc: &[f32],
        _norm_w: &[f32],
        _down_w: (&[u8], GgmlType),
        _up_w: (&[u8], GgmlType),
        _dim: usize,
        _n_hc: usize,
        _lr: usize,
        _eps: f32,
        _mixed_out: &mut [f32],
        _inj_out: Option<&mut [f32]>,
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Launch shared + pre-pinned routed experts asynchronously (pair with `_sync`).
    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_moe_pinned_launch(
        &self,
        _shared: Option<(&[u8], GgmlType, &[u8], GgmlType, &[u8], GgmlType, usize)>,
        _experts: &[(&[u8], &[u8], &[u8])],
        _ty_g: GgmlType,
        _ty_u: GgmlType,
        _ty_d: GgmlType,
        _dim: usize,
        _exp_ffn: usize,
        _cur: &[f32],
    ) -> bool {
        false
    }

    /// Synchronize and copy out results from `try_qwen4_moe_pinned_launch`.
    fn try_qwen4_moe_pinned_sync(
        &self,
        _n_gpu: usize,
        _dim: usize,
        _sh_out: Option<&mut [f32]>,
        _gpu_outs: &mut [f32],
    ) -> bool {
        false
    }

    /// Batched single-sync CUDA launcher for `qwen4exp` shared + VRAM-pinned SwiGLU experts.
    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_moe_pinned(
        &self,
        _shared: Option<(&[u8], GgmlType, &[u8], GgmlType, &[u8], GgmlType, usize, &mut [f32])>,
        _experts: &[(&[u8], &[u8], &[u8])],
        _ty_g: GgmlType,
        _ty_u: GgmlType,
        _ty_d: GgmlType,
        _dim: usize,
        _exp_ffn: usize,
        _cur: &[f32],
        _gpu_outs: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Fused single-sync recurrent layer for `qwen4exp`
    /// (HC-attn mix -> GDN step -> device residual combine -> HC-ffn mix).
    fn try_qwen4_recurrent_layer(
        &self,
        _call: &mut Qwen4RecurrentLayer<'_>,
        _res_hc: &mut [f32],
        _cur_out: &mut [f32],
        _inj_out: &mut [f32],
        _logits_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_recurrent_layer_devres(
        &self,
        _call: &mut Qwen4RecurrentLayer<'_>,
        _res_in: Option<&[f32]>,
        _prev_combine: Option<(&[f32], &[f32])>,
        _res_out: Option<&mut [f32]>,
        _cur_out: &mut [f32],
        _inj_out: &mut [f32],
        _logits_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Fused single-sync full-attention layer for `qwen4exp`.
    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_full_attn_layer(
        &self,
        _call: &mut Qwen4FullAttnLayer<'_>,
        _res_hc: &mut [f32],
        _k_hist: &[f32],
        _v_hist: &[f32],
        _cur_out: &mut [f32],
        _inj_out: &mut [f32],
        _logits_out: &mut [f32],
        _k_out: &mut [f32],
        _v_out: &mut [f32],
        _idxk_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_full_attn_layer_devres(
        &self,
        _call: &mut Qwen4FullAttnLayer<'_>,
        _res_in: Option<&[f32]>,
        _prev_combine: Option<(&[f32], &[f32])>,
        _res_out: Option<&mut [f32]>,
        _k_hist: &[f32],
        _v_hist: &[f32],
        _cur_out: &mut [f32],
        _inj_out: &mut [f32],
        _logits_out: &mut [f32],
        _k_out: &mut [f32],
        _v_out: &mut [f32],
        _idxk_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Fused final HC head mix + LM head matvec for `qwen4exp`.
    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_final_logits(
        &self,
        _res_hc: &[f32],
        _hc_norm: &[f32],
        _hc_down: (&[u8], GgmlType),
        _hc_up: (&[u8], GgmlType),
        _lm_head: (&[u8], GgmlType),
        _dim: usize,
        _n_hc: usize,
        _lr: usize,
        _vocab: usize,
        _eps: f32,
        _logits: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_final_logits_devres(
        &self,
        _res_in: Option<&[f32]>,
        _prev_combine: Option<(&[f32], &[f32])>,
        _hc_norm: &[f32],
        _hc_down: (&[u8], GgmlType),
        _hc_up: (&[u8], GgmlType),
        _lm_head: (&[u8], GgmlType),
        _dim: usize,
        _n_hc: usize,
        _lr: usize,
        _vocab: usize,
        _eps: f32,
        _logits: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Download the persistent device-side Qwen4 residual buffer back to host RAM.
    fn qwen4_download_devres(&self, _res_hc: &mut [f32]) -> bool {
        false
    }

    /// Fused CUDA Gated-DeltaNet step for `qwen4exp` (keeps `ssm_state`/`conv_state` in VRAM).
    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_gdn_step(
        &self,
        _qkvz_w: (&[u8], GgmlType),
        _ba_w: (&[u8], GgmlType),
        _out_w: (&[u8], GgmlType),
        _conv_w: &[f32],
        _ssm_a: &[f32],
        _ssm_dt: &[f32],
        _ssm_norm: &[f32],
        _ssm_state: &mut [f32],
        _conv_state: &mut [f32],
        _cur: &[f32],
        _out: &mut [f32],
        _dim: usize,
        _n_k: usize,
        _n_v: usize,
        _head_k: usize,
        _conv_k: usize,
        _eps: f32,
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Upload a full layer's weight slices to VRAM (CUDA only). Returns true on success.
    fn upload_layer(&self, _layer: &str, _tensors: &[(String, &[u8], GgmlType)]) -> bool {
        false
    }

    /// True if the named layer is fully resident on device.
    fn layer_resident(&self, _layer: &str) -> bool {
        false
    }

    /// Evict a layer from device VRAM.
    fn evict_layer(&self, _layer: &str) {}

    /// Fused device-resident layer forward: runs one full transformer layer on device using
    /// resident weights, with `attn_out` supplied by the caller (CPU-computed attention output).
    /// `x_in_out` is updated in place. Returns `Some(Ok(()))` on success, `Some(Err(...))` on
    /// device error, `None` if the fused path is unavailable (e.g. layer not resident).
    fn fused_layer_forward_dev(
        &self,
        _layer: usize,
        _pos: usize,
        _seq_len: usize,
        _x_in_out: &mut [f32],
        _attn_out: &[f32],
        _dim: usize,
        _q_dim: usize,
        _kv_dim: usize,
        _ffn_dim: usize,
        _head_dim: usize,
        _n_heads: usize,
        _n_kv_heads: usize,
        _theta_base: f32,
        _rms_norm_eps: f32,
        _post_norm_eps: f32,
    ) -> Option<Result<(), BackendError>> {
        None
    }

    /// Mamba2 Conv1D step (inference): depthwise 1D convolution with state carry.
    /// `x` is [d_ssm] current input, `conv_state` is [conv_kernel-1, d_ssm] carry state,
    /// `x_conv` is [d_ssm] output.
    fn mamba2_conv1d_step(
        &self,
        _weight: &[f32],
        _x: &[f32],
        _conv_state: &mut [f32],
        _x_conv: &mut [f32],
        _conv_kernel: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::CudaUnavailable)
    }

    /// Mamba2 SSM selective scan step (inference): h = exp(dt*A)*h + dt*B*x_conv,
    /// y = C*h + D*x_conv, out = y*z (gated).
    /// All tensors are [n_groups * state_size] except A, D, C which are [state_size].
    #[allow(non_snake_case)]
    fn mamba2_ssm_step(
        &self,
        _a: &[f32],
        _d: &[f32],
        _c: &[f32],
        _dt: &[f32],
        _b: &[f32],
        _x_conv: &[f32],
        _h: &mut [f32],
        _z: Option<&[f32]>,
        _out: &mut [f32],
        _state_size: usize,
        _n_groups: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::CudaUnavailable)
    }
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

/// Dequantize a `Q5_K` super-block row (256 elements / 176 bytes per block) into `out`.
pub fn dequant_q5_k_row(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 256, 0);
    for (block_idx, ob) in out.chunks_exact_mut(256).enumerate() {
        let b = &row_bytes[block_idx * 176..(block_idx + 1) * 176];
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
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc0 as f32;
            let min1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let min2 = dmin * m1 as f32;
            for l in 0..32 {
                let q = ((qs[q_off + l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32;
                ob[j + l] = d1 * q - min1;
            }
            for l in 0..32 {
                let q = ((qs[q_off + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32;
                ob[j + 32 + l] = d2 * q - min2;
            }
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Dequantize `bytes` (one or more contiguous blocks of `ty`) into f32 `out`.
///
/// `out.len()` must be a whole number of blocks for `ty`, and `bytes` must hold at least
/// one full block per `block_elems` outputs. Unsupported/undecodable types return
/// [`BackendError::UnsupportedType`].
pub fn dequantize_row(ty: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<(), BackendError> {
    let (block_elems, block_bytes) = ty.block_layout();
    let block_elems = block_elems as usize;
    let block_bytes = block_bytes as usize;
    if block_elems == 0 || out.len() % block_elems != 0 {
        return Err(BackendError::InvalidBlockLayout {
            cols: out.len(),
            block_elems,
        });
    }
    let blocks = out.len() / block_elems;
    let need = blocks
        .checked_mul(block_bytes)
        .ok_or(BackendError::ShapeMismatch {
            expected: usize::MAX,
            got: bytes.len(),
        })?;
    if bytes.len() < need {
        return Err(BackendError::ShapeMismatch {
            expected: need,
            got: bytes.len(),
        });
    }
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => dequant_q8_0_row(bytes, out),
        GgmlType::Q4_0 => quants::dequant_q4_0_row(bytes, out),
        GgmlType::Q4_1 => quants::dequant_q4_1_row(bytes, out),
        GgmlType::Q4K => dequant_q4_k_row(bytes, out),
        GgmlType::Q5K => dequant_q5_k_row(bytes, out),
        GgmlType::Q6K => dequant_q6_k_row(bytes, out),
        GgmlType::IQ4NL => quants::dequant_iq4_nl_row(bytes, out),
        GgmlType::IQ4XS => quants::dequant_iq4_xs_row(bytes, out),
        GgmlType::Q2_0 => {
            for (bi, oc) in out.chunks_exact_mut(64).enumerate() {
                let b = &bytes[bi * 18..(bi + 1) * 18];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let qs = &b[2..18];
                for j in 0..16 {
                    let byte = qs[j];
                    oc[j * 4] = ((byte & 0x03) as i8 - 1) as f32 * d;
                    oc[j * 4 + 1] = (((byte >> 2) & 0x03) as i8 - 1) as f32 * d;
                    oc[j * 4 + 2] = (((byte >> 4) & 0x03) as i8 - 1) as f32 * d;
                    oc[j * 4 + 3] = (((byte >> 6) & 0x03) as i8 - 1) as f32 * d;
                }
            }
        }
        other => return Err(BackendError::UnsupportedType(other)),
    }
    Ok(())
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

/// One `Q8_K` activation block (256 elements): `d` scale, signed quants, and per-16-element
/// sums used by the `Q4_K` min-correction term. Mirrors `block_q8_K` in ggml.
#[derive(Clone)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// Round to nearest integer exactly like ggml's `nearest_int` (round-to-nearest-even via the
/// 1.5·2^23 magic constant).
#[inline]
pub fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0f32;
    let bits = val.to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// Quantize an f32 activation vector to `Q8_K` blocks (`x.len()` must be a multiple of 256).
///
/// This reproduces `quantize_row_q8_K_ref` in ggml so that `Q4_K` matvecs can use the same
/// integer-dot path as llama.cpp (both for speed and numerical parity).
pub fn quantize_row_q8_k(x: &[f32], out: &mut Vec<Q8KBlock>) {
    assert_eq!(x.len() % 256, 0, "Q8_K quantization requires 256-element blocks");
    out.clear();
    out.reserve(x.len() / 256);
    for xb in x.chunks_exact(256) {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            out.push(Q8KBlock {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            });
            continue;
        }
        let iscale = -127.0f32 / max;
        let mut qs = [0i8; 256];
        for (dst, &v) in qs.iter_mut().zip(xb) {
            let q = nearest_int(iscale * v).min(127);
            *dst = q as i8;
        }
        let mut bsums = [0i16; 16];
        for (j, sum) in bsums.iter_mut().enumerate() {
            let mut s = 0i32;
            for &q in &qs[j * 16..(j + 1) * 16] {
                s += q as i32;
            }
            *sum = s as i16;
        }
        out.push(Q8KBlock {
            d: 1.0 / iscale,
            qs,
            bsums,
        });
    }
}

/// Dot product of a `Q4_K` row against `Q8_K`-quantized activations (scalar reference matching
/// ggml's `ggml_vec_dot_q4_K_q8_K_generic`).
pub fn dot_q4_k_q8_k(row_bytes: &[u8], y: &[Q8KBlock]) -> f32 {
    let mut sumf = 0.0f32;
    for (bi, yb) in y.iter().enumerate() {
        let b = &row_bytes[bi * 144..(bi + 1) * 144];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qs = &b[16..144];

        let mut sum_sc = 0i32;
        let mut sum_min = 0i32;
        for g in 0..8 {
            let (sc, m) = get_scale_min_k4(g, scales);
            let q_off = (g / 2) * 32;
            let q8 = &yb.qs[g * 32..(g + 1) * 32];
            let mut dot = 0i32;
            if g % 2 == 0 {
                for l in 0..32 {
                    dot += (qs[q_off + l] & 0x0F) as i32 * q8[l] as i32;
                }
            } else {
                for l in 0..32 {
                    dot += (qs[q_off + l] >> 4) as i32 * q8[l] as i32;
                }
            }
            sum_sc += sc as i32 * dot;
            let bsum = yb.bsums[2 * g] as i32 + yb.bsums[2 * g + 1] as i32;
            sum_min += m as i32 * bsum;
        }
        let yd = yb.d;
        sumf += yd * (d * sum_sc as f32 - dmin * sum_min as f32);
    }
    sumf
}

/// Whether to quantize `Q4_K` activations to `Q8_K` in the CPU matvec (llama.cpp-compatible path).
/// Controlled by `AIRTIER_ACT_Q8K` (`0`/`off` disables; any other value enables).
pub fn act_q8k_enabled() -> bool {
    match std::env::var("AIRTIER_ACT_Q8K") {
        Ok(v) => !matches!(v.as_str(), "0" | "off" | "false" | ""),
        Err(_) => false,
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
        let row_bytes = validated_row_bytes(weight_type, rows, cols, weight, x, out)?;

        let use_avx2 = simd::has_avx2_fma();
        match weight_type {
            GgmlType::F32 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    #[cfg(target_arch = "x86_64")]
                    // Only build the `&[f32]` view when the row is genuinely 4-byte aligned:
                    // `from_raw_parts` on an unaligned pointer is UB even though the AVX2 kernel
                    // itself uses unaligned loads. GGUF tensors are alignment-padded so this is the
                    // common case, but a caller handing us an offset slice must not trap.
                    if use_avx2 && row.as_ptr() as usize % core::mem::align_of::<f32>() == 0 {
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
                if act_q8k_enabled() && cols % 256 == 0 {
                    // llama.cpp quantizes the activation row to Q8_K once and runs an integer dot
                    // against each Q4_K row. This is cheaper than dequant+float dot and (since
                    // llama.cpp does the same) keeps greedy tokens closer to llama.cpp.
                    let mut xq = Vec::new();
                    quantize_row_q8_k(x, &mut xq);
                    out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                        let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            *dst = unsafe { simd::dot_q4_k_q8_k_avx2(row, &xq) };
                            return;
                        }
                        *dst = dot_q4_k_q8_k(row, &xq);
                    });
                } else {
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
            GgmlType::MXFP4 => {
                out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    *dst = quants::dot_mxfp4_f32(row, x);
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
    let row_bytes = validated_row_bytes(weight_type, rows, cols, weight, x, out)?;
    // Hoist the AVX2+FMA feature check once per slice instead of once per weight row.
    #[cfg(target_arch = "x86_64")]
    let avx2 = iq_quants::has_avx2_fma();
    match weight_type {
        GgmlType::Q2_0 => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_q2_0_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::MXFP4 => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_mxfp4_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::IQ4NL => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_iq4_nl_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::IQ4XS => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_iq4_xs_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::Q4_0 => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_q4_0_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::Q4_1 => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_q4_1_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::Q5K => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = quants::dot_q5_k_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::Q8_0 => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = dot_q8_0_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::Q4K => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = dot_q4_k_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::Q6K => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                *dst = dot_q6_k_f32(&weight[r * row_bytes..(r + 1) * row_bytes], x);
            }
        }
        GgmlType::IQ2XXS => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                #[cfg(target_arch = "x86_64")]
                if avx2 { *dst = unsafe { iq_quants::dot_iq2_xxs_avx2(row, x) }; continue; }
                *dst = iq_quants::dot_iq2_xxs_f32(row, x);
            }
        }
        GgmlType::IQ2XS => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                #[cfg(target_arch = "x86_64")]
                if avx2 { *dst = unsafe { iq_quants::dot_iq2_xs_avx2(row, x) }; continue; }
                *dst = iq_quants::dot_iq2_xs_f32(row, x);
            }
        }
        GgmlType::IQ2S => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                #[cfg(target_arch = "x86_64")]
                if avx2 { *dst = unsafe { iq_quants::dot_iq2_s_avx2(row, x) }; continue; }
                *dst = iq_quants::dot_iq2_s_f32(row, x);
            }
        }
        GgmlType::IQ1S => {
            for (r, dst) in out.iter_mut().enumerate().take(rows) {
                let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                #[cfg(target_arch = "x86_64")]
                if avx2 { *dst = unsafe { iq_quants::dot_iq1_s_avx2(row, x) }; continue; }
                *dst = iq_quants::dot_iq1_s_f32(row, x);
            }
        }
        _ => return CpuBackend::new().matvec(weight, weight_type, rows, cols, x, out),
    }
    Ok(())
}

/// Single-threaded matvec reusing a caller-supplied pre-quantized `Q8KRow`
/// (eliminates redundant `quantize_row_q8_k` calls & heap allocations across MoE row slices).
pub fn matvec_q8k_serial(
    weight: &[u8],
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    x_f32: &[f32],
    y_q8k: &iq_quants::Q8KRow,
    out: &mut [f32],
) -> Result<(), BackendError> {
    let row_bytes = validated_row_bytes(weight_type, rows, cols, weight, x_f32, out)?;
    #[cfg(target_arch = "x86_64")]
    let avx2 = iq_quants::has_avx2_fma();
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        match weight_type {
            GgmlType::IQ2XXS => {
                let mut r = 0usize;
                while r + 1 < rows {
                    let (v0, v1) = unsafe {
                        iq_quants::dot_iq2_xxs_q8_k_2row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    r += 2;
                }
                if r < rows {
                    out[r] = unsafe {
                        iq_quants::dot_iq2_xxs_q8_k_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k)
                    };
                }
                return Ok(());
            }
            GgmlType::IQ2XS => {
                let mut r = 0usize;
                while r + 1 < rows {
                    let (v0, v1) = unsafe {
                        iq_quants::dot_iq2_xs_q8_k_2row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    r += 2;
                }
                if r < rows {
                    out[r] = unsafe {
                        iq_quants::dot_iq2_xs_q8_k_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k)
                    };
                }
                return Ok(());
            }
            GgmlType::IQ2S => {
                let mut r = 0usize;
                while r + 1 < rows {
                    let (v0, v1) = unsafe {
                        iq_quants::dot_iq2_s_q8_k_2row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    r += 2;
                }
                if r < rows {
                    out[r] = unsafe {
                        iq_quants::dot_iq2_s_q8_k_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k)
                    };
                }
                return Ok(());
            }
            GgmlType::IQ1S => {
                let mut r = 0usize;
                while r + 3 < rows {
                    let (v0, v1, v2, v3) = unsafe {
                        iq_quants::dot_iq1_s_q8_k_4row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            &weight[(r + 2) * row_bytes..(r + 3) * row_bytes],
                            &weight[(r + 3) * row_bytes..(r + 4) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    out[r + 2] = v2;
                    out[r + 3] = v3;
                    r += 4;
                }
                while r + 1 < rows {
                    let (v0, v1) = unsafe {
                        iq_quants::dot_iq1_s_q8_k_2row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    r += 2;
                }
                if r < rows {
                    out[r] = unsafe {
                        iq_quants::dot_iq1_s_q8_k_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k)
                    };
                }
                return Ok(());
            }
            GgmlType::Q2_0 if cols % 256 == 0 => {
                for (r, dst) in out.iter_mut().enumerate().take(rows) {
                    *dst = unsafe { iq_quants::dot_q2_0_q8_k_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k) };
                }
                return Ok(());
            }
            GgmlType::IQ4XS if cols % 256 == 0 => {
                let mut r = 0usize;
                while r + 1 < rows {
                    let (v0, v1) = unsafe {
                        iq_quants::dot_iq4_xs_q8_k_2row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    r += 2;
                }
                if r < rows {
                    out[r] = unsafe {
                        iq_quants::dot_iq4_xs_q8_k_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k)
                    };
                }
                return Ok(());
            }
            GgmlType::Q4K if cols % 256 == 0 => {
                let mut r = 0usize;
                while r + 1 < rows {
                    let (v0, v1) = unsafe {
                        iq_quants::dot_q4_k_q8_k_row_2row_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                            y_q8k,
                        )
                    };
                    out[r] = v0;
                    out[r + 1] = v1;
                    r += 2;
                }
                if r < rows {
                    out[r] = unsafe {
                        iq_quants::dot_q4_k_q8_k_row_avx2(&weight[r * row_bytes..(r + 1) * row_bytes], y_q8k)
                    };
                }
                return Ok(());
            }
            _ => {}
        }
    }
    let _ = y_q8k;
    matvec_serial(weight, weight_type, rows, cols, x_f32, out)
}

/// Parallel matvec reusing a caller-supplied pre-quantized `Q8KRow` for CPU-tier layers
/// (`Q2_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S` when `cols % 256 == 0`). Keeps
/// `CpuBackend::matvec` strictly exact `f32` so CUDA parity tests stay unchanged.
pub fn matvec_q8k_parallel(
    weight: &[u8],
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    x_f32: &[f32],
    y_q8k: &iq_quants::Q8KRow,
    out: &mut [f32],
) -> Result<(), BackendError> {
    let row_bytes = validated_row_bytes(weight_type, rows, cols, weight, x_f32, out)?;
    #[cfg(target_arch = "x86_64")]
    if iq_quants::has_avx2_fma() && cols % 256 == 0 {
        match weight_type {
            GgmlType::Q2_0 => {
                let chunk = 128usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    for (j, o) in dst.iter_mut().enumerate() {
                        let r = r0 + j;
                        *o = unsafe {
                            iq_quants::dot_q2_0_q8_k_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            GgmlType::IQ4XS => {
                let chunk = 64usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    let mut j = 0usize;
                    while j + 1 < dst.len() {
                        let r = r0 + j;
                        let (v0, v1) = unsafe {
                            iq_quants::dot_iq4_xs_q8_k_2row_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                                y_q8k,
                            )
                        };
                        dst[j] = v0;
                        dst[j + 1] = v1;
                        j += 2;
                    }
                    if j < dst.len() {
                        let r = r0 + j;
                        dst[j] = unsafe {
                            iq_quants::dot_iq4_xs_q8_k_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            GgmlType::Q4K => {
                let chunk = 64usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    let mut j = 0usize;
                    while j + 1 < dst.len() {
                        let r = r0 + j;
                        let (v0, v1) = unsafe {
                            iq_quants::dot_q4_k_q8_k_row_2row_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                &weight[(r + 1) * row_bytes..(r + 2) * row_bytes],
                                y_q8k,
                            )
                        };
                        dst[j] = v0;
                        dst[j + 1] = v1;
                        j += 2;
                    }
                    if j < dst.len() {
                        let r = r0 + j;
                        dst[j] = unsafe {
                            iq_quants::dot_q4_k_q8_k_row_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            GgmlType::IQ2XXS => {
                let chunk = 64usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    for (j, o) in dst.iter_mut().enumerate() {
                        let r = r0 + j;
                        *o = unsafe {
                            iq_quants::dot_iq2_xxs_q8_k_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            GgmlType::IQ2XS => {
                let chunk = 64usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    for (j, o) in dst.iter_mut().enumerate() {
                        let r = r0 + j;
                        *o = unsafe {
                            iq_quants::dot_iq2_xs_q8_k_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            GgmlType::IQ2S => {
                let chunk = 64usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    for (j, o) in dst.iter_mut().enumerate() {
                        let r = r0 + j;
                        *o = unsafe {
                            iq_quants::dot_iq2_s_q8_k_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            GgmlType::IQ1S => {
                let chunk = 64usize;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, dst)| {
                    let r0 = ci * chunk;
                    for (j, o) in dst.iter_mut().enumerate() {
                        let r = r0 + j;
                        *o = unsafe {
                            iq_quants::dot_iq1_s_q8_k_avx2(
                                &weight[r * row_bytes..(r + 1) * row_bytes],
                                y_q8k,
                            )
                        };
                    }
                });
                return Ok(());
            }
            _ => {}
        }
    }
    let _ = y_q8k;
    CpuBackend::new().matvec(weight, weight_type, rows, cols, x_f32, out)
}

/// Parallel multi-X `Q8_K` matmul reading each `Q2_0` weight row ONCE across up to 8 tokens,
/// writing row-major `[rows, nb]` results into caller-provided `flat_out` (zero heap allocation).
/// Returns `Ok(true)` if the fast multi-X kernel ran, or `Ok(false)` to fall back to per-token calls.
pub fn matvec_multi_x_q8k_flat_parallel(
    weight: &[u8],
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    ys: &[iq_quants::Q8KRow],
    flat_out: &mut [f32],
) -> Result<bool, BackendError> {
    let nb = ys.len();
    if nb == 0 || nb > 8 {
        return Ok(false);
    }
    if flat_out.len() < rows * nb {
        return Err(BackendError::ShapeMismatch {
            expected: rows * nb,
            got: flat_out.len(),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if weight_type == GgmlType::Q2_0 && cols % 256 == 0 && iq_quants::has_avx2_fma() {
        let row_bytes = (cols / 64) * 18;
        if weight.len() < rows * row_bytes {
            return Err(BackendError::ShapeMismatch {
                expected: rows * row_bytes,
                got: weight.len(),
            });
        }
        let chunk = 128usize;
        flat_out[..rows * nb]
            .par_chunks_mut(chunk * nb)
            .enumerate()
            .for_each(|(ci, dst)| {
                let r0 = ci * chunk;
                let nr = (rows - r0).min(chunk);
                for j in 0..nr {
                    let r = r0 + j;
                    unsafe {
                        iq_quants::dot_q2_0_q8_k_multi_avx2(
                            &weight[r * row_bytes..(r + 1) * row_bytes],
                            ys,
                            &mut dst[j * nb..(j + 1) * nb],
                        );
                    }
                }
            });
        return Ok(true);
    }
    let _ = (weight, weight_type, rows, cols, flat_out);
    Ok(false)
}

/// Parallel multi-X `Q8_K` matmul reading each `Q2_0` weight row ONCE across up to 8 tokens.
/// Returns `Ok(true)` if the fast multi-X kernel ran, or `Ok(false)` to fall back to per-token calls.
pub fn matvec_multi_x_q8k_parallel(
    weight: &[u8],
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    ys: &[iq_quants::Q8KRow],
    outs: &mut [Vec<f32>],
) -> Result<bool, BackendError> {
    let nb = ys.len();
    if nb == 0 || nb > 8 || outs.len() != nb {
        return Ok(false);
    }
    let mut flat = vec![0.0f32; rows * nb];
    if !matvec_multi_x_q8k_flat_parallel(weight, weight_type, rows, cols, ys, &mut flat)? {
        return Ok(false);
    }
    for m in 0..nb {
        let dst = &mut outs[m];
        for r in 0..rows {
            dst[r] = flat[r * nb + m];
        }
    }
    Ok(true)
}

/// Single-threaded multi-X matmul reading each quantized weight row ONCE across `xs`.
/// Used inside parallel MoE fan-out during batched prefill and speculative verification.
pub fn matvec_multi_x_serial(
    weight: &[u8],
    weight_type: GgmlType,
    rows: usize,
    cols: usize,
    xs: &[&[f32]],
    outs: &mut [&mut [f32]],
) -> Result<(), BackendError> {
    let nb = xs.len();
    if nb == 0 {
        return Ok(());
    }
    if nb == 1 {
        return matvec_serial(weight, weight_type, rows, cols, xs[0], outs[0]);
    }
    debug_assert_eq!(outs.len(), nb);
    let row_bytes = validated_row_bytes(weight_type, rows, cols, weight, xs[0], outs[0])?;
    let mut row_tmp = vec![0.0f32; nb];
    match weight_type {
        GgmlType::IQ2XXS => {
            for r in 0..rows {
                iq_quants::dot_iq2_xxs_multi_f32(&weight[r * row_bytes..(r + 1) * row_bytes], xs, &mut row_tmp);
                for b in 0..nb { outs[b][r] = row_tmp[b]; }
            }
        }
        GgmlType::IQ2XS => {
            for r in 0..rows {
                iq_quants::dot_iq2_xs_multi_f32(&weight[r * row_bytes..(r + 1) * row_bytes], xs, &mut row_tmp);
                for b in 0..nb { outs[b][r] = row_tmp[b]; }
            }
        }
        GgmlType::IQ2S => {
            for r in 0..rows {
                iq_quants::dot_iq2_s_multi_f32(&weight[r * row_bytes..(r + 1) * row_bytes], xs, &mut row_tmp);
                for b in 0..nb { outs[b][r] = row_tmp[b]; }
            }
        }
        GgmlType::IQ1S => {
            for r in 0..rows {
                iq_quants::dot_iq1_s_multi_f32(&weight[r * row_bytes..(r + 1) * row_bytes], xs, &mut row_tmp);
                for b in 0..nb { outs[b][r] = row_tmp[b]; }
            }
        }
        _ => {
            for b in 0..nb {
                matvec_serial(weight, weight_type, rows, cols, xs[b], outs[b])?;
            }
        }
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

    // --- matvec shape/layout validation (regressions for panics & silent garbage) ---

    #[test]
    fn matvec_truncated_weight_is_rejected_not_panics() {
        let backend = CpuBackend::new();
        // F32, 2 rows x 4 cols needs 2*4*4 = 32 bytes; hand it 20.
        let weight = vec![0u8; 20];
        let x = vec![1.0f32; 4];
        let mut out = [0.0f32; 2];
        let err = backend
            .matvec(&weight, GgmlType::F32, 2, 4, &x, &mut out)
            .unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch { .. }), "got {err:?}");
    }

    #[test]
    fn matvec_cols_not_multiple_of_block_is_rejected() {
        let backend = CpuBackend::new();
        // Q8_0 quantization blocks are 32 elements; cols = 33 is malformed.
        let weight = vec![0u8; 64];
        let x = vec![1.0f32; 33];
        let mut out = [0.0f32; 1];
        let err = backend
            .matvec(&weight, GgmlType::Q8_0, 1, 33, &x, &mut out)
            .unwrap_err();
        assert!(
            matches!(err, BackendError::InvalidBlockLayout { cols: 33, block_elems: 32 }),
            "got {err:?}"
        );
    }

    #[test]
    fn matvec_serial_validates_shape_too() {
        let weight = vec![0u8; 20];
        let x = vec![1.0f32; 4];
        let mut out = [0.0f32; 2];
        let err = matvec_serial(&weight, GgmlType::F32, 2, 4, &x, &mut out).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch { .. }), "got {err:?}");
    }

    #[test]
    fn matvec_f32_unaligned_weight_still_correct() {
        let backend = CpuBackend::new();
        let (rows, cols) = (2usize, 8usize);
        // Deterministic weight values, then shift the buffer by one byte so every row pointer is
        // unaligned for f32. The AVX2 `from_raw_parts` view must be skipped (scalar fallback)
        // rather than invoking UB; the result must still be exactly right.
        let vals: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.1).collect();
        let mut buf = vec![0u8; 1 + rows * cols * 4];
        for (i, v) in vals.iter().enumerate() {
            buf[1 + i * 4..1 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let weight = &buf[1..];
        let x = vec![1.0f32; cols];
        let mut out = [0.0f32; 2];
        backend
            .matvec(weight, GgmlType::F32, rows, cols, &x, &mut out)
            .unwrap();
        for r in 0..rows {
            let expected: f32 = vals[r * cols..(r + 1) * cols].iter().sum();
            assert!(
                (out[r] - expected).abs() < 1e-4,
                "row {r}: got {} expected {expected}",
                out[r]
            );
        }
    }

    #[test]
    fn matvec_f32_aligned_weight_matches_dot_product() {
        let backend = CpuBackend::new();
        let (rows, cols) = (3usize, 16usize);
        let vals: Vec<f32> = (0..rows * cols).map(|i| ((i % 7) as f32) - 3.0).collect();
        let mut weight = Vec::with_capacity(rows * cols * 4);
        for v in &vals {
            weight.extend_from_slice(&v.to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|c| (c as f32) * 0.05).collect();
        let mut out = vec![0.0f32; rows];
        backend
            .matvec(&weight, GgmlType::F32, rows, cols, &x, &mut out)
            .unwrap();
        for r in 0..rows {
            let expected: f32 = vals[r * cols..(r + 1) * cols]
                .iter()
                .zip(x.iter())
                .map(|(w, xv)| w * xv)
                .sum();
            assert!(
                (out[r] - expected).abs() < 1e-3,
                "row {r}: got {} expected {expected}",
                out[r]
            );
        }
    }

    /// dequantize_row must reproduce the same values as the corresponding dot kernel:
    /// `sum(dequant(block) * x) == dot(block, x)` for every supported block type.
    fn assert_dequant_matches_dot(ty: GgmlType, blocks: usize, make_x: fn(usize) -> Vec<f32>) {
        let (block_elems, block_bytes) = ty.block_layout();
        let elems = blocks * block_elems as usize;
        let mut bytes = Vec::with_capacity(blocks * block_bytes as usize);
        for b in 0..blocks {
            let mut blk = vec![0u8; block_bytes as usize];
            // f16 scale 0.25 (0x3400) in bytes 0..2, then deterministic payload.
            blk[0] = 0x00;
            blk[1] = 0x34;
            for (i, v) in blk.iter_mut().enumerate().skip(2) {
                *v = ((i * 37 + b * 11 + 5) % 251) as u8;
            }
            // Overwrite the remaining f16 scale fields with a finite 0.25 so the test data
            // never decodes to NaN/Inf.
            match ty {
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 => {
                    blk[2] = 0x00;
                    blk[3] = 0x34;
                }
                GgmlType::Q6K => {
                    blk[208] = 0x00;
                    blk[209] = 0x34;
                }
                _ => {}
            }
            bytes.extend_from_slice(&blk);
        }
        let x = make_x(elems);
        let mut deq = vec![0.0f32; elems];
        dequantize_row(ty, &bytes, &mut deq).unwrap();
        let got: f32 = deq.iter().zip(x.iter()).map(|(d, xv)| d * xv).sum();
        // Compare against the CpuBackend matvec path (which dispatches to the dot kernel).
        let backend = CpuBackend::new();
        let mut out = vec![0.0f32; 1];
        backend
            .matvec(&bytes, ty, 1, elems, &x, &mut out)
            .unwrap();
        let denom = out[0].abs().max(got.abs()).max(1.0);
        assert!(
            (got - out[0]).abs() / denom < 2e-3,
            "{ty:?}: dequant-dot {got} != matvec {}",
            out[0]
        );
    }

    #[test]
    fn dequantize_row_matches_dot_kernels() {
        let make_x = |n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect()
        };
        assert_dequant_matches_dot(GgmlType::Q8_0, 2, make_x);
        assert_dequant_matches_dot(GgmlType::Q4K, 2, make_x);
        assert_dequant_matches_dot(GgmlType::Q5K, 2, make_x);
        assert_dequant_matches_dot(GgmlType::Q6K, 2, make_x);
        assert_dequant_matches_dot(GgmlType::Q4_0, 2, make_x);
        assert_dequant_matches_dot(GgmlType::Q4_1, 2, make_x);
        assert_dequant_matches_dot(GgmlType::IQ4NL, 2, make_x);
        assert_dequant_matches_dot(GgmlType::IQ4XS, 1, make_x);
    }

    #[test]
    fn dequantize_row_q8_0_reads_scale_prefix() {
        // Regression: Q8_0 stores the f16 scale FIRST (bytes 0..2), then 32 int8 quants.
        let mut blk = vec![0u8; 34];
        blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 0..32 {
            blk[2 + i] = 2;
        }
        let mut out = vec![0.0f32; 32];
        dequantize_row(GgmlType::Q8_0, &blk, &mut out).unwrap();
        assert!(out.iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn dequantize_row_rejects_unsupported_and_short_buffers() {
        let mut out = vec![0.0f32; 256];
        assert!(matches!(
            dequantize_row(GgmlType::IQ2XXS, &vec![0u8; 66], &mut out),
            Err(BackendError::UnsupportedType(GgmlType::IQ2XXS))
        ));
        let mut out = vec![0.0f32; 256];
        assert!(matches!(
            dequantize_row(GgmlType::Q4K, &vec![0u8; 100], &mut out),
            Err(BackendError::ShapeMismatch { .. })
        ));
    }
}
