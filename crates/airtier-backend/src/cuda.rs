use crate::{BackendError, ComputeBackend, CpuBackend};
use airtier_format::GgmlType;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Map `GgmlType` to the `GgmlTypeTy` enum value declared in `cuda/kernels.cu`.
#[inline]
fn ggml_to_cuda_ty(ty: GgmlType) -> Option<i32> {
    match ty {
        GgmlType::F32 => Some(0),
        GgmlType::Q8_0 => Some(1),
        GgmlType::Q4K => Some(2),
        GgmlType::Q5K => Some(3),
        GgmlType::Q6K => Some(4),
        GgmlType::Q2_0 => Some(5),
        GgmlType::IQ2XXS => Some(6),
        GgmlType::IQ2XS => Some(7),
        GgmlType::IQ1S => Some(8),
        GgmlType::IQ2S => Some(9),
        GgmlType::MXFP4 => Some(10),
        GgmlType::IQ4XS => Some(11),
        GgmlType::BF16 => Some(12),
        _ => None,
    }
}

#[inline]
fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

/// Serializes access to the process-wide CUDA stream (`g_stream`) and pinned staging buffers
/// (`g_h_x` / `g_h_out`) in `kernels.cu` across concurrent `CudaBackend` instances.
static GLOBAL_STREAM_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" {
    fn airtier_cuda_device_count() -> i32;
    fn airtier_cuda_set_async_mode(enabled: i32);
    fn airtier_cuda_sync_stream();
    fn airtier_cuda_upload(h_src: *const c_void, bytes: usize) -> *mut c_void;
    fn airtier_cuda_upload_into(d_ptr: *mut c_void, h_src: *const c_void, bytes: usize) -> i32;
    fn airtier_cuda_alloc(bytes: usize) -> *mut c_void;
    fn airtier_cuda_free(d_ptr: *mut c_void);
    fn airtier_cuda_matvec_f32_dev(
        d_w: *const c_void,
        d_x: *mut c_void,
        d_out: *mut c_void,
        h_x: *const f32,
        h_out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_matvec_q8_0_dev(
        d_w: *const c_void,
        d_x: *mut c_void,
        d_out: *mut c_void,
        h_x: *const f32,
        h_out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_matvec_q4_k_dev(
        d_w: *const c_void,
        d_x: *mut c_void,
        d_out: *mut c_void,
        h_x: *const f32,
        h_out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_matvec_q5_k_dev(
        d_w: *const c_void,
        d_x: *mut c_void,
        d_out: *mut c_void,
        h_x: *const f32,
        h_out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_matvec_q6_k_dev(
        d_w: *const c_void,
        d_x: *mut c_void,
        d_out: *mut c_void,
        h_x: *const f32,
        h_out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_upload_host(h_src: *const c_void, bytes: usize) -> *mut c_void;
    fn airtier_cuda_download_host(d_src: *const c_void, h_dst: *mut c_void, bytes: usize);
    fn airtier_cuda_free_bytes() -> usize;
    fn airtier_cuda_total_bytes() -> usize;
    fn airtier_cuda_h2d_async(d_dst: *mut c_void, h_src: *const f32, bytes: usize) -> i32;
    fn airtier_cuda_d2h_sync(d_src: *const c_void, h_dst: *mut f32, bytes: usize) -> i32;
    fn airtier_cuda_matvec_dev_no_host(
        d_w: *const c_void,
        ty_code: i32,
        d_x: *mut c_void,
        d_out: *mut c_void,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_qwen4_hc_mix_dev(
        d_norm_w: *const c_void,
        d_down_w: *const c_void,
        ty_down: i32,
        d_up_w: *const c_void,
        ty_up: i32,
        d_res_buf: *mut c_void,
        d_work_buf: *mut c_void,
        h_res_hc: *const f32,
        h_mixed: *mut f32,
        h_inj: *mut f32,
        dim: i32,
        n_hc: i32,
        lr: i32,
        has_inj: i32,
        eps: f32,
    ) -> i32;
    fn airtier_cuda_qwen4_moe_pinned_launch(
        d_sg: *const c_void, ty_sg: i32,
        d_su: *const c_void, ty_su: i32,
        d_sd: *const c_void, ty_sd: i32,
        sh_ffn: i32,
        d_g_ptrs: *const *const c_void,
        d_u_ptrs: *const *const c_void,
        d_d_ptrs: *const *const c_void,
        ty_g: i32, ty_u: i32, ty_d: i32,
        n_gpu: i32, dim: i32, exp_ffn: i32,
        d_x_buf: *mut c_void, d_work_buf: *mut c_void,
        h_cur: *const f32,
        copy_sh: i32, copy_gpu: i32,
    ) -> i32;
    fn airtier_cuda_qwen4_moe_pinned_sync(
        n_gpu: i32, dim: i32,
        h_sh_out: *mut f32, h_gpu_outs: *mut f32,
    ) -> i32;
    fn airtier_cuda_qwen4_moe_pinned_dev(
        d_sg: *const c_void, ty_sg: i32,
        d_su: *const c_void, ty_su: i32,
        d_sd: *const c_void, ty_sd: i32,
        sh_ffn: i32,
        d_g_ptrs: *const *const c_void,
        d_u_ptrs: *const *const c_void,
        d_d_ptrs: *const *const c_void,
        ty_g: i32, ty_u: i32, ty_d: i32,
        n_gpu: i32,
        dim: i32,
        exp_ffn: i32,
        d_x_buf: *mut c_void,
        d_work_buf: *mut c_void,
        h_cur: *const f32,
        h_sh_out: *mut f32,
        h_gpu_outs: *mut f32,
    ) -> i32;
    fn airtier_cuda_qwen4_get_res(d_res: *const c_void, h_res_out: *mut f32, hc_dim: i32) -> i32;
    fn airtier_cuda_graph_exec_destroy(exec: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn airtier_cuda_qwen4_recurrent_layer_graph_dev(
        hc_a_norm: *const c_void, hc_a_down: *const c_void, ty_a_down: i32,
        hc_a_up: *const c_void, ty_a_up: i32,
        g_qkvz_w: *const c_void, ty_qkvz: i32,
        g_ba_w: *const c_void, ty_ba: i32,
        g_out_w: *const c_void, ty_out: i32,
        g_conv_w: *const c_void,
        g_ssm_a: *const c_void,
        g_ssm_dt: *const c_void,
        g_ssm_norm: *const c_void,
        d_ssm_state: *mut c_void,
        d_conv_state: *mut c_void,
        hc_f_norm: *const c_void, hc_f_down: *const c_void, ty_f_down: i32,
        hc_f_up: *const c_void, ty_f_up: i32,
        gate_w: *const c_void, ty_gate: i32, n_exp: i32,
        d_work_buf: *mut c_void,
        h_res_in: *const f32, h_res_out: *mut f32,
        h_cur_out: *mut f32, h_inj_out: *mut f32,
        h_logits_out: *mut f32,
        dim: i32, n_hc: i32, lr: i32, n_k: i32, n_v: i32,
        head_k: i32, conv_k: i32, eps: f32,
        h_prev_sub: *const f32, h_prev_inj: *const f32, d_res_buf: *mut c_void,
        io_graph_exec: *mut *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn airtier_cuda_qwen4_recurrent_layer_dev(
        hc_a_norm: *const c_void, hc_a_down: *const c_void, ty_a_down: i32,
        hc_a_up: *const c_void, ty_a_up: i32,
        g_qkvz_w: *const c_void, ty_qkvz: i32,
        g_ba_w: *const c_void, ty_ba: i32,
        g_out_w: *const c_void, ty_out: i32,
        g_conv_w: *const c_void,
        g_ssm_a: *const c_void,
        g_ssm_dt: *const c_void,
        g_ssm_norm: *const c_void,
        d_ssm_state: *mut c_void,
        d_conv_state: *mut c_void,
        hc_f_norm: *const c_void, hc_f_down: *const c_void, ty_f_down: i32,
        hc_f_up: *const c_void, ty_f_up: i32,
        gate_w: *const c_void, ty_gate: i32, n_exp: i32,
        d_work_buf: *mut c_void,
        h_res_in: *const f32, h_res_out: *mut f32,
        h_cur_out: *mut f32, h_inj_out: *mut f32,
        h_logits_out: *mut f32,
        dim: i32, n_hc: i32, lr: i32, n_k: i32, n_v: i32,
        head_k: i32, conv_k: i32, eps: f32,
        h_prev_sub: *const f32, h_prev_inj: *const f32, d_res_buf: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn airtier_cuda_qwen4_full_attn_layer_delta_dev(
        hc_a_norm: *const c_void, hc_a_down: *const c_void, ty_a_down: i32,
        hc_a_up: *const c_void, ty_a_up: i32,
        q_w: *const c_void, ty_q: i32,
        k_w: *const c_void, ty_k: i32,
        v_w: *const c_void, ty_v: i32,
        o_w: *const c_void, ty_o: i32,
        idxk_w: *const c_void, ty_idxk: i32, compute_idxk: i32,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        hc_f_norm: *const c_void, hc_f_down: *const c_void, ty_f_down: i32,
        hc_f_up: *const c_void, ty_f_up: i32,
        gate_w: *const c_void, ty_gate: i32, n_exp: i32,
        d_work_buf: *mut c_void, work_floats: i32,
        h_res_in: *const f32, h_khist: *const f32, h_vhist: *const f32, n_prev: i32,
        h_res_out: *mut f32, h_cur_out: *mut f32, h_inj_out: *mut f32,
        h_logits_out: *mut f32,
        h_k_out: *mut f32, h_v_out: *mut f32, h_idxk_out: *mut f32,
        dim: i32, n_hc: i32, lr: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32,
        rope_dim: i32, pos: i32, rope_theta: f32, eps: f32,
        kv_hist_cap: i32, idx_dim: i32,
        h_prev_sub: *const f32, h_prev_inj: *const f32, d_res_buf: *mut c_void,
        d_kv_cache_buf: *mut c_void, io_kv_cached_len: *mut i32,
    ) -> i32;
    fn airtier_cuda_qwen4_final_logits_dev(
        hc_norm: *const c_void, hc_down: *const c_void, ty_down: i32,
        hc_up: *const c_void, ty_up: i32,
        lm_head: *const c_void, ty_lm: i32,
        d_work_buf: *mut c_void, work_floats: i32,
        h_res_hc: *const f32, h_logits: *mut f32,
        dim: i32, n_hc: i32, lr: i32, vocab: i32, eps: f32,
        h_prev_sub: *const f32, h_prev_inj: *const f32, d_res_buf: *mut c_void,
    ) -> i32;
    fn airtier_cuda_qwen4_gdn_step_dev(
        d_qkvz_w: *const c_void, ty_qkvz: i32,
        d_ba_w: *const c_void, ty_ba: i32,
        d_out_w: *const c_void, ty_out: i32,
        d_conv_w: *const c_void,
        d_ssm_a: *const c_void,
        d_ssm_dt: *const c_void,
        d_ssm_norm: *const c_void,
        d_ssm_state: *mut c_void,
        d_conv_state: *mut c_void,
        d_x_buf: *mut c_void,
        d_work_buf: *mut c_void,
        h_cur: *const f32,
        h_out: *mut f32,
        dim: i32, n_k: i32, n_v: i32, head_k: i32, conv_k: i32, eps: f32,
    ) -> i32;
    fn airtier_cuda_gdp_step_dev(
        d_q_w: *const c_void, ty_q: i32,
        d_k_w: *const c_void, ty_k: i32,
        d_v_w: *const c_void, ty_v: i32,
        d_a_w: *const c_void, ty_a: i32,
        d_b_w: *const c_void, ty_b: i32,
        d_g_w: *const c_void, ty_g: i32,
        d_out_w: *const c_void, ty_out: i32,
        d_conv_w: *const c_void,
        d_ssm_a: *const c_void,
        d_ssm_dt: *const c_void,
        d_ssm_norm: *const c_void,
        d_ssm_state: *mut c_void,
        d_conv_state: *mut c_void,
        h_x_norm: *const f32,
        h_out: *mut f32,
        dim: i32,
        n_heads: i32,
        k_dim: i32,
        v_dim: i32,
        q_len: i32,
        k_len: i32,
        v_len: i32,
        conv_k: i32,
        order: i32,
        rms_eps: f32,
    ) -> i32;
    fn airtier_cuda_gdp_batch_dev(
        d_q_w: *const c_void, ty_q: i32,
        d_k_w: *const c_void, ty_k: i32,
        d_v_w: *const c_void, ty_v: i32,
        d_a_w: *const c_void, ty_a: i32,
        d_b_w: *const c_void, ty_b: i32,
        d_g_w: *const c_void, ty_g: i32,
        d_out_w: *const c_void, ty_out: i32,
        d_conv_w: *const c_void,
        d_ssm_a: *const c_void,
        d_ssm_dt: *const c_void,
        d_ssm_norm: *const c_void,
        d_ssm_state: *mut c_void,
        d_conv_state: *mut c_void,
        h_xs_norm: *const f32,
        h_outs: *mut f32,
        h_ssm_snaps: *const *mut f32,
        h_conv_snaps: *const *mut f32,
        ssm_len: i32,
        conv_len: i32,
        dim: i32,
        nb: i32,
        n_heads: i32,
        k_dim: i32,
        v_dim: i32,
        q_len: i32,
        k_len: i32,
        v_len: i32,
        conv_k: i32,
        order: i32,
        rms_eps: f32,
    ) -> i32;
    fn airtier_cuda_layer_forward_dev(
        d_attn_q: *const c_void, d_attn_k: *const c_void, d_attn_v: *const c_void, d_attn_out_w: *const c_void,
        d_ffn_gate: *const c_void, d_ffn_up: *const c_void, d_ffn_down: *const c_void,
        ty_q: i32, ty_k: i32, ty_v: i32, ty_attn_out: i32,
        ty_ffn_gate: i32, ty_ffn_up: i32, ty_ffn_down: i32,
        d_attn_norm_w: *const f32, d_ffn_norm_w: *const f32,
        d_attn_q_norm_w: *const f32, d_attn_k_norm_w: *const f32,
        d_post_attn_norm_w: *const f32, d_post_ffn_norm_w: *const f32,
        has_qk_norm: i32, has_post_attn_norm: i32, has_post_ffn_norm: i32,
        d_x: *mut f32, d_x_norm: *mut f32, d_q: *mut f32, d_k: *mut f32, d_v: *mut f32,
        d_attn_out_buf: *mut f32, d_proj_out: *mut f32, d_gate: *mut f32, d_up: *mut f32, d_act: *mut f32,
        dim: i32, q_dim: i32, kv_dim: i32, ffn_dim: i32,
        head_dim: i32, n_heads: i32, n_kv_heads: i32,
        pos: i32, theta_base: f32, rms_norm_eps: f32, post_norm_eps: f32,
        layer: i32, seq_len: i32,
    ) -> i32;
    fn airtier_cuda_mamba2_ssm_step(
        A: *const f32, D: *const f32, C: *const f32,
        dt: *const f32, B: *const f32, x_conv: *const f32,
        h: *mut f32, z: *const f32, out: *mut f32,
        state_size: i32, n_groups: i32,
    ) -> i32;
    fn airtier_cuda_mamba2_conv1d_step(
        weight: *const f32, x: *const f32,
        conv_state: *mut f32, x_conv: *mut f32,
        conv_kernel: i32, d_ssm: i32,
    ) -> i32;
    fn airtier_cuda_moe_shared_and_experts(
        d_sh_up: *const c_void, ty_sh_up: i32,
        d_sh_dn: *const c_void, ty_sh_dn: i32,
        sh_len: i32, dim: i32,
        h_shexp_norm: *const f32, h_sh_out: *mut f32,
        n_exp: i32,
        d_up_ptrs: *const *const c_void, ty_up: i32,
        d_dn_ptrs: *const *const c_void, ty_dn: i32,
        exp_ffn: i32, latent_dim: i32,
        h_latent_in: *const f32, h_gpu_eo: *mut f32,
        d_x: *mut f32, d_proj_out: *mut f32, d_act: *mut f32,
    ) -> i32;
    fn airtier_cuda_matvec_multi_x_dev_no_host(
        d_w: *const c_void, ty_code: i32, d_xs: *mut c_void, d_outs: *mut c_void,
        rows: i32, cols: i32, nb: i32,
    ) -> i32;
    fn airtier_cuda_moe_batch_gpu(
        d_sh_up: *const c_void, ty_sh_up: i32,
        d_sh_dn: *const c_void, ty_sh_dn: i32,
        sh_len: i32, dim: i32, nb: i32,
        h_shexp_in: *const f32, h_sh_out: *mut f32,
        n_exp: i32,
        d_up_ptrs: *const *const c_void, ty_up: i32,
        d_dn_ptrs: *const *const c_void, ty_dn: i32,
        exp_counts: *const i32,
        exp_ffn: i32, latent_dim: i32,
        h_exp_xs: *const f32, total_exp_x: i32, h_exp_outs: *mut f32,
        d_x: *mut f32, d_proj_out: *mut f32, d_act: *mut f32,
    ) -> i32;
}

#[derive(Debug, Clone, Copy)]
struct DevPtr(*mut c_void);
unsafe impl Send for DevPtr {}
unsafe impl Sync for DevPtr {}

/// Device-resident GDP read-write state (`ssm_state` / `conv_state`) for one layer.
///
/// Keyed by the stable host-slice pointer (the engine's per-layer `Vec`s are sized once and
/// never re-allocated), so the state is uploaded to VRAM once and then modified in place on
/// the device. The `dirty` flag tracks whether the device copy diverges from the host slice,
/// which lets snapshots / session restore / import stay coherent without a D2H on every step.
/// Typed key for device-resident GDP state: combines host address and byte length so a
/// reallocated/resized slice at the same address cannot alias a stale device buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GdpStateKey {
    addr: usize,
    bytes: usize,
}

impl GdpStateKey {
    #[inline]
    fn from_slice(s: &[f32]) -> Self {
        Self {
            addr: s.as_ptr() as usize,
            bytes: core::mem::size_of_val(s),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GdpDeviceState {
    ptr: DevPtr,
    len: usize,
    dirty: bool,
}

struct CudaCache {
    weights: HashMap<usize, (DevPtr, usize)>,
    used_bytes: usize,
    budget_bytes: usize,
    /// Reusable free device buffers (exact-size) so expert swaps avoid cudaMalloc/cudaFree.
    pool: Vec<(DevPtr, usize)>,
    pool_bytes: usize,
    /// Device-resident GDP read-write state, keyed by `(host_ptr, byte_len)`.
    gdp_states: HashMap<GdpStateKey, GdpDeviceState>,
    // Persistent device activation buffers for fused layer forward (allocated once, reused).
    d_x: Option<(DevPtr, usize)>,
    d_x_norm: Option<(DevPtr, usize)>,
    d_q: Option<(DevPtr, usize)>,
    d_k: Option<(DevPtr, usize)>,
    d_v: Option<(DevPtr, usize)>,
    d_attn_out: Option<(DevPtr, usize)>,
    d_proj_out: Option<(DevPtr, usize)>,
    d_gate: Option<(DevPtr, usize)>,
    d_up: Option<(DevPtr, usize)>,
    d_act: Option<(DevPtr, usize)>,
    d_qwen4_res: Option<(DevPtr, usize)>,
    /// Per-layer captured CUDA Graphs for Qwen4 recurrent core, keyed by
    /// `(d_res_buf, d_work_buf, hc_a_norm)` so reallocated buffers never replay stale ptrs.
    qwen4_rec_graphs: HashMap<(usize, usize, usize), DevPtr>,
    /// Persistent per-layer device KV history buffers for Qwen4 delta-append attention,
    /// keyed by `d_q_w as usize` -> `(ptr, cap_bytes, cached_len)`.
    qwen4_kv_hist: HashMap<usize, (DevPtr, usize, i32)>,
}

impl CudaCache {
    fn alloc_device(&mut self, bytes: usize) -> *mut c_void {
        if let Some(pos) = self.pool.iter().position(|(_, cap)| *cap == bytes) {
            let (ptr, cap) = self.pool.swap_remove(pos);
            self.pool_bytes = self.pool_bytes.saturating_sub(cap);
            return ptr.0;
        }
        unsafe { airtier_cuda_alloc(bytes) }
    }

    fn release_device(&mut self, ptr: *mut c_void, len: usize) {
        // Pool small (expert-slice) buffers for fast reuse; free large ones immediately.
        if len <= 16 * 1024 * 1024 && self.pool_bytes + len <= 96 * 1024 * 1024 {
            self.pool.push((DevPtr(ptr), len));
            self.pool_bytes += len;
        } else {
            unsafe { airtier_cuda_free(ptr) };
        }
    }

    fn get_or_upload_gdp(&mut self, host_slice: &[u8]) -> Option<*mut c_void> {
        let key = host_slice.as_ptr() as usize;
        if let Some((ptr, len)) = self.weights.get(&key) {
            if *len == host_slice.len() {
                return Some(ptr.0);
            }
        }
        // Allow up to 96 MiB over budget for tiny recurrent GDP state/params (already safely
        // inside `new_auto`'s 256 MiB free-VRAM headroom on RTX 3050 4 GiB).
        if self.used_bytes + host_slice.len() > self.budget_bytes + 96 * 1024 * 1024 {
            return None;
        }
        let d_ptr = self.alloc_device(host_slice.len());
        if d_ptr.is_null() {
            return None;
        }
        let rc = unsafe {
            airtier_cuda_upload_into(
                d_ptr,
                host_slice.as_ptr() as *const c_void,
                host_slice.len(),
            )
        };
        if rc != 0 {
            self.release_device(d_ptr, host_slice.len());
            return None;
        }
        // Intentionally do NOT increment `self.used_bytes` so tiny GDP recurrent state (~35 MiB)
        // stays within `new_auto`'s 256 MiB safety margin without evicting hot MoE expert slots.
        self.weights.insert(key, (DevPtr(d_ptr), host_slice.len()));
        Some(d_ptr)
    }

    fn get_or_upload(&mut self, host_slice: &[u8]) -> Option<*mut c_void> {
        let key = host_slice.as_ptr() as usize;
        if let Some((ptr, len)) = self.weights.get(&key) {
            if *len == host_slice.len() {
                return Some(ptr.0);
            }
        }
        if self.used_bytes + host_slice.len() > self.budget_bytes {
            return None;
        }
        let d_ptr = self.alloc_device(host_slice.len());
        if d_ptr.is_null() {
            return None;
        }
        let rc = unsafe {
            airtier_cuda_upload_into(
                d_ptr,
                host_slice.as_ptr() as *const c_void,
                host_slice.len(),
            )
        };
        if rc != 0 {
            self.release_device(d_ptr, host_slice.len());
            return None;
        }
        self.used_bytes += host_slice.len();
        self.weights.insert(key, (DevPtr(d_ptr), host_slice.len()));
        Some(d_ptr)
    }

    /// Return the device pointer for GDP read-write state (`ssm_state` / `conv_state`), uploading
    /// from `host_slice` once on first use. The device copy is then modified in place by the
    /// GDP kernel; call `gdp_mark_dirty` / `gdp_sync_to_host` to keep host and device coherent.
    fn gdp_state_device(&mut self, host_slice: &[f32]) -> Option<*mut c_void> {
        let key = GdpStateKey::from_slice(host_slice);
        let bytes = key.bytes;
        if let Some(st) = self.gdp_states.get(&key) {
            if st.len == bytes {
                return Some(st.ptr.0);
            }
        }
        let d_ptr = self.alloc_device(bytes);
        if d_ptr.is_null() {
            return None;
        }
        let rc = unsafe {
            airtier_cuda_upload_into(
                d_ptr,
                host_slice.as_ptr() as *const c_void,
                bytes,
            )
        };
        if rc != 0 {
            self.release_device(d_ptr, bytes);
            return None;
        }
        self.gdp_states.insert(key, GdpDeviceState { ptr: DevPtr(d_ptr), len: bytes, dirty: false });
        Some(d_ptr)
    }

    /// Force-upload `host_slice` to the device-resident GDP state (used after `import_session_state`,
    /// `reset_session`, or snapshot restore so the GPU resumes from the host's state).
    fn gdp_sync_from_host(&mut self, host_slice: &[f32]) -> bool {
        let key = GdpStateKey::from_slice(host_slice);
        let bytes = key.bytes;
        match self.gdp_states.get_mut(&key) {
            Some(st) if st.len == bytes => {
                let rc = unsafe {
                    airtier_cuda_upload_into(
                        st.ptr.0,
                        host_slice.as_ptr() as *const c_void,
                        bytes,
                    )
                };
                if rc != 0 {
                    return false;
                }
                st.dirty = false;
                true
            }
            _ => {
                let d_ptr = self.alloc_device(bytes);
                if d_ptr.is_null() {
                    return false;
                }
                let rc = unsafe {
                    airtier_cuda_upload_into(
                        d_ptr,
                        host_slice.as_ptr() as *const c_void,
                        bytes,
                    )
                };
                if rc != 0 {
                    self.release_device(d_ptr, bytes);
                    return false;
                }
                self.gdp_states.insert(key, GdpDeviceState { ptr: DevPtr(d_ptr), len: bytes, dirty: false });
                true
            }
        }
    }

    /// Download the device-resident GDP state back to `host_slice` if it has been modified on
    /// the device (`dirty`). Used before snapshots, session export, and reset so the host stays
    /// coherent with the GPU. Returns `true` if the host now reflects the device state.
    fn gdp_sync_to_host(&mut self, host_slice: &mut [f32]) -> bool {
        let key = GdpStateKey::from_slice(host_slice);
        let bytes = key.bytes;
        let Some(st) = self.gdp_states.get_mut(&key) else {
            return false;
        };
        if st.len != bytes || !st.dirty {
            return true;
        }
        unsafe {
            airtier_cuda_download_host(
                st.ptr.0,
                host_slice.as_mut_ptr() as *mut c_void,
                bytes,
            )
        };
        st.dirty = false;
        true
    }

    /// Mark the GDP state backing `host_slice` as dirty (device has been modified). Called by
    /// `try_gdp_step_cuda` after each step so `gdp_sync_to_host` knows a D2H is needed.
    fn gdp_mark_dirty(&mut self, host_slice: &[f32]) {
        let key = GdpStateKey::from_slice(host_slice);
        if let Some(st) = self.gdp_states.get_mut(&key) {
            st.dirty = true;
        }
    }

    fn ensure_qwen4_res(&mut self, bytes: usize) -> Option<*mut c_void> {
        let ok = self.d_qwen4_res.as_ref().is_some_and(|(_, cap)| *cap >= bytes);
        if !ok {
            if let Some((old, _)) = self.d_qwen4_res.take() {
                unsafe { airtier_cuda_free(old.0) };
            }
            let ptr = unsafe { airtier_cuda_alloc(bytes) };
            if ptr.is_null() {
                return None;
            }
            self.d_qwen4_res = Some((DevPtr(ptr), bytes));
        }
        self.d_qwen4_res.map(|(p, _)| p.0)
    }

    fn ensure_scratch(&mut self, x_bytes: usize, out_bytes: usize) -> Option<(*mut c_void, *mut c_void)> {
        let dx_ok = self.d_x.as_ref().is_some_and(|(_, cap)| *cap >= x_bytes);
        if !dx_ok {
            if let Some((old, _)) = self.d_x.take() {
                unsafe { airtier_cuda_free(old.0) };
            }
            let ptr = unsafe { airtier_cuda_alloc(x_bytes) };
            if ptr.is_null() {
                return None;
            }
            self.d_x = Some((DevPtr(ptr), x_bytes));
        }
        let do_ok = self.d_proj_out.as_ref().is_some_and(|(_, cap)| *cap >= out_bytes);
        if !do_ok {
            if let Some((old, _)) = self.d_proj_out.take() {
                unsafe { airtier_cuda_free(old.0) };
            }
            let ptr = unsafe { airtier_cuda_alloc(out_bytes) };
            if ptr.is_null() {
                return None;
            }
            self.d_proj_out = Some((DevPtr(ptr), out_bytes));
        }
        Some((self.d_x.as_ref()?.0.0, self.d_proj_out.as_ref()?.0.0))
    }
}

impl Drop for CudaCache {
    fn drop(&mut self) {
        for (_, (ptr, _, _)) in self.qwen4_kv_hist.drain() {
            unsafe { airtier_cuda_free(ptr.0) };
        }
        for (_, exec) in self.qwen4_rec_graphs.drain() {
            unsafe { airtier_cuda_graph_exec_destroy(exec.0) };
        }
        for (_, (ptr, _)) in self.weights.drain() {
            unsafe { airtier_cuda_free(ptr.0) };
        }
        for (_, st) in self.gdp_states.drain() {
            unsafe { airtier_cuda_free(st.ptr.0) };
        }
        for (ptr, _) in self.pool.drain(..) {
            unsafe { airtier_cuda_free(ptr.0) };
        }
        for buf in [
            self.d_x.take(), self.d_x_norm.take(), self.d_q.take(), self.d_k.take(), self.d_v.take(),
            self.d_attn_out.take(), self.d_proj_out.take(), self.d_gate.take(),
            self.d_up.take(), self.d_act.take(), self.d_qwen4_res.take(),
        ] {
            if let Some((ptr, _)) = buf {
                unsafe { airtier_cuda_free(ptr.0) };
            }
        }
    }
}

/// Persistent VRAM-cached CUDA backend targeting `sm_86+` (RTX 3050 Laptop 4 GB).
///
/// Weights are uploaded to device memory **once** up to `budget_bytes`; any remaining layers
/// fall back seamlessly to the multi-threaded `CpuBackend`.
pub struct CudaBackend {
    fallback: CpuBackend,
    cache: Mutex<CudaCache>,
    device_count: i32,
    layer_cache: Mutex<HashMap<String, HashMap<String, (u64, usize, GgmlType)>>>,
    /// When true, trunk projections bypass VRAM and run on CPU from RAM/SSD mmap; only the
    /// MoE experts routed through `try_moe_shared_and_experts` / `cache_weight_if_fits` are
    /// pinned in VRAM (`--vram-policy experts`).
    trunk_cpu: AtomicBool,
    /// Adaptive VRAM management: minimum free bytes to maintain.
    vram_watermark_bytes: AtomicUsize,
    /// Last adjustment timestamp (nanos since `boot_time`) to limit adjustment frequency.
    last_adjust_ns: AtomicU64,
    /// Monotonic origin for rate-limiting `adjust_budget_from_free_vram`.
    boot_time: Instant,
}

impl CudaBackend {
    pub fn new(vram_budget_bytes: usize) -> Result<Self, BackendError> {
        let count = unsafe { airtier_cuda_device_count() };
        if count <= 0 {
            return Err(BackendError::CudaUnavailable);
        }
        Ok(Self {
            fallback: CpuBackend::new(),
            cache: Mutex::new(CudaCache {
                weights: HashMap::new(),
                used_bytes: 0,
                budget_bytes: vram_budget_bytes,
                pool: Vec::new(),
                pool_bytes: 0,
                gdp_states: HashMap::new(),
                d_x: None,
                d_x_norm: None,
                d_q: None,
                d_k: None,
                d_v: None,
                d_attn_out: None,
                d_proj_out: None,
                d_gate: None,
                d_up: None,
                d_act: None,
                d_qwen4_res: None,
                qwen4_rec_graphs: HashMap::new(),
                qwen4_kv_hist: HashMap::new(),
            }),
            device_count: count,
            layer_cache: Mutex::new(HashMap::new()),
            trunk_cpu: AtomicBool::new(false),
            vram_watermark_bytes: AtomicUsize::new(64 * 1024 * 1024), // 64 MiB safety watermark
            last_adjust_ns: AtomicU64::new(0),
            boot_time: Instant::now(),
        })
    }

    /// Auto-size the VRAM weight budget from the *currently free* device memory after the
    /// CUDA context exists, leaving `headroom_bytes` for the OS desktop and scratch buffers.
    pub fn new_auto(headroom_bytes: usize) -> Result<Self, BackendError> {
        let backend = Self::new(usize::MAX)?;
        let free = Self::free_vram_bytes();
        let total = Self::total_vram_bytes();
        // Size from reported free VRAM minus a safety reserve so WDDM/DWM never pages VRAM over PCIe.
        let reserve = headroom_bytes.max(256 * 1024 * 1024);
        let from_total = total.saturating_sub(reserve.max(550 * 1024 * 1024));
        let from_free = free.saturating_sub(256 * 1024 * 1024);
        let min_budget = 64 * 1024 * 1024;
        let budget = from_total.min(from_free).max(min_budget);
        backend.set_budget_bytes(budget);
        eprintln!(
            "[airtier] CUDA auto budget: total {} MiB, free {} MiB => {} MiB",
            total / (1024 * 1024),
            free / (1024 * 1024),
            budget / (1024 * 1024)
        );
        Ok(backend)
    }

    /// Total VRAM on the active device in bytes.
    pub fn total_vram_bytes() -> usize {
        unsafe { airtier_cuda_total_bytes() }
    }

    /// Replace the VRAM weight budget (used once right after context creation).
    pub fn set_budget_bytes(&self, budget_bytes: usize) {
        if let Ok(mut cache) = self.cache.lock() {
            cache.budget_bytes = budget_bytes;
        }
    }

    /// Set the minimum free VRAM watermark in bytes. When free VRAM drops below this,
    /// `adjust_budget_from_free_vram` will evict coldest pinned experts to make room.
    pub fn set_vram_watermark(&self, bytes: usize) {
        self.vram_watermark_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Sample free VRAM and adapt the budget: if free VRAM is below the watermark, reduce
    /// the budget to force expert eviction on the next cache miss. If free VRAM is comfortably
    /// above the watermark, increase the budget to pin more experts.
    ///
    /// Call periodically (e.g. once per decode step) — adjustments are rate-limited to once
    /// per second to avoid thrashing.
    pub fn adjust_budget_from_free_vram(&self) {
        // Rate limit: at most once per second.
        let now = self.boot_time.elapsed().as_nanos() as u64;
        let last = self.last_adjust_ns.load(Ordering::Relaxed);
        if now.saturating_sub(last) < 1_000_000_000 {
            return;
        }
        let free = unsafe { airtier_cuda_free_bytes() };
        let budget = self.cache.lock().map(|c| c.budget_bytes).unwrap_or(0);
        let used = self.cache.lock().map(|c| c.used_bytes).unwrap_or(0);
        let watermark = self.vram_watermark_bytes.load(Ordering::Relaxed);
        let new_budget = if free < watermark {
            // Free VRAM is low: shrink budget to force evictions.
            (budget.saturating_sub(32 * 1024 * 1024)).max(64 * 1024 * 1024)
        } else if free > watermark * 4 && used > budget * 9 / 10 {
            // Free VRAM is plentiful and budget is nearly full: grow it.
            (budget + 32 * 1024 * 1024).min(free.saturating_sub(watermark))
        } else {
            budget
        };
        if new_budget != budget {
            self.set_budget_bytes(new_budget);
            eprintln!(
                "[airtier] adaptive VRAM: free={}MiB used={}MiB budget={}MiB => {}MiB",
                free / (1024 * 1024),
                used / (1024 * 1024),
                budget / (1024 * 1024),
                new_budget / (1024 * 1024),
            );
        }
        self.last_adjust_ns.store(now, Ordering::Relaxed);
    }

    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    /// Route all trunk projections (non-expert weights) to CPU RAM/SSD, leaving VRAM for hot
    /// experts only. This is slower on this class of hardware (trunk is read every token), but
    /// enforces a strict experts-only VRAM policy when requested.
    pub fn set_trunk_cpu(&self, enabled: bool) {
        self.trunk_cpu.store(enabled, Ordering::Relaxed);
    }

    pub fn trunk_cpu_enabled(&self) -> bool {
        self.trunk_cpu.load(Ordering::Relaxed)
    }

    pub fn cached_vram_bytes(&self) -> usize {
        self.cache.lock().map(|c| c.used_bytes).unwrap_or(0)
    }

    /// Bytes used by resident (uploaded) layer weights on device.
    pub fn resident_vram_bytes(&self) -> usize {
        self.cached_vram_bytes()
    }

    /// Enable or disable zero-stall async stream pipelining (for GPU-resident layer chains).
    pub fn set_async_mode(&self, enabled: bool) {
        unsafe { airtier_cuda_set_async_mode(if enabled { 1 } else { 0 }) };
    }

    /// Synchronize all queued async kernels on the dedicated CUDA stream.
    pub fn sync_stream(&self) {
        unsafe { airtier_cuda_sync_stream() };
    }
}

impl ComputeBackend for CudaBackend {
    fn rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if x.len() != weight.len() || x.len() != out.len() {
            return Err(BackendError::ShapeMismatch {
                expected: x.len(),
                got: out.len(),
            });
        }
        // `airtier_cuda_rmsnorm` calls cudaMalloc/cudaFree per invocation, which is far
        // slower than CPU for host-resident vectors (<64K elements).
        self.fallback.rmsnorm(x, weight, eps, out)
    }

    fn rope(&self, qk: &mut [f32], head_dim: usize, pos: usize, theta_base: f32) {
        self.fallback.rope(qk, head_dim, pos, theta_base);
    }

    fn swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        if gate.len() != up.len() || gate.len() != out.len() {
            return Err(BackendError::ShapeMismatch {
                expected: gate.len(),
                got: out.len(),
            });
        }
        // Avoid cudaMalloc/cudaFree round-trips for host-resident SwiGLU vectors (e.g. Llama-1B ffn_dim=8192).
        self.fallback.swiglu(gate, up, out)
    }

    fn softmax(&self, x: &mut [f32]) {
        self.fallback.softmax(x);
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
        if self.trunk_cpu.load(Ordering::Relaxed) {
            return self.fallback.matvec(weight, weight_type, rows, cols, x, out);
        }

        let supported = matches!(
            weight_type,
            GgmlType::F32
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ1S
                | GgmlType::IQ2S
                | GgmlType::MXFP4
                | GgmlType::IQ4XS
                | GgmlType::Q2_0
                | GgmlType::BF16
        ) && (!matches!(weight_type, GgmlType::Q8_0 | GgmlType::MXFP4) || cols % 32 == 0)
            && (weight_type != GgmlType::Q2_0 || cols % 64 == 0)
            && (!matches!(
                weight_type,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ1S | GgmlType::IQ2S | GgmlType::IQ4XS
            ) || cols % 256 == 0);

        if supported {
            if let Ok(_stream_guard) = GLOBAL_STREAM_LOCK.lock() {
                if let Ok(mut cache) = self.cache.lock() {
                    if let Some(d_w) = cache.get_or_upload(weight) {
                        if let Some((d_x, d_out)) = cache.ensure_scratch(cols * 4, rows * 4) {
                            let rc = match weight_type {
                                GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ1S | GgmlType::IQ2S | GgmlType::MXFP4 | GgmlType::IQ4XS | GgmlType::Q2_0 | GgmlType::BF16 => {
                                    let Some(ty_code) = ggml_to_cuda_ty(weight_type) else {
                                        return self.fallback.matvec(weight, weight_type, rows, cols, x, out);
                                    };
                                    let h2d = unsafe { airtier_cuda_h2d_async(d_x, x.as_ptr(), cols * 4) };
                                    if h2d != 0 {
                                        -1
                                    } else {
                                        let krc = unsafe {
                                            airtier_cuda_matvec_dev_no_host(d_w, ty_code, d_x, d_out, rows as i32, cols as i32)
                                        };
                                        if krc != 0 {
                                            -1
                                        } else {
                                            unsafe { airtier_cuda_d2h_sync(d_out, out.as_mut_ptr(), rows * 4) }
                                        }
                                    }
                                }
                                GgmlType::F32 => unsafe {
                                    airtier_cuda_matvec_f32_dev(
                                        d_w,
                                        d_x,
                                        d_out,
                                        x.as_ptr(),
                                        out.as_mut_ptr(),
                                        rows as i32,
                                        cols as i32,
                                    )
                                },
                                GgmlType::Q8_0 => unsafe {
                                    airtier_cuda_matvec_q8_0_dev(
                                        d_w,
                                        d_x,
                                        d_out,
                                        x.as_ptr(),
                                        out.as_mut_ptr(),
                                        rows as i32,
                                        cols as i32,
                                    )
                                },
                                GgmlType::Q4K => unsafe {
                                    airtier_cuda_matvec_q4_k_dev(
                                        d_w,
                                        d_x,
                                        d_out,
                                        x.as_ptr(),
                                        out.as_mut_ptr(),
                                        rows as i32,
                                        cols as i32,
                                    )
                                },
                                GgmlType::Q5K => unsafe {
                                    airtier_cuda_matvec_q5_k_dev(
                                        d_w,
                                        d_x,
                                        d_out,
                                        x.as_ptr(),
                                        out.as_mut_ptr(),
                                        rows as i32,
                                        cols as i32,
                                    )
                                },
                                GgmlType::Q6K => unsafe {
                                    airtier_cuda_matvec_q6_k_dev(
                                        d_w,
                                        d_x,
                                        d_out,
                                        x.as_ptr(),
                                        out.as_mut_ptr(),
                                        rows as i32,
                                        cols as i32,
                                    )
                                },
                                _ => -1,
                            };
                            if rc == 0 {
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }

        self.fallback.matvec(weight, weight_type, rows, cols, x, out)
    }

    fn matvec_batch_same_x(
        &self,
        x: &[f32],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        let cols = x.len();
        if ops.is_empty() {
            return Ok(());
        }
        if self.trunk_cpu.load(Ordering::Relaxed) {
            for (weight, ty, rows, out) in ops.iter_mut() {
                self.fallback.matvec(weight, *ty, *rows, cols, x, out)?;
            }
            return Ok(());
        }
        // Validate shapes and check if every op can run on CUDA in one batched stream launch.
        let mut total_rows = 0usize;
        let mut all_cuda = true;
        for (_, ty, rows, out) in ops.iter() {
            if out.len() != *rows {
                return Err(BackendError::ShapeMismatch {
                    expected: *rows,
                    got: out.len(),
                });
            }
            let supported = matches!(
                *ty,
                GgmlType::F32
                    | GgmlType::Q8_0
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::IQ2XXS
                    | GgmlType::IQ2XS
                    | GgmlType::IQ2S
                    | GgmlType::IQ1S
                    | GgmlType::MXFP4
                    | GgmlType::IQ4XS
                    | GgmlType::Q2_0
                    | GgmlType::BF16
            ) && (!matches!(*ty, GgmlType::Q8_0 | GgmlType::MXFP4) || cols % 32 == 0)
                && (*ty != GgmlType::Q2_0 || cols % 64 == 0)
                && (!matches!(
                    *ty,
                    GgmlType::Q4K
                        | GgmlType::Q5K
                        | GgmlType::Q6K
                        | GgmlType::IQ2XXS
                        | GgmlType::IQ2XS
                        | GgmlType::IQ2S
                        | GgmlType::IQ1S
                        | GgmlType::IQ4XS
                ) || cols % 256 == 0);
            if !supported {
                all_cuda = false;
            }
            total_rows += *rows;
        }
        if all_cuda {
            if let Ok(_stream_guard) = GLOBAL_STREAM_LOCK.lock() {
                if let Ok(mut cache) = self.cache.lock() {
                    let mut d_ws: Vec<(*mut c_void, i32, usize)> = Vec::with_capacity(ops.len());
                    let mut ready = true;
                    for (weight, ty, rows, _) in ops.iter() {
                        let Some(ty_code) = ggml_to_cuda_ty(*ty) else {
                            ready = false;
                            break;
                        };
                        let Some(d_w) = cache.get_or_upload(weight) else {
                            ready = false;
                            break;
                        };
                        d_ws.push((d_w, ty_code, *rows));
                    }
                    if ready {
                        if let Some((d_x, d_out)) = cache.ensure_scratch(cols * 4, total_rows * 4) {
                            let h2d_rc =
                                unsafe { airtier_cuda_h2d_async(d_x, x.as_ptr(), cols * 4) };
                            if h2d_rc == 0 {
                                let mut out_off_bytes = 0usize;
                                let mut launch_ok = true;
                                for &(d_w, ty_code, rows) in &d_ws {
                                    let d_dst = unsafe { (d_out as *mut u8).add(out_off_bytes) as *mut c_void };
                                    let rc = unsafe {
                                        airtier_cuda_matvec_dev_no_host(
                                            d_w,
                                            ty_code,
                                            d_x,
                                            d_dst,
                                            rows as i32,
                                            cols as i32,
                                        )
                                    };
                                    if rc != 0 {
                                        launch_ok = false;
                                        break;
                                    }
                                    out_off_bytes += rows * 4;
                                }
                                if launch_ok {
                                    let mut packed = vec![0.0f32; total_rows];
                                    let d2h_rc = unsafe {
                                        airtier_cuda_d2h_sync(
                                            d_out,
                                            packed.as_mut_ptr(),
                                            total_rows * 4,
                                        )
                                    };
                                    if d2h_rc == 0 {
                                        let mut cursor = 0usize;
                                        for (_, _, rows, out) in ops.iter_mut() {
                                            out.copy_from_slice(&packed[cursor..cursor + *rows]);
                                            cursor += *rows;
                                        }
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fallback: execute sequentially through regular `matvec`.
        for (weight, ty, rows, out) in ops.iter_mut() {
            self.matvec(weight, *ty, *rows, cols, x, out)?;
        }
        Ok(())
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
        if x.len() != cols || out.len() != rows {
            return Some(Err(BackendError::ShapeMismatch {
                expected: cols,
                got: x.len(),
            }));
        }

        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;
        let layer_cache = self.layer_cache.lock().ok()?;
        let resident_map = layer_cache.get(layer)?;
        let (d_w, _w_len, w_ty) = resident_map.get(tensor_name)?;

        // Map GgmlType to CUDA GgmlTypeTy code; return None to fall back to regular matvec/CPU.
        let ty_code = ggml_to_cuda_ty(*w_ty)?;
        if (*w_ty == GgmlType::Q8_0 && cols % 32 != 0)
            || (*w_ty == GgmlType::Q2_0 && cols % 64 != 0)
            || (matches!(*w_ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && cols % 256 != 0)
        {
            return None;
        }

        // Reuse persistent scratch buffers + pinned staging + stream sync (zero cudaMalloc/cudaFree!).
        let (d_x, d_out) = cache.ensure_scratch(cols * 4, rows * 4)?;
        let h2d_rc = unsafe { airtier_cuda_h2d_async(d_x, x.as_ptr(), cols * 4) };
        if h2d_rc != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }

        let rc = unsafe {
            airtier_cuda_matvec_dev_no_host(
                *d_w as *const c_void,
                ty_code,
                d_x,
                d_out,
                rows as i32,
                cols as i32,
            )
        };
        if rc != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }

        let d2h_rc = unsafe { airtier_cuda_d2h_sync(d_out, out.as_mut_ptr(), rows * 4) };
        if d2h_rc != 0 {
            Some(Err(BackendError::CudaUnavailable))
        } else {
            Some(Ok(()))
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
        let rc = unsafe {
            airtier_cuda_mamba2_conv1d_step(
                weight.as_ptr(),
                x.as_ptr(),
                conv_state.as_mut_ptr(),
                x_conv.as_mut_ptr(),
                conv_kernel as i32,
                x.len() as i32,
            )
        };
        if rc != 0 {
            return Err(BackendError::CudaUnavailable);
        }
        Ok(())
    }

    fn mamba2_ssm_step(
        &self,
        #[allow(non_snake_case)] A: &[f32],
        #[allow(non_snake_case)] D: &[f32],
        #[allow(non_snake_case)] C: &[f32],
        dt: &[f32],
        #[allow(non_snake_case)] B: &[f32],
        x_conv: &[f32],
        h: &mut [f32],
        z: Option<&[f32]>,
        out: &mut [f32],
        state_size: usize,
        n_groups: usize,
    ) -> Result<(), BackendError> {
        let z_ptr = z.map(|z| z.as_ptr()).unwrap_or(std::ptr::null());
        let rc = unsafe {
            airtier_cuda_mamba2_ssm_step(
                A.as_ptr(),
                D.as_ptr(),
                C.as_ptr(),
                dt.as_ptr(),
                B.as_ptr(),
                x_conv.as_ptr(),
                h.as_mut_ptr(),
                z_ptr,
                out.as_mut_ptr(),
                state_size as i32,
                n_groups as i32,
            )
        };
        if rc != 0 {
            return Err(BackendError::CudaUnavailable);
        }
        Ok(())
    }

    fn upload_layer(
        &self,
        layer: &str,
        tensors: &[(String, &[u8], GgmlType)],
    ) -> bool {
        let mut cache = match self.cache.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        let total_bytes: usize = tensors.iter().map(|(_, b, _)| b.len()).sum();
        let budget = cache.budget_bytes;
        if total_bytes == 0 || total_bytes > budget {
            return false;
        }
        while cache.used_bytes + total_bytes > budget {
            let mut lc = match self.layer_cache.lock() {
                Ok(lc) => lc,
                Err(_) => return false,
            };
            if let Some(key) = lc.keys().next().cloned() {
                if let Some(map) = lc.remove(&key) {
                    for (_, (ptr, len, _)) in map {
                        unsafe { airtier_cuda_free(ptr as *mut std::ffi::c_void) };
                        cache.used_bytes = cache.used_bytes.saturating_sub(len);
                    }
                    drop(lc);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let mut resident_map: HashMap<String, (u64, usize, GgmlType)> = HashMap::new();
        let mut uploaded = 0usize;
        for (name, bytes, ty) in tensors {
            let ptr = unsafe {
                airtier_cuda_upload(bytes.as_ptr() as *const std::ffi::c_void, bytes.len())
            };
            if ptr.is_null() {
                for (_, (p, _, _)) in &resident_map {
                    unsafe { airtier_cuda_free(*p as *mut std::ffi::c_void) };
                }
                return false;
            }
            resident_map.insert(name.clone(), (ptr as u64, bytes.len(), *ty));
            uploaded += bytes.len();
        }
        cache.used_bytes += uploaded;
        let mut lc = match self.layer_cache.lock() {
            Ok(lc) => lc,
            Err(_) => return false,
        };
        lc.insert(layer.to_string(), resident_map);
        true
    }

    fn layer_resident(&self, layer: &str) -> bool {
        self.layer_cache.lock().map(|lc| lc.contains_key(layer)).unwrap_or(false)
    }

    fn evict_layer(&self, layer: &str) {
        if let Ok(mut lc) = self.layer_cache.lock() {
            if let Some(map) = lc.remove(layer) {
                if let Ok(mut cache) = self.cache.lock() {
                    for (_, (ptr, len, _)) in map {
                        unsafe { airtier_cuda_free(ptr as *mut std::ffi::c_void) };
                        cache.used_bytes = cache.used_bytes.saturating_sub(len);
                    }
                }
            }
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
        CudaBackend::try_matvec_cached(self, weight, weight_type, rows, cols, x, out)
    }

    fn cache_weight_if_fits(&self, weight: &[u8]) -> bool {
        CudaBackend::cache_weight_if_fits(self, weight)
    }

    fn free_weight(&self, weight: &[u8]) -> bool {
        CudaBackend::free_weight(self, weight)
    }

    fn remaining_vram_bytes(&self) -> usize {
        CudaBackend::remaining_vram_bytes(self)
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
        CudaBackend::try_moe_shared_and_experts(
            self, shared, experts, ty_up, ty_dn, exp_ffn, latent_dim, latent_in, gpu_eo_out,
        )
    }

    fn matvec_batch_same_xs(
        &self,
        xs: &[&[f32]],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        CudaBackend::matvec_batch_same_xs(self, xs, ops)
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
        CudaBackend::try_moe_batch_gpu(
            self, shared, experts, ty_up, ty_dn, exp_ffn, latent_dim, exp_xs, total_exp_x, exp_outs,
        )
    }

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
        CudaBackend::try_gdp_step_cuda(
            self, q_w, k_w, v_w, a_w, b_w, g_w, out_w,
            conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
            x_norm, x_out, n_heads, k_dim, v_dim, q_len, k_len, v_len,
            conv_k, order, rms_eps,
        )
    }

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
        CudaBackend::try_gdp_batch_cuda(
            self, q_w, k_w, v_w, a_w, b_w, g_w, out_w,
            conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
            xs_norm, xs_out, nb, n_heads, k_dim, v_dim, q_len, k_len, v_len,
            conv_k, order, rms_eps,
        )
    }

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
        CudaBackend::try_gdp_batch_with_snaps_cuda(
            self, q_w, k_w, v_w, a_w, b_w, g_w, out_w,
            conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
            xs_norm, xs_out, nb, n_heads, k_dim, v_dim, q_len, k_len, v_len,
            conv_k, order, rms_eps, Some(ssm_snaps), Some(conv_snaps),
        )
    }

    fn try_qwen4_hc_mix(
        &self,
        res_hc: &[f32],
        norm_w: &[f32],
        down_w: (&[u8], GgmlType),
        up_w: (&[u8], GgmlType),
        dim: usize,
        n_hc: usize,
        lr: usize,
        eps: f32,
        mixed_out: &mut [f32],
        inj_out: Option<&mut [f32]>,
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_hc_mix(
            self, res_hc, norm_w, down_w, up_w, dim, n_hc, lr, eps, mixed_out, inj_out,
        )
    }

    fn try_qwen4_moe_pinned_launch(
        &self,
        shared: Option<(&[u8], GgmlType, &[u8], GgmlType, &[u8], GgmlType, usize)>,
        experts: &[(&[u8], &[u8], &[u8])],
        ty_g: GgmlType,
        ty_u: GgmlType,
        ty_d: GgmlType,
        dim: usize,
        exp_ffn: usize,
        cur: &[f32],
    ) -> bool {
        CudaBackend::try_qwen4_moe_pinned_launch(
            self, shared, experts, ty_g, ty_u, ty_d, dim, exp_ffn, cur,
        )
    }

    fn try_qwen4_moe_pinned_sync(
        &self,
        n_gpu: usize,
        dim: usize,
        sh_out: Option<&mut [f32]>,
        gpu_outs: &mut [f32],
    ) -> bool {
        CudaBackend::try_qwen4_moe_pinned_sync(self, n_gpu, dim, sh_out, gpu_outs)
    }

    fn try_qwen4_moe_pinned(
        &self,
        shared: Option<(&[u8], GgmlType, &[u8], GgmlType, &[u8], GgmlType, usize, &mut [f32])>,
        experts: &[(&[u8], &[u8], &[u8])],
        ty_g: GgmlType,
        ty_u: GgmlType,
        ty_d: GgmlType,
        dim: usize,
        exp_ffn: usize,
        cur: &[f32],
        gpu_outs: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_moe_pinned(
            self, shared, experts, ty_g, ty_u, ty_d, dim, exp_ffn, cur, gpu_outs,
        )
    }

    fn try_qwen4_gdn_step(
        &self,
        qkvz_w: (&[u8], GgmlType),
        ba_w: (&[u8], GgmlType),
        out_w: (&[u8], GgmlType),
        conv_w: &[f32],
        ssm_a: &[f32],
        ssm_dt: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        conv_state: &mut [f32],
        cur: &[f32],
        out: &mut [f32],
        dim: usize,
        n_k: usize,
        n_v: usize,
        head_k: usize,
        conv_k: usize,
        eps: f32,
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_gdn_step(
            self, qkvz_w, ba_w, out_w, conv_w, ssm_a, ssm_dt, ssm_norm,
            ssm_state, conv_state, cur, out, dim, n_k, n_v, head_k, conv_k, eps,
        )
    }

    fn try_qwen4_recurrent_layer(
        &self,
        call: &mut crate::Qwen4RecurrentLayer<'_>,
        res_hc: &mut [f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_recurrent_layer(self, call, res_hc, cur_out, inj_out, logits_out)
    }

    fn try_qwen4_recurrent_layer_devres(
        &self,
        call: &mut crate::Qwen4RecurrentLayer<'_>,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        res_out: Option<&mut [f32]>,
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_recurrent_layer_devres(
            self, call, res_in, prev_combine, res_out, cur_out, inj_out, logits_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_full_attn_layer(
        &self,
        call: &mut crate::Qwen4FullAttnLayer<'_>,
        res_hc: &mut [f32],
        k_hist: &[f32],
        v_hist: &[f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        idxk_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_full_attn_layer(
            self, call, res_hc, k_hist, v_hist, cur_out, inj_out, logits_out,
            k_out, v_out, idxk_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_full_attn_layer_devres(
        &self,
        call: &mut crate::Qwen4FullAttnLayer<'_>,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        res_out: Option<&mut [f32]>,
        k_hist: &[f32],
        v_hist: &[f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        idxk_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_full_attn_layer_devres(
            self, call, res_in, prev_combine, res_out, k_hist, v_hist, cur_out, inj_out, logits_out,
            k_out, v_out, idxk_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_final_logits(
        &self,
        res_hc: &[f32],
        hc_norm: &[f32],
        hc_down: (&[u8], GgmlType),
        hc_up: (&[u8], GgmlType),
        lm_head: (&[u8], GgmlType),
        dim: usize,
        n_hc: usize,
        lr: usize,
        vocab: usize,
        eps: f32,
        logits: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_final_logits(
            self, res_hc, hc_norm, hc_down, hc_up, lm_head, dim, n_hc, lr, vocab, eps, logits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_qwen4_final_logits_devres(
        &self,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        hc_norm: &[f32],
        hc_down: (&[u8], GgmlType),
        hc_up: (&[u8], GgmlType),
        lm_head: (&[u8], GgmlType),
        dim: usize,
        n_hc: usize,
        lr: usize,
        vocab: usize,
        eps: f32,
        logits: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        CudaBackend::try_qwen4_final_logits_devres(
            self, res_in, prev_combine, hc_norm, hc_down, hc_up, lm_head, dim, n_hc, lr, vocab, eps, logits,
        )
    }

    fn qwen4_download_devres(&self, res_hc: &mut [f32]) -> bool {
        CudaBackend::qwen4_download_devres(self, res_hc)
    }

    fn sync_gdp_state_from_host(&self, ssm_state: &[f32], conv_state: &[f32]) -> bool {
        let mut cache = match self.cache.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        let ok = cache.gdp_sync_from_host(ssm_state) && cache.gdp_sync_from_host(conv_state);
        drop(cache);
        ok
    }

    fn sync_gdp_state_to_host(&self, ssm_state: &mut [f32], conv_state: &mut [f32]) -> bool {
        let mut cache = match self.cache.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        let ok = cache.gdp_sync_to_host(ssm_state) && cache.gdp_sync_to_host(conv_state);
        drop(cache);
        ok
    }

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
        // Fused forward is only implemented via the inherent method on CudaBackend.
        // The trait method returns None to fall back to the regular path.
        None
    }
}

impl CudaBackend {
    /// Layer-resident weight cache methods (used by fused layer forward).

    pub fn budget_bytes_for_log(&self) -> usize {
        self.cache.lock().map(|c| c.budget_bytes).unwrap_or(0)
    }

    fn try_qwen4_hc_mix(
        &self,
        res_hc: &[f32],
        norm_w: &[f32],
        down_w: (&[u8], GgmlType),
        up_w: (&[u8], GgmlType),
        dim: usize,
        n_hc: usize,
        lr: usize,
        eps: f32,
        mixed_out: &mut [f32],
        inj_out: Option<&mut [f32]>,
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) {
            return None;
        }
        let ty_down = ggml_to_cuda_ty(down_w.1)?;
        let ty_up = ggml_to_cuda_ty(up_w.1)?;
        let hc_dim = dim * n_hc;
        let has_inj = inj_out.is_some();
        let rows_d = if has_inj { lr + n_hc } else { lr };
        if res_hc.len() != hc_dim || norm_w.len() != hc_dim || mixed_out.len() != dim {
            return Some(Err(BackendError::ShapeMismatch {
                expected: hc_dim,
                got: res_hc.len(),
            }));
        }
        if let Some(ref inj) = inj_out {
            if inj.len() != n_hc {
                return Some(Err(BackendError::ShapeMismatch {
                    expected: n_hc,
                    got: inj.len(),
                }));
            }
        }
        let norm_bytes = unsafe {
            std::slice::from_raw_parts(norm_w.as_ptr() as *const u8, norm_w.len() * 4)
        };
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;
        let d_norm = cache.get_or_upload(norm_bytes)?;
        let d_down = cache.get_or_upload(down_w.0)?;
        let d_up = cache.get_or_upload(up_w.0)?;
        let res_bytes = hc_dim * 4;
        let work_bytes = (2 * hc_dim + rows_d + dim + n_hc) * 4;
        let (d_res, d_work) = cache.ensure_scratch(res_bytes, work_bytes)?;
        let inj_ptr = match inj_out {
            Some(s) => s.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        let rc = unsafe {
            airtier_cuda_qwen4_hc_mix_dev(
                d_norm,
                d_down,
                ty_down,
                d_up,
                ty_up,
                d_res,
                d_work,
                res_hc.as_ptr(),
                mixed_out.as_mut_ptr(),
                inj_ptr,
                dim as i32,
                n_hc as i32,
                lr as i32,
                if has_inj { 1 } else { 0 },
                eps,
            )
        };
        if rc == 0 {
            Some(Ok(()))
        } else {
            eprintln!("[airtier:CUDA] airtier_cuda_qwen4_hc_mix_dev failed (rc={rc}), falling back");
            None
        }
    }

    /// Launch shared expert + pre-pinned routed experts asynchronously on the CUDA stream.
    /// Pair with `try_qwen4_moe_pinned_sync` after overlapping pure-CPU work.
    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_moe_pinned_launch(
        &self,
        shared: Option<(&[u8], GgmlType, &[u8], GgmlType, &[u8], GgmlType, usize)>,
        experts: &[(&[u8], &[u8], &[u8])],
        ty_g: GgmlType,
        ty_u: GgmlType,
        ty_d: GgmlType,
        dim: usize,
        exp_ffn: usize,
        cur: &[f32],
    ) -> bool {
        if self.trunk_cpu.load(Ordering::Relaxed) || experts.len() > 16 {
            return false;
        }
        let Some(ty_gc) = ggml_to_cuda_ty(ty_g) else { return false; };
        let Some(ty_uc) = ggml_to_cuda_ty(ty_u) else { return false; };
        let Some(ty_dc) = ggml_to_cuda_ty(ty_d) else { return false; };
        let Ok(_stream_guard) = GLOBAL_STREAM_LOCK.lock() else { return false; };
        let Ok(mut cache) = self.cache.lock() else { return false; };

        let (d_sg, ty_sg, d_su, ty_su, d_sd, ty_sd, sh_ffn, copy_sh) = match shared {
            Some((sg, sgt, su, sut, sd, sdt, sf)) => {
                let Some(sgc) = ggml_to_cuda_ty(sgt) else { return false; };
                let Some(suc) = ggml_to_cuda_ty(sut) else { return false; };
                let Some(sdc) = ggml_to_cuda_ty(sdt) else { return false; };
                let Some(p_sg) = cache.get_or_upload(sg) else { return false; };
                let Some(p_su) = cache.get_or_upload(su) else { return false; };
                let Some(p_sd) = cache.get_or_upload(sd) else { return false; };
                (p_sg as *const c_void, sgc, p_su as *const c_void, suc, p_sd as *const c_void, sdc, sf, 1i32)
            }
            None => (std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0i32),
        };

        let mut g_ptrs = [std::ptr::null::<c_void>(); 16];
        let mut u_ptrs = [std::ptr::null::<c_void>(); 16];
        let mut d_ptrs = [std::ptr::null::<c_void>(); 16];
        for (i, &(gb, ub, db)) in experts.iter().enumerate() {
            let Some((pg, _)) = cache.weights.get(&(gb.as_ptr() as usize)) else { return false; };
            let Some((pu, _)) = cache.weights.get(&(ub.as_ptr() as usize)) else { return false; };
            let Some((pd, _)) = cache.weights.get(&(db.as_ptr() as usize)) else { return false; };
            g_ptrs[i] = pg.0 as *const c_void;
            u_ptrs[i] = pu.0 as *const c_void;
            d_ptrs[i] = pd.0 as *const c_void;
        }
        let max_ffn = sh_ffn.max(exp_ffn);
        let x_bytes = dim * 4;
        let work_bytes = (2 * max_ffn + if sh_ffn > 0 { dim } else { 0 } + experts.len() * (dim + exp_ffn)) * 4;
        let Some((d_x, d_work)) = cache.ensure_scratch(x_bytes, work_bytes) else { return false; };
        let copy_gpu = if experts.is_empty() { 0i32 } else { 1i32 };
        let rc = unsafe {
            airtier_cuda_qwen4_moe_pinned_launch(
                d_sg, ty_sg, d_su, ty_su, d_sd, ty_sd, sh_ffn as i32,
                g_ptrs.as_ptr(), u_ptrs.as_ptr(), d_ptrs.as_ptr(),
                ty_gc, ty_uc, ty_dc,
                experts.len() as i32, dim as i32, exp_ffn as i32,
                d_x, d_work, cur.as_ptr(), copy_sh, copy_gpu,
            )
        };
        rc == 0
    }

    pub fn try_qwen4_moe_pinned_sync(
        &self,
        n_gpu: usize,
        dim: usize,
        sh_out: Option<&mut [f32]>,
        gpu_outs: &mut [f32],
    ) -> bool {
        let Ok(_stream_guard) = GLOBAL_STREAM_LOCK.lock() else { return false; };
        let h_sh_ptr = sh_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let h_gpu_ptr = if n_gpu == 0 { std::ptr::null_mut() } else { gpu_outs.as_mut_ptr() };
        let rc = unsafe { airtier_cuda_qwen4_moe_pinned_sync(n_gpu as i32, dim as i32, h_sh_ptr, h_gpu_ptr) };
        rc == 0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_moe_pinned(
        &self,
        shared: Option<(&[u8], GgmlType, &[u8], GgmlType, &[u8], GgmlType, usize, &mut [f32])>,
        experts: &[(&[u8], &[u8], &[u8])],
        ty_g: GgmlType,
        ty_u: GgmlType,
        ty_d: GgmlType,
        dim: usize,
        exp_ffn: usize,
        cur: &[f32],
        gpu_outs: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) || experts.len() > 16 {
            return None;
        }
        let ty_gc = ggml_to_cuda_ty(ty_g)?;
        let ty_uc = ggml_to_cuda_ty(ty_u)?;
        let ty_dc = ggml_to_cuda_ty(ty_d)?;
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;

        let (d_sg, ty_sg, d_su, ty_su, d_sd, ty_sd, sh_ffn, h_sh_ptr) = match shared {
            Some((sg, sgt, su, sut, sd, sdt, sf, sh_out)) => {
                let sgc = ggml_to_cuda_ty(sgt)?;
                let suc = ggml_to_cuda_ty(sut)?;
                let sdc = ggml_to_cuda_ty(sdt)?;
                let p_sg = cache.get_or_upload(sg)?;
                let p_su = cache.get_or_upload(su)?;
                let p_sd = cache.get_or_upload(sd)?;
                (p_sg as *const c_void, sgc, p_su as *const c_void, suc, p_sd as *const c_void, sdc, sf, sh_out.as_mut_ptr())
            }
            None => (std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0, 0, std::ptr::null_mut()),
        };

        let mut g_ptrs = [std::ptr::null::<c_void>(); 16];
        let mut u_ptrs = [std::ptr::null::<c_void>(); 16];
        let mut d_ptrs = [std::ptr::null::<c_void>(); 16];
        for (i, &(gb, ub, db)) in experts.iter().enumerate() {
            // Experts are strictly pre-pinned; never trigger uploads/evictions here.
            let (pg, _) = cache.weights.get(&(gb.as_ptr() as usize))?;
            let (pu, _) = cache.weights.get(&(ub.as_ptr() as usize))?;
            let (pd, _) = cache.weights.get(&(db.as_ptr() as usize))?;
            g_ptrs[i] = pg.0 as *const c_void;
            u_ptrs[i] = pu.0 as *const c_void;
            d_ptrs[i] = pd.0 as *const c_void;
        }
        let max_ffn = sh_ffn.max(exp_ffn);
        let x_bytes = dim * 4;
        let work_bytes = (2 * max_ffn + if sh_ffn > 0 { dim } else { 0 } + experts.len() * (dim + exp_ffn)) * 4;
        let (d_x, d_work) = cache.ensure_scratch(x_bytes, work_bytes)?;
        let h_gpu_ptr = if experts.is_empty() { std::ptr::null_mut() } else { gpu_outs.as_mut_ptr() };
        let rc = unsafe {
            airtier_cuda_qwen4_moe_pinned_dev(
                d_sg, ty_sg, d_su, ty_su, d_sd, ty_sd, sh_ffn as i32,
                g_ptrs.as_ptr(), u_ptrs.as_ptr(), d_ptrs.as_ptr(),
                ty_gc, ty_uc, ty_dc,
                experts.len() as i32, dim as i32, exp_ffn as i32,
                d_x, d_work, cur.as_ptr(), h_sh_ptr, h_gpu_ptr,
            )
        };
        if rc == 0 {
            Some(Ok(()))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_gdn_step(
        &self,
        qkvz_w: (&[u8], GgmlType),
        ba_w: (&[u8], GgmlType),
        out_w: (&[u8], GgmlType),
        conv_w: &[f32],
        ssm_a: &[f32],
        ssm_dt: &[f32],
        ssm_norm: &[f32],
        ssm_state: &mut [f32],
        conv_state: &mut [f32],
        cur: &[f32],
        out: &mut [f32],
        dim: usize,
        n_k: usize,
        n_v: usize,
        head_k: usize,
        conv_k: usize,
        eps: f32,
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) || head_k != 128 {
            return None;
        }
        let ty_qkvz = ggml_to_cuda_ty(qkvz_w.1)?;
        let ty_ba = ggml_to_cuda_ty(ba_w.1)?;
        let ty_out = ggml_to_cuda_ty(out_w.1)?;
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;

        let d_qkvz_w = cache.get_or_upload(qkvz_w.0)?;
        let d_ba_w = cache.get_or_upload(ba_w.0)?;
        let d_out_w = cache.get_or_upload(out_w.0)?;
        let conv_w_b = unsafe { std::slice::from_raw_parts(conv_w.as_ptr() as *const u8, conv_w.len() * 4) };
        let ssm_a_b = unsafe { std::slice::from_raw_parts(ssm_a.as_ptr() as *const u8, ssm_a.len() * 4) };
        let ssm_dt_b = unsafe { std::slice::from_raw_parts(ssm_dt.as_ptr() as *const u8, ssm_dt.len() * 4) };
        let ssm_norm_b = unsafe { std::slice::from_raw_parts(ssm_norm.as_ptr() as *const u8, ssm_norm.len() * 4) };
        let d_conv_w = cache.get_or_upload_gdp(conv_w_b)?;
        let d_ssm_a = cache.get_or_upload_gdp(ssm_a_b)?;
        let d_ssm_dt = cache.get_or_upload_gdp(ssm_dt_b)?;
        let d_ssm_norm = cache.get_or_upload_gdp(ssm_norm_b)?;
        let d_ssm_state = cache.gdp_state_device(ssm_state)?;
        let d_conv_state = cache.gdp_state_device(conv_state)?;

        let key_dim = head_k * n_k;
        let value_dim = head_k * n_v;
        let conv_ch = key_dim * 2 + value_dim;
        let x_bytes = dim * 4;
        let work_bytes = ((conv_ch + value_dim) + 2 * n_v + conv_ch + value_dim + dim) * 4;
        let (d_x, d_work) = cache.ensure_scratch(x_bytes, work_bytes)?;
        let rc = unsafe {
            airtier_cuda_qwen4_gdn_step_dev(
                d_qkvz_w, ty_qkvz,
                d_ba_w, ty_ba,
                d_out_w, ty_out,
                d_conv_w, d_ssm_a, d_ssm_dt, d_ssm_norm,
                d_ssm_state, d_conv_state,
                d_x, d_work, cur.as_ptr(), out.as_mut_ptr(),
                dim as i32, n_k as i32, n_v as i32, head_k as i32, conv_k as i32, eps,
            )
        };
        if rc == 0 {
            cache.gdp_mark_dirty(ssm_state);
            cache.gdp_mark_dirty(conv_state);
            Some(Ok(()))
        } else {
            None
        }
    }

    /// Fused single-sync recurrent layer:
    /// HC-attn mix -> GDN step -> device hc_combine -> HC-ffn mix.
    pub fn try_qwen4_recurrent_layer(
        &self,
        call: &mut crate::Qwen4RecurrentLayer<'_>,
        res_hc: &mut [f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        let res_copy = res_hc.to_vec();
        self.try_qwen4_recurrent_layer_devres(
            call,
            Some(&res_copy),
            None,
            Some(res_hc),
            cur_out,
            inj_out,
            logits_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_recurrent_layer_devres(
        &self,
        call: &mut crate::Qwen4RecurrentLayer<'_>,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        res_out: Option<&mut [f32]>,
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) || call.head_k != 128 {
            return None;
        }
        let ty_a_down = ggml_to_cuda_ty(call.hc_attn_down.1)?;
        let ty_a_up = ggml_to_cuda_ty(call.hc_attn_up.1)?;
        let ty_qkvz = ggml_to_cuda_ty(call.qkvz_w.1)?;
        let ty_ba = ggml_to_cuda_ty(call.ba_w.1)?;
        let ty_out = ggml_to_cuda_ty(call.out_w.1)?;
        let ty_f_down = ggml_to_cuda_ty(call.hc_ffn_down.1)?;
        let ty_f_up = ggml_to_cuda_ty(call.hc_ffn_up.1)?;
        let ty_gate = ggml_to_cuda_ty(call.gate_inp.1)?;
        let dim = call.dim;
        let n_hc = call.n_hc;
        let lr = call.lr;
        let n_k = call.n_k;
        let n_v = call.n_v;
        let head_k = call.head_k;
        let conv_k = call.conv_k;
        let eps = call.eps;
        let hc_dim = dim * n_hc;
        if res_in.is_some_and(|r| r.len() != hc_dim)
            || cur_out.len() != dim
            || inj_out.len() != n_hc
            || logits_out.len() != call.n_exp
        {
            return Some(Err(BackendError::ShapeMismatch {
                expected: hc_dim,
                got: res_in.map_or(0, |r| r.len()),
            }));
        }
        if call.hc_attn_norm.len() != hc_dim || call.hc_ffn_norm.len() != hc_dim {
            return Some(Err(BackendError::ShapeMismatch {
                expected: hc_dim,
                got: call.hc_attn_norm.len(),
            }));
        }
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;
        let d_hc_a_norm = cache.get_or_upload(f32_as_bytes(call.hc_attn_norm))?;
        let d_hc_a_down = cache.get_or_upload(call.hc_attn_down.0)?;
        let d_hc_a_up = cache.get_or_upload(call.hc_attn_up.0)?;
        let d_qkvz_w = cache.get_or_upload(call.qkvz_w.0)?;
        let d_ba_w = cache.get_or_upload(call.ba_w.0)?;
        let d_out_w = cache.get_or_upload(call.out_w.0)?;
        let d_conv_w = cache.get_or_upload_gdp(f32_as_bytes(call.conv_w))?;
        let d_ssm_a = cache.get_or_upload_gdp(f32_as_bytes(call.ssm_a))?;
        let d_ssm_dt = cache.get_or_upload_gdp(f32_as_bytes(call.ssm_dt))?;
        let d_ssm_norm = cache.get_or_upload_gdp(f32_as_bytes(call.ssm_norm))?;
        let d_hc_f_norm = cache.get_or_upload(f32_as_bytes(call.hc_ffn_norm))?;
        let d_hc_f_down = cache.get_or_upload(call.hc_ffn_down.0)?;
        let d_hc_f_up = cache.get_or_upload(call.hc_ffn_up.0)?;
        let d_gate_w = cache.get_or_upload(call.gate_inp.0)?;
        let d_ssm_state = cache.gdp_state_device(call.ssm_state)?;
        let d_conv_state = cache.gdp_state_device(call.conv_state)?;
        let key_dim = head_k * n_k;
        let value_dim = head_k * n_v;
        let conv_ch = 2 * key_dim + value_dim;
        let qkvz_rows = conv_ch + value_dim;
        let rows_d = lr + n_hc;
        let work_floats = 3 * hc_dim
            + rows_d
            + dim
            + 2 * n_hc
            + qkvz_rows
            + 2 * n_v
            + conv_ch
            + value_dim
            + dim
            + call.n_exp;
        let (_d_x, d_work) = cache.ensure_scratch(dim * 4, work_floats * 4)?;
        let d_res_buf = cache.ensure_qwen4_res(hc_dim * 4)?;
        let res_in_ptr = res_in.map_or(std::ptr::null(), |s| s.as_ptr());
        let res_out_ptr = res_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let (ps_ptr, pi_ptr) = match prev_combine {
            Some((s, i)) => (s.as_ptr(), i.as_ptr()),
            None => (std::ptr::null(), std::ptr::null()),
        };
        let use_graph = {
            static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *G.get_or_init(|| std::env::var("AIRTIER_Q4_GRAPH").as_deref() != Ok("0"))
        };
        let gkey = (d_res_buf as usize, d_work as usize, d_hc_a_norm as usize);
        let mut graph_ptr: *mut c_void = if use_graph {
            cache.qwen4_rec_graphs.get(&gkey).map_or(std::ptr::null_mut(), |p| p.0)
        } else {
            std::ptr::null_mut()
        };
        let rc = unsafe {
            if use_graph {
                airtier_cuda_qwen4_recurrent_layer_graph_dev(
                    d_hc_a_norm, d_hc_a_down, ty_a_down, d_hc_a_up, ty_a_up,
                    d_qkvz_w, ty_qkvz, d_ba_w, ty_ba, d_out_w, ty_out,
                    d_conv_w, d_ssm_a, d_ssm_dt, d_ssm_norm, d_ssm_state, d_conv_state,
                    d_hc_f_norm, d_hc_f_down, ty_f_down, d_hc_f_up, ty_f_up,
                    d_gate_w, ty_gate, call.n_exp as i32,
                    d_work, res_in_ptr, res_out_ptr,
                    cur_out.as_mut_ptr(), inj_out.as_mut_ptr(), logits_out.as_mut_ptr(),
                    dim as i32, n_hc as i32, lr as i32, n_k as i32, n_v as i32,
                    head_k as i32, conv_k as i32, eps,
                    ps_ptr, pi_ptr, d_res_buf,
                    &mut graph_ptr,
                )
            } else {
                airtier_cuda_qwen4_recurrent_layer_dev(
                    d_hc_a_norm, d_hc_a_down, ty_a_down, d_hc_a_up, ty_a_up,
                    d_qkvz_w, ty_qkvz, d_ba_w, ty_ba, d_out_w, ty_out,
                    d_conv_w, d_ssm_a, d_ssm_dt, d_ssm_norm, d_ssm_state, d_conv_state,
                    d_hc_f_norm, d_hc_f_down, ty_f_down, d_hc_f_up, ty_f_up,
                    d_gate_w, ty_gate, call.n_exp as i32,
                    d_work, res_in_ptr, res_out_ptr,
                    cur_out.as_mut_ptr(), inj_out.as_mut_ptr(), logits_out.as_mut_ptr(),
                    dim as i32, n_hc as i32, lr as i32, n_k as i32, n_v as i32,
                    head_k as i32, conv_k as i32, eps,
                    ps_ptr, pi_ptr, d_res_buf,
                )
            }
        };
        if use_graph && !graph_ptr.is_null() {
            cache.qwen4_rec_graphs.entry(gkey).or_insert(DevPtr(graph_ptr));
        }
        if rc == 0 {
            cache.gdp_mark_dirty(&*call.ssm_state);
            cache.gdp_mark_dirty(&*call.conv_state);
            Some(Ok(()))
        } else {
            eprintln!(
                "[airtier:CUDA] airtier_cuda_qwen4_recurrent_layer_dev failed (rc={rc}), falling back"
            );
            None
        }
    }

    /// Fused single-sync full-attention layer:
    /// HC-attn mix -> QKV (+indexer key) -> norm/RoPE -> GPU decode attention ->
    /// O proj -> device hc_combine -> HC-ffn mix -> MoE router logits.
    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_full_attn_layer(
        &self,
        call: &mut crate::Qwen4FullAttnLayer<'_>,
        res_hc: &mut [f32],
        k_hist: &[f32],
        v_hist: &[f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        idxk_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        let res_copy = res_hc.to_vec();
        self.try_qwen4_full_attn_layer_devres(
            call,
            Some(&res_copy),
            None,
            Some(res_hc),
            k_hist,
            v_hist,
            cur_out,
            inj_out,
            logits_out,
            k_out,
            v_out,
            idxk_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_full_attn_layer_devres(
        &self,
        call: &mut crate::Qwen4FullAttnLayer<'_>,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        res_out: Option<&mut [f32]>,
        k_hist: &[f32],
        v_hist: &[f32],
        cur_out: &mut [f32],
        inj_out: &mut [f32],
        logits_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        idxk_out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) {
            return None;
        }
        let dim = call.dim;
        let n_hc = call.n_hc;
        let lr = call.lr;
        let n_heads = call.n_heads;
        let n_kv_heads = call.n_kv_heads;
        let head_dim = call.head_dim;
        let hc_dim = dim * n_hc;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let n_prev = call.pos;
        if head_dim > 512
            || call.rope_dim > head_dim
            || n_prev >= call.kv_hist_cap
            || n_prev > i32::MAX as usize
        {
            return None;
        }
        if res_in.is_some_and(|r| r.len() != hc_dim)
            || cur_out.len() != dim
            || inj_out.len() != n_hc
            || logits_out.len() != call.n_exp
            || k_out.len() != kv_dim
            || v_out.len() != kv_dim
            || call.hc_attn_norm.len() != hc_dim
            || call.hc_ffn_norm.len() != hc_dim
            || call.attn_q_norm.len() < head_dim
            || call.attn_k_norm.len() < head_dim
            || k_hist.len() != n_prev * kv_dim
            || v_hist.len() != n_prev * kv_dim
        {
            return Some(Err(BackendError::ShapeMismatch {
                expected: hc_dim,
                got: res_in.map_or(0, |r| r.len()),
            }));
        }
        let compute_idxk = call.idx_k_proj.is_some() && call.idx_dim > 0;
        if compute_idxk && idxk_out.len() != call.idx_dim {
            return Some(Err(BackendError::ShapeMismatch {
                expected: call.idx_dim,
                got: idxk_out.len(),
            }));
        }
        let ty_a_down = ggml_to_cuda_ty(call.hc_attn_down.1)?;
        let ty_a_up = ggml_to_cuda_ty(call.hc_attn_up.1)?;
        let ty_f_down = ggml_to_cuda_ty(call.hc_ffn_down.1)?;
        let ty_f_up = ggml_to_cuda_ty(call.hc_ffn_up.1)?;
        let ty_q = ggml_to_cuda_ty(call.attn_q.1)?;
        let ty_k = ggml_to_cuda_ty(call.attn_k.1)?;
        let ty_v = ggml_to_cuda_ty(call.attn_v.1)?;
        let ty_o = ggml_to_cuda_ty(call.attn_o.1)?;
        let ty_gate = ggml_to_cuda_ty(call.gate_inp.1)?;
        let ty_idxk = if compute_idxk {
            ggml_to_cuda_ty(call.idx_k_proj.unwrap().1)?
        } else {
            0
        };
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;
        let d_hc_a_norm = cache.get_or_upload(f32_as_bytes(call.hc_attn_norm))?;
        let d_hc_a_down = cache.get_or_upload(call.hc_attn_down.0)?;
        let d_hc_a_up = cache.get_or_upload(call.hc_attn_up.0)?;
        let d_hc_f_norm = cache.get_or_upload(f32_as_bytes(call.hc_ffn_norm))?;
        let d_hc_f_down = cache.get_or_upload(call.hc_ffn_down.0)?;
        let d_hc_f_up = cache.get_or_upload(call.hc_ffn_up.0)?;
        let d_q_norm = cache.get_or_upload(
            &f32_as_bytes(call.attn_q_norm)[..head_dim * 4],
        )?;
        let d_k_norm = cache.get_or_upload(
            &f32_as_bytes(call.attn_k_norm)[..head_dim * 4],
        )?;
        let d_q_w = cache.get_or_upload(call.attn_q.0)?;
        let d_k_w = cache.get_or_upload(call.attn_k.0)?;
        let d_v_w = cache.get_or_upload(call.attn_v.0)?;
        let d_o_w = cache.get_or_upload(call.attn_o.0)?;
        let d_idxk_w = if let Some((w, _)) = call.idx_k_proj {
            if compute_idxk {
                cache.get_or_upload(w)?
            } else {
                std::ptr::null_mut()
            }
        } else {
            std::ptr::null_mut()
        };
        let d_gate_w = cache.get_or_upload(call.gate_inp.0)?;
        let rows_d = lr + n_hc;
        let idx_dim = call.idx_dim;
        let use_delta_kv = {
            static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *D.get_or_init(|| std::env::var("AIRTIER_Q4_DEV_KV").as_deref() != Ok("0"))
        };
        let kv_key = d_q_w as usize;
        // FP16 device KV buffer halves persistent VRAM usage (~80 MiB -> ~40 MiB on Qwen4-35B)
        // and halves KV read bandwidth during decode attention.
        let kv_bytes = 2 * call.kv_hist_cap * kv_dim * 2;
        let (d_kv_ptr, mut kv_cached_len, using_delta) = if use_delta_kv {
            if !cache.qwen4_kv_hist.contains_key(&kv_key)
                && cache.budget_bytes.saturating_sub(cache.used_bytes) >= kv_bytes + 32 * 1024 * 1024
            {
                let p = unsafe { airtier_cuda_alloc(kv_bytes) };
                if !p.is_null() {
                    cache.used_bytes += kv_bytes;
                    cache.qwen4_kv_hist.insert(kv_key, (DevPtr(p), kv_bytes, 0));
                }
            }
            if let Some(&(ptr, cap, len)) = cache.qwen4_kv_hist.get(&kv_key) {
                if cap >= kv_bytes {
                    (ptr.0, if call.pos == 0 { 0 } else { len }, true)
                } else {
                    (std::ptr::null_mut(), 0, false)
                }
            } else {
                (std::ptr::null_mut(), 0, false)
            }
        } else {
            (std::ptr::null_mut(), 0, false)
        };
        let work_floats = 3 * hc_dim
            + rows_d
            + dim
            + 2 * n_hc
            + 4 * q_dim
            + 2 * kv_dim
            + idx_dim
            + dim
            + call.n_exp
            + if using_delta { 0 } else { 2 * call.kv_hist_cap * kv_dim };
        let (_d_x, d_work) = cache.ensure_scratch(dim * 4, work_floats * 4)?;
        let d_res_buf = cache.ensure_qwen4_res(hc_dim * 4)?;
        let res_in_ptr = res_in.map_or(std::ptr::null(), |s| s.as_ptr());
        let res_out_ptr = res_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let (ps_ptr, pi_ptr) = match prev_combine {
            Some((s, i)) => (s.as_ptr(), i.as_ptr()),
            None => (std::ptr::null(), std::ptr::null()),
        };
        let idxk_ptr = if compute_idxk {
            idxk_out.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let rc = unsafe {
            airtier_cuda_qwen4_full_attn_layer_delta_dev(
                d_hc_a_norm,
                d_hc_a_down,
                ty_a_down,
                d_hc_a_up,
                ty_a_up,
                d_q_w,
                ty_q,
                d_k_w,
                ty_k,
                d_v_w,
                ty_v,
                d_o_w,
                ty_o,
                d_idxk_w,
                ty_idxk,
                if compute_idxk { 1 } else { 0 },
                d_q_norm,
                d_k_norm,
                d_hc_f_norm,
                d_hc_f_down,
                ty_f_down,
                d_hc_f_up,
                ty_f_up,
                d_gate_w,
                ty_gate,
                call.n_exp as i32,
                d_work,
                work_floats as i32,
                res_in_ptr,
                k_hist.as_ptr(),
                v_hist.as_ptr(),
                n_prev as i32,
                res_out_ptr,
                cur_out.as_mut_ptr(),
                inj_out.as_mut_ptr(),
                logits_out.as_mut_ptr(),
                k_out.as_mut_ptr(),
                v_out.as_mut_ptr(),
                idxk_ptr,
                dim as i32,
                n_hc as i32,
                lr as i32,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                call.rope_dim as i32,
                call.pos as i32,
                call.rope_theta,
                call.eps,
                call.kv_hist_cap as i32,
                idx_dim as i32,
                ps_ptr,
                pi_ptr,
                d_res_buf,
                d_kv_ptr,
                if using_delta { &mut kv_cached_len } else { std::ptr::null_mut() },
            )
        };
        if rc == 0 && using_delta {
            if let Some(entry) = cache.qwen4_kv_hist.get_mut(&kv_key) {
                entry.2 = kv_cached_len;
            }
        }
        if rc == 0 {
            Some(Ok(()))
        } else {
            eprintln!(
                "[airtier:CUDA] airtier_cuda_qwen4_full_attn_layer_dev failed (rc={rc}), falling back"
            );
            None
        }
    }

    /// Fused final HC head mix + LM head matvec (single host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_final_logits(
        &self,
        res_hc: &[f32],
        hc_norm: &[f32],
        hc_down: (&[u8], GgmlType),
        hc_up: (&[u8], GgmlType),
        lm_head: (&[u8], GgmlType),
        dim: usize,
        n_hc: usize,
        lr: usize,
        vocab: usize,
        eps: f32,
        logits: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        self.try_qwen4_final_logits_devres(
            Some(res_hc), None, hc_norm, hc_down, hc_up, lm_head, dim, n_hc, lr, vocab, eps, logits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_qwen4_final_logits_devres(
        &self,
        res_in: Option<&[f32]>,
        prev_combine: Option<(&[f32], &[f32])>,
        hc_norm: &[f32],
        hc_down: (&[u8], GgmlType),
        hc_up: (&[u8], GgmlType),
        lm_head: (&[u8], GgmlType),
        dim: usize,
        n_hc: usize,
        lr: usize,
        vocab: usize,
        eps: f32,
        logits: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) {
            return None;
        }
        let hc_dim = dim * n_hc;
        if hc_norm.len() != hc_dim || logits.len() != vocab {
            return Some(Err(BackendError::ShapeMismatch {
                expected: hc_dim,
                got: hc_norm.len(),
            }));
        }
        if let Some(r) = res_in {
            if r.len() != hc_dim {
                return Some(Err(BackendError::ShapeMismatch {
                    expected: hc_dim,
                    got: r.len(),
                }));
            }
        }
        let ty_down = ggml_to_cuda_ty(hc_down.1)?;
        let ty_up = ggml_to_cuda_ty(hc_up.1)?;
        let ty_lm = ggml_to_cuda_ty(lm_head.1)?;
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;
        let d_norm = cache.get_or_upload(f32_as_bytes(hc_norm))?;
        let d_down = cache.get_or_upload(hc_down.0)?;
        let d_up = cache.get_or_upload(hc_up.0)?;
        let d_lm = cache.get_or_upload(lm_head.0)?;
        let work_floats = 3 * hc_dim + lr + dim + vocab;
        let (_d_x, d_work) = cache.ensure_scratch(dim * 4, work_floats * 4)?;
        let d_res_buf = cache.ensure_qwen4_res(hc_dim * 4)?;
        let res_in_ptr = res_in.map_or(std::ptr::null(), |s| s.as_ptr());
        let (ps_ptr, pi_ptr) = match prev_combine {
            Some((s, i)) => (s.as_ptr(), i.as_ptr()),
            None => (std::ptr::null(), std::ptr::null()),
        };
        let rc = unsafe {
            airtier_cuda_qwen4_final_logits_dev(
                d_norm,
                d_down,
                ty_down,
                d_up,
                ty_up,
                d_lm,
                ty_lm,
                d_work,
                work_floats as i32,
                res_in_ptr,
                logits.as_mut_ptr(),
                dim as i32,
                n_hc as i32,
                lr as i32,
                vocab as i32,
                eps,
                ps_ptr,
                pi_ptr,
                d_res_buf,
            )
        };
        if rc == 0 {
            Some(Ok(()))
        } else {
            eprintln!(
                "[airtier:CUDA] airtier_cuda_qwen4_final_logits_dev failed (rc={rc}), falling back"
            );
            None
        }
    }

    pub fn qwen4_download_devres(&self, res_hc: &mut [f32]) -> bool {
        let Ok(_stream_guard) = GLOBAL_STREAM_LOCK.lock() else {
            return false;
        };
        let Ok(cache) = self.cache.lock() else {
            return false;
        };
        let Some((d_res, cap)) = cache.d_qwen4_res else {
            return false;
        };
        if cap < res_hc.len() * 4 {
            return false;
        }
        unsafe { airtier_cuda_qwen4_get_res(d_res.0, res_hc.as_mut_ptr(), res_hc.len() as i32) == 0 }
    }

    /// Returns true if `weight` is already resident in VRAM (never uploads or evicts).
    pub fn has_resident(&self, weight: &[u8]) -> bool {
        if let Ok(cache) = self.cache.lock() {
            return cache.weights.contains_key(&(weight.as_ptr() as usize));
        }
        false
    }

    /// Free VRAM budget remaining in bytes inside `self.cache`.
    pub fn remaining_vram_bytes(&self) -> usize {
        if let Ok(cache) = self.cache.lock() {
            return cache.budget_bytes.saturating_sub(cache.used_bytes);
        }
        0
    }

    /// Execute shared expert + ALL VRAM-resident routed experts in a single H2D/D2H/sync batch.
    #[allow(clippy::too_many_arguments)]
    pub fn try_moe_shared_and_experts(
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
        let valid_cols = |ty: GgmlType, cols: usize| -> bool {
            !(matches!(ty, GgmlType::Q8_0 | GgmlType::MXFP4) && cols % 32 != 0)
                && !(matches!(
                    ty,
                    GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ1S | GgmlType::IQ2S
                ) && cols % 256 != 0)
        };
        let n_exp = experts.len();
        let (ty_up_c, ty_dn_c) = if n_exp > 0 {
            if !valid_cols(ty_up, latent_dim) || !valid_cols(ty_dn, exp_ffn) {
                return None;
            }
            (ggml_to_cuda_ty(ty_up)?, ggml_to_cuda_ty(ty_dn)?)
        } else {
            (0, 0)
        };

        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;

        let (d_sh_up, ty_su, d_sh_dn, ty_sd, sh_len, dim, h_sh_in, h_sh_out) =
            if let Some((su, sut, sd, sdt, sl, sin, sout)) = shared {
                let d_dim = sin.len();
                if !valid_cols(sut, d_dim) || !valid_cols(sdt, sl) {
                    return None;
                }
                let sut_c = ggml_to_cuda_ty(sut)?;
                let sdt_c = ggml_to_cuda_ty(sdt)?;
                let p_su = cache.get_or_upload(su)?;
                let p_sd = cache.get_or_upload(sd)?;
                (p_su, sut_c, p_sd, sdt_c, sl, d_dim, sin.as_ptr(), sout.as_mut_ptr())
            } else {
                (std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0, 0, std::ptr::null(), std::ptr::null_mut())
            };

        let mut d_up_ptrs: Vec<*const c_void> = Vec::with_capacity(n_exp);
        let mut d_dn_ptrs: Vec<*const c_void> = Vec::with_capacity(n_exp);
        for &(u_s, d_s) in experts {
            let (du, ulen) = cache.weights.get(&(u_s.as_ptr() as usize))?;
            if *ulen != u_s.len() {
                return None;
            }
            let (dd, dlen) = cache.weights.get(&(d_s.as_ptr() as usize))?;
            if *dlen != d_s.len() {
                return None;
            }
            d_up_ptrs.push(du.0);
            d_dn_ptrs.push(dd.0);
        }

        let in_bytes = ((if sh_len > 0 { dim } else { 0 }) + (if n_exp > 0 { latent_dim } else { 0 })) * 4;
        let out_bytes = ((if sh_len > 0 { dim } else { 0 }) + (if n_exp > 0 { n_exp * latent_dim } else { 0 })) * 4;
        let act_bytes = sh_len.max(exp_ffn).max(1) * 4;
        let (d_x, d_out) = cache.ensure_scratch(in_bytes, out_bytes)?;
        let act_ok = cache.d_act.as_ref().is_some_and(|(_, cap)| *cap >= act_bytes);
        if !act_ok {
            if let Some((old, _)) = cache.d_act.take() {
                unsafe { airtier_cuda_free(old.0) };
            }
            let ptr = unsafe { airtier_cuda_alloc(act_bytes) };
            if ptr.is_null() {
                return None;
            }
            cache.d_act = Some((DevPtr(ptr), act_bytes));
        }
        let d_act = cache.d_act.as_ref()?.0.0;

        let rc = unsafe {
            airtier_cuda_moe_shared_and_experts(
                d_sh_up,
                ty_su,
                d_sh_dn,
                ty_sd,
                sh_len as i32,
                dim as i32,
                h_sh_in,
                h_sh_out,
                n_exp as i32,
                d_up_ptrs.as_ptr(),
                ty_up_c,
                d_dn_ptrs.as_ptr(),
                ty_dn_c,
                exp_ffn as i32,
                latent_dim as i32,
                latent_in.as_ptr(),
                gpu_eo_out.as_mut_ptr(),
                d_x as *mut f32,
                d_out as *mut f32,
                d_act as *mut f32,
            )
        };
        if rc == 0 {
            Some(Ok(()))
        } else {
            Some(Err(BackendError::CudaUnavailable))
        }
    }

    /// Batched multi-X projections sharing `xs` (`nb <= 8`): packs all `xs` in one H2D,
    /// launches each op reading its weight matrix ONCE from VRAM, and copies all outputs in one D2H.
    /// Each op's flat output slice has length `nb * rows` (`[b * rows + r]`).
    pub fn matvec_batch_same_xs(
        &self,
        xs: &[&[f32]],
        ops: &mut [(&[u8], GgmlType, usize, &mut [f32])],
    ) -> Result<(), BackendError> {
        let nb = xs.len();
        if nb == 0 || ops.is_empty() {
            return Ok(());
        }
        if self.trunk_cpu.load(Ordering::Relaxed) {
            for (weight, ty, rows, out) in ops.iter_mut() {
                for (b, x) in xs.iter().enumerate() {
                    let dst = &mut out[b * *rows..(b + 1) * *rows];
                    self.fallback.matvec(weight, *ty, *rows, x.len(), x, dst)?;
                }
            }
            return Ok(());
        }
        if nb == 1 {
            return self.matvec_batch_same_x(xs[0], ops);
        }
        if nb > 16 {
            let mut off = 0;
            while off < nb {
                let end = (off + 16).min(nb);
                let chunk_nb = end - off;
                let mut sub_outs: Vec<Vec<f32>> = ops.iter().map(|(_, _, r, _)| vec![0.0f32; chunk_nb * *r]).collect();
                let mut sub_ops: Vec<(&[u8], GgmlType, usize, &mut [f32])> = ops
                    .iter()
                    .zip(sub_outs.iter_mut())
                    .map(|((w, ty, r, _), o)| (*w, *ty, *r, o.as_mut_slice()))
                    .collect();
                self.matvec_batch_same_xs(&xs[off..end], &mut sub_ops)?;
                for ((_, _, r, dst), src) in ops.iter_mut().zip(sub_outs.iter()) {
                    dst[off * *r..end * *r].copy_from_slice(src);
                }
                off = end;
            }
            return Ok(());
        }
        let cols = xs[0].len();
        let mut total_rows = 0usize;
        let mut all_cuda = true;
        for (weight, ty, rows, out) in ops.iter() {
            if out.len() != nb * *rows {
                return Err(BackendError::ShapeMismatch {
                    expected: nb * *rows,
                    got: out.len(),
                });
            }
            let _ = crate::validated_row_bytes(*ty, *rows, cols, weight, xs[0], &out[..*rows])?;
            let ok = ggml_to_cuda_ty(*ty).is_some()
                && (!matches!(*ty, GgmlType::Q8_0 | GgmlType::MXFP4) || cols % 32 == 0)
                && (*ty != GgmlType::Q2_0 || cols % 64 == 0)
                && (!matches!(
                    *ty,
                    GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S | GgmlType::IQ4XS
                ) || cols % 256 == 0);
            if !ok {
                all_cuda = false;
            }
            total_rows += *rows;
        }
        if all_cuda {
            if let Ok(_stream_guard) = GLOBAL_STREAM_LOCK.lock() {
                if let Ok(mut cache) = self.cache.lock() {
                    let mut d_ws: Vec<(*mut c_void, i32, usize)> = Vec::with_capacity(ops.len());
                    let mut ready = true;
                    for (weight, ty, rows, _) in ops.iter() {
                        let Some(ty_code) = ggml_to_cuda_ty(*ty) else {
                            ready = false;
                            break;
                        };
                        let Some(d_w) = cache.get_or_upload(weight) else {
                            ready = false;
                            break;
                        };
                        d_ws.push((d_w, ty_code, *rows));
                    }
                    if ready {
                        let in_bytes = nb * cols * 4;
                        let out_bytes = nb * total_rows * 4;
                        if let Some((d_xs, d_outs)) = cache.ensure_scratch(in_bytes, out_bytes) {
                            let mut xs_flat = vec![0.0f32; nb * cols];
                            if cols % 4 == 0 {
                                // AoS-4 interleave `[cols/4, nb, 4]` so all `nb` tokens share 1 cache line!
                                let c4_end = cols / 4;
                                for c4 in 0..c4_end {
                                    let base = c4 * 4;
                                    for m in 0..nb {
                                        let dst = (c4 * nb + m) * 4;
                                        xs_flat[dst..dst + 4].copy_from_slice(&xs[m][base..base + 4]);
                                    }
                                }
                            } else {
                                for m in 0..nb {
                                    xs_flat[m * cols..(m + 1) * cols].copy_from_slice(xs[m]);
                                }
                            }
                            if unsafe { airtier_cuda_h2d_async(d_xs, xs_flat.as_ptr(), in_bytes) } == 0 {
                                let mut out_off_bytes = 0usize;
                                let mut launch_ok = true;
                                for &(d_w, ty_code, rows) in &d_ws {
                                    let d_dst = unsafe { (d_outs as *mut u8).add(out_off_bytes) as *mut c_void };
                                    if unsafe {
                                        airtier_cuda_matvec_multi_x_dev_no_host(
                                            d_w, ty_code, d_xs, d_dst, rows as i32, cols as i32, nb as i32,
                                        )
                                    } != 0
                                    {
                                        launch_ok = false;
                                        break;
                                    }
                                    out_off_bytes += nb * rows * 4;
                                }
                                if launch_ok {
                                    let mut packed = vec![0.0f32; nb * total_rows];
                                    if unsafe { airtier_cuda_d2h_sync(d_outs, packed.as_mut_ptr(), out_bytes) } == 0 {
                                        let mut cursor = 0usize;
                                        for (_, _, rows, out) in ops.iter_mut() {
                                            let seg = nb * *rows;
                                            out.copy_from_slice(&packed[cursor..cursor + seg]);
                                            cursor += seg;
                                        }
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fallback: use parallel `CpuBackend::matvec` (for unsupported types like `IQ2_M`)
        // or weight-reusing `matvec_multi_x_serial` for IQ2_*/IQ1_S.
        let cpu = CpuBackend::new();
        for (weight, ty, rows, out) in ops.iter_mut() {
            if matches!(*ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S) {
                let mut tmp_outs: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; *rows]).collect();
                let mut out_refs: Vec<&mut [f32]> = tmp_outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                crate::matvec_multi_x_serial(weight, *ty, *rows, cols, xs, &mut out_refs)?;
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

    /// Batched shared expert `[nb]` + deduplicated VRAM-pinned routed experts in ONE sync!
    #[allow(clippy::too_many_arguments)]
    pub fn try_moe_batch_gpu(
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
        let valid_cols = |ty: GgmlType, cols: usize| -> bool {
            !(matches!(ty, GgmlType::Q8_0 | GgmlType::MXFP4) && cols % 32 != 0)
                && !(matches!(
                    ty,
                    GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
                ) && cols % 256 != 0)
        };
        let n_exp = experts.len();
        let (ty_up_c, ty_dn_c) = if n_exp > 0 {
            if !valid_cols(ty_up, latent_dim) || !valid_cols(ty_dn, exp_ffn) {
                return None;
            }
            (ggml_to_cuda_ty(ty_up)?, ggml_to_cuda_ty(ty_dn)?)
        } else {
            (0, 0)
        };
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;

        let (d_sh_up, ty_su, d_sh_dn, ty_sd, sh_len, dim, nb, h_sh_in, h_sh_out) =
            if let Some((su, sut, sd, sdt, sl, nb_v, sin, sout)) = shared {
                let d_dim = sin.len() / nb_v.max(1);
                if nb_v > 16 || !valid_cols(sut, d_dim) || !valid_cols(sdt, sl) {
                    return None;
                }
                let sut_c = ggml_to_cuda_ty(sut)?;
                let sdt_c = ggml_to_cuda_ty(sdt)?;
                let p_su = cache.get_or_upload(su)?;
                let p_sd = cache.get_or_upload(sd)?;
                (p_su, sut_c, p_sd, sdt_c, sl, d_dim, nb_v, sin.as_ptr(), sout.as_mut_ptr())
            } else {
                (std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, 0, 0, 0, std::ptr::null(), std::ptr::null_mut())
            };

        let mut d_up_ptrs: Vec<*const c_void> = Vec::with_capacity(n_exp);
        let mut d_dn_ptrs: Vec<*const c_void> = Vec::with_capacity(n_exp);
        let mut counts: Vec<i32> = Vec::with_capacity(n_exp);
        let mut max_m = 1usize;
        for &(u_s, d_s, m) in experts {
            if m > 16 {
                return None;
            }
            max_m = max_m.max(m);
            let (du, ulen) = cache.weights.get(&(u_s.as_ptr() as usize))?;
            if *ulen != u_s.len() {
                return None;
            }
            let (dd, dlen) = cache.weights.get(&(d_s.as_ptr() as usize))?;
            if *dlen != d_s.len() {
                return None;
            }
            d_up_ptrs.push(du.0);
            d_dn_ptrs.push(dd.0);
            counts.push(m as i32);
        }

        let in_bytes = ((if sh_len > 0 { nb * dim } else { 0 }) + total_exp_x * latent_dim) * 4;
        let out_bytes = ((if sh_len > 0 { nb * dim } else { 0 }) + total_exp_x * latent_dim) * 4;
        let act_bytes = (nb * sh_len).max(max_m * exp_ffn).max(nb * dim).max(1) * 2 * 4;
        let (d_x, d_out) = cache.ensure_scratch(in_bytes, out_bytes)?;
        let act_ok = cache.d_act.as_ref().is_some_and(|(_, cap)| *cap >= act_bytes);
        if !act_ok {
            if let Some((old, _)) = cache.d_act.take() {
                unsafe { airtier_cuda_free(old.0) };
            }
            let ptr = unsafe { airtier_cuda_alloc(act_bytes) };
            if ptr.is_null() {
                return None;
            }
            cache.d_act = Some((DevPtr(ptr), act_bytes));
        }
        let d_act = cache.d_act.as_ref()?.0.0;

        let rc = unsafe {
            airtier_cuda_moe_batch_gpu(
                d_sh_up, ty_su, d_sh_dn, ty_sd, sh_len as i32, dim as i32, nb as i32, h_sh_in, h_sh_out,
                n_exp as i32, d_up_ptrs.as_ptr(), ty_up_c, d_dn_ptrs.as_ptr(), ty_dn_c, counts.as_ptr(),
                exp_ffn as i32, latent_dim as i32, exp_xs.as_ptr(), total_exp_x as i32, exp_outs.as_mut_ptr(),
                d_x as *mut f32, d_out as *mut f32, d_act as *mut f32,
            )
        };
        if rc == 0 {
            Some(Ok(()))
        } else {
            Some(Err(BackendError::CudaUnavailable))
        }
    }

    /// Try to execute `matvec` on GPU ONLY if `weight` is already cached in VRAM (never stalls on upload).
    pub fn try_matvec_cached(
        &self,
        weight: &[u8],
        weight_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Result<(), BackendError>> {
        let ty_code = ggml_to_cuda_ty(weight_type)?;
        if (matches!(weight_type, GgmlType::Q8_0 | GgmlType::MXFP4) && cols % 32 != 0)
            || (matches!(
                weight_type,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ1S | GgmlType::IQ2S | GgmlType::IQ4XS
            ) && cols % 256 != 0)
        {
            return None;
        }
        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let mut cache = self.cache.lock().ok()?;
        let (d_w, len) = cache.weights.get(&(weight.as_ptr() as usize))?;
        if *len != weight.len() {
            return None;
        }
        let d_w_ptr = d_w.0;
        let (d_x, d_out) = cache.ensure_scratch(cols * 4, rows * 4)?;
        if unsafe { airtier_cuda_h2d_async(d_x, x.as_ptr(), cols * 4) } != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }
        if unsafe { airtier_cuda_matvec_dev_no_host(d_w_ptr, ty_code, d_x, d_out, rows as i32, cols as i32) } != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }
        if unsafe { airtier_cuda_d2h_sync(d_out, out.as_mut_ptr(), rows * 4) } != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }
        Some(Ok(()))
    }

    /// Evict `weight` from the VRAM cache and reclaim its bytes. Returns true if it was resident.
    pub fn free_weight(&self, weight: &[u8]) -> bool {
        if let Ok(mut cache) = self.cache.lock() {
            let key = weight.as_ptr() as usize;
            if let Some((ptr, len)) = cache.weights.get(&key).map(|(p, l)| (p.0, *l)) {
                if len != weight.len() {
                    return false;
                }
                cache.weights.remove(&key);
                cache.release_device(ptr, len);
                cache.used_bytes = cache.used_bytes.saturating_sub(len);
                return true;
            }
        }
        false
    }

    /// Upload `weight` into VRAM if budget permits (returns true if now resident).
    pub fn cache_weight_if_fits(&self, weight: &[u8]) -> bool {
        if let Ok(mut cache) = self.cache.lock() {
            let key = weight.as_ptr() as usize;
            if cache.weights.contains_key(&key) {
                return true;
            }
            if cache.used_bytes + weight.len() <= cache.budget_bytes {
                return cache.get_or_upload(weight).is_some();
            }
        }
        false
    }

    pub fn free_vram_bytes() -> usize {
        unsafe { airtier_cuda_free_bytes() }
    }

    pub fn get_resident_tensor(
        &self,
        layer: &str,
        tensor_name: &str,
    ) -> Option<(u64, usize, GgmlType)> {
        let lc = self.layer_cache.lock().ok()?;
        let map = lc.get(layer)?;
        map.get(tensor_name).copied()
    }

    pub fn resident_layers(&self) -> Vec<String> {
        self.layer_cache.lock().map(|lc| lc.keys().cloned().collect()).unwrap_or_default()
    }

    /// Fused device-resident layer forward. All activations stay on device except H2D of `x`
    /// and `attn_out` and D2H of the result. Returns `Some(Ok(()))` on success.
    pub fn fused_layer_forward_dev(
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
        let layer_name = format!("blk.{layer}");
        let resident = self.layer_cache.lock().ok()?;
        let resident_map = match resident.get(&layer_name) {
            Some(m) => m.clone(),
            None => return None,
        };
        let get_ptr = |name: &str| -> Option<*const c_void> {
            resident_map.get(name).map(|(p, _, _)| *p as *const c_void)
        };
        let get_f32_ptr = |name: &str| -> *const f32 {
            resident_map
                .get(name)
                .map(|(p, _, _)| *p as *const f32)
                .unwrap_or(std::ptr::null())
        };
        let ty_of = |name: &str| -> i32 {
            resident_map
                .get(name)
                .and_then(|(_, _, ty)| ggml_to_cuda_ty(*ty))
                .unwrap_or(-1)
        };
        let has_qk_norm = resident_map.contains_key(&format!("{layer_name}.attn_q_norm.weight"))
            && resident_map.contains_key(&format!("{layer_name}.attn_k_norm.weight"));
        let has_post_attn_norm =
            resident_map.contains_key(&format!("{layer_name}.post_attention_norm.weight"));
        let has_post_ffn_norm =
            resident_map.contains_key(&format!("{layer_name}.post_ffw_norm.weight"));

        let bytes = dim * 4;

        let mut cache = self.cache.lock().ok()?;
        let ensure = |buf: &mut Option<(DevPtr, usize)>, cap: usize| -> Option<*mut f32> {
            let ok = buf.as_ref().is_some_and(|(_, c)| *c >= cap);
            if !ok {
                if let Some((old, _)) = buf.take() {
                    unsafe { airtier_cuda_free(old.0) };
                }
                let ptr = unsafe { airtier_cuda_alloc(cap) };
                if ptr.is_null() {
                    return None;
                }
                *buf = Some((DevPtr(ptr), cap));
            }
            Some(buf.as_ref()?.0.0 as *mut f32)
        };
        let _d_x = ensure(&mut cache.d_x, bytes)?;
        let d_x_norm = ensure(&mut cache.d_x_norm, bytes)?;
        let d_q = ensure(&mut cache.d_q, q_dim * 4)?;
        let d_k = ensure(&mut cache.d_k, kv_dim * 4)?;
        let d_v = ensure(&mut cache.d_v, kv_dim * 4)?;
        let _d_attn_out_buf = ensure(&mut cache.d_attn_out, q_dim * 4)?;
        let d_proj_out = ensure(&mut cache.d_proj_out, bytes)?;
        let d_gate = ensure(&mut cache.d_gate, ffn_dim * 4)?;
        let d_up = ensure(&mut cache.d_up, ffn_dim * 4)?;
        let d_act = ensure(&mut cache.d_act, ffn_dim * 4)?;
        drop(cache);

        let cx = unsafe { airtier_cuda_upload_host(x_in_out.as_ptr() as *const c_void, bytes) };
        if cx.is_null() {
            return Some(Err(BackendError::CudaUnavailable));
        }
        let d_x_use = cx as *mut f32;

        let cattn = unsafe { airtier_cuda_upload_host(attn_out.as_ptr() as *const c_void, q_dim * 4) };
        if cattn.is_null() {
            unsafe { airtier_cuda_free(cx) };
            return Some(Err(BackendError::CudaUnavailable));
        }
        let d_attn_out_use = cattn as *mut f32;

        let d_attn_q = get_ptr(&format!("{layer_name}.attn_q.weight")).unwrap_or(std::ptr::null());
        let d_attn_k = get_ptr(&format!("{layer_name}.attn_k.weight")).unwrap_or(std::ptr::null());
        let d_attn_v = get_ptr(&format!("{layer_name}.attn_v.weight")).unwrap_or(std::ptr::null());
        let d_attn_out_w = get_ptr(&format!("{layer_name}.attn_output.weight")).unwrap_or(std::ptr::null());
        let d_ffn_gate = get_ptr(&format!("{layer_name}.ffn_gate.weight")).unwrap_or(std::ptr::null());
        let d_ffn_up = get_ptr(&format!("{layer_name}.ffn_up.weight")).unwrap_or(std::ptr::null());
        let d_ffn_down = get_ptr(&format!("{layer_name}.ffn_down.weight")).unwrap_or(std::ptr::null());

        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let rc = unsafe {
            airtier_cuda_layer_forward_dev(
                d_attn_q, d_attn_k, d_attn_v, d_attn_out_w,
                d_ffn_gate, d_ffn_up, d_ffn_down,
                ty_of(&format!("{layer_name}.attn_q.weight")),
                ty_of(&format!("{layer_name}.attn_k.weight")),
                ty_of(&format!("{layer_name}.attn_v.weight")),
                ty_of(&format!("{layer_name}.attn_output.weight")),
                ty_of(&format!("{layer_name}.ffn_gate.weight")),
                ty_of(&format!("{layer_name}.ffn_up.weight")),
                ty_of(&format!("{layer_name}.ffn_down.weight")),
                get_f32_ptr(&format!("{layer_name}.attn_norm.weight")),
                get_f32_ptr(&format!("{layer_name}.ffn_norm.weight")),
                get_f32_ptr(&format!("{layer_name}.attn_q_norm.weight")),
                get_f32_ptr(&format!("{layer_name}.attn_k_norm.weight")),
                get_f32_ptr(&format!("{layer_name}.post_attention_norm.weight")),
                get_f32_ptr(&format!("{layer_name}.post_ffw_norm.weight")),
                has_qk_norm as i32,
                has_post_attn_norm as i32,
                has_post_ffn_norm as i32,
                d_x_use, d_x_norm, d_q, d_k, d_v,
                d_attn_out_use, d_proj_out, d_gate, d_up, d_act,
                dim as i32, q_dim as i32, kv_dim as i32, ffn_dim as i32,
                head_dim as i32, n_heads as i32, n_kv_heads as i32,
                pos as i32, theta_base, rms_norm_eps, post_norm_eps,
                layer as i32, seq_len as i32,
            )
        };
        unsafe { airtier_cuda_download_host(d_x_use as *const c_void, x_in_out.as_mut_ptr() as *mut c_void, bytes) };
        unsafe { airtier_cuda_free(cx) };
        unsafe { airtier_cuda_free(cattn) };
        if rc != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }
        Some(Ok(()))
    }

    pub fn try_gdp_step_cuda(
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
        if self.trunk_cpu.load(Ordering::Relaxed) {
            return None;
        }
        let ty_q = ggml_to_cuda_ty(q_w.1)?;
        let ty_k = ggml_to_cuda_ty(k_w.1)?;
        let ty_v = ggml_to_cuda_ty(v_w.1)?;
        let ty_a = ggml_to_cuda_ty(a_w.1)?;
        let ty_b = ggml_to_cuda_ty(b_w.1)?;
        let ty_g = ggml_to_cuda_ty(g_w.1)?;
        let ty_out = ggml_to_cuda_ty(out_w.1)?;
        if k_dim > 256 || v_dim > 256 {
            return None;
        }

        let as_bytes = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };

        let mut cache = self.cache.lock().ok()?;
        let d_q = cache.get_or_upload(q_w.0)?;
        let d_k = cache.get_or_upload(k_w.0)?;
        let d_v = cache.get_or_upload(v_w.0)?;
        let d_a = cache.get_or_upload(a_w.0)?;
        let d_b = cache.get_or_upload(b_w.0)?;
        let d_g = cache.get_or_upload(g_w.0)?;
        let d_out = cache.get_or_upload(out_w.0)?;
        let d_conv_w = cache.get_or_upload_gdp(as_bytes(conv_w))?;
        let d_ssm_a = cache.get_or_upload_gdp(as_bytes(ssm_a))?;
        let d_ssm_dt = cache.get_or_upload_gdp(as_bytes(ssm_dt))?;
        let d_ssm_norm = cache.get_or_upload_gdp(as_bytes(ssm_norm))?;
        // Read-write GDP state is kept device-resident (uploaded once per layer) instead of
        // re-uploaded every step. The device copy is modified in place by the kernel and marked
        // dirty so callers can sync it back to the host before snapshots / restore / import.
        let d_ssm_state = cache.gdp_state_device(ssm_state)?;
        let d_conv_state = cache.gdp_state_device(conv_state)?;
        drop(cache);

        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let rc = unsafe {
            airtier_cuda_gdp_step_dev(
                d_q, ty_q, d_k, ty_k, d_v, ty_v, d_a, ty_a, d_b, ty_b, d_g, ty_g, d_out, ty_out,
                d_conv_w, d_ssm_a, d_ssm_dt, d_ssm_norm, d_ssm_state, d_conv_state,
                x_norm.as_ptr(), x_out.as_mut_ptr(),
                x_norm.len() as i32,
                n_heads as i32, k_dim as i32, v_dim as i32,
                q_len as i32, k_len as i32, v_len as i32,
                conv_k as i32, order as i32, rms_eps,
            )
        };
        if rc != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }
        // The GDP kernel mutated the device state; mark it dirty so the host slice is refreshed
        // on the next explicit sync (snapshot / export / restore / import).
        let mut cache = self.cache.lock().ok()?;
        cache.gdp_mark_dirty(ssm_state);
        cache.gdp_mark_dirty(conv_state);
        drop(cache);
        Some(Ok(()))
    }

    pub fn try_gdp_batch_cuda(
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
        self.try_gdp_batch_with_snaps_cuda(
            q_w, k_w, v_w, a_w, b_w, g_w, out_w,
            conv_w, ssm_a, ssm_dt, ssm_norm, ssm_state, conv_state,
            xs_norm, xs_out, nb, n_heads, k_dim, v_dim, q_len, k_len, v_len,
            conv_k, order, rms_eps, None, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_gdp_batch_with_snaps_cuda(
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
        ssm_snaps: Option<&mut [&mut [f32]]>,
        conv_snaps: Option<&mut [&mut [f32]]>,
    ) -> Option<Result<(), BackendError>> {
        if self.trunk_cpu.load(Ordering::Relaxed) || nb == 0 || nb > 16 {
            return None;
        }
        let dim = xs_norm.len() / nb;
        if dim == 0 || xs_norm.len() != nb * dim || xs_out.len() != nb * dim {
            return None;
        }
        let ty_q = ggml_to_cuda_ty(q_w.1)?;
        let ty_k = ggml_to_cuda_ty(k_w.1)?;
        let ty_v = ggml_to_cuda_ty(v_w.1)?;
        let ty_a = ggml_to_cuda_ty(a_w.1)?;
        let ty_b = ggml_to_cuda_ty(b_w.1)?;
        let ty_g = ggml_to_cuda_ty(g_w.1)?;
        let ty_out = ggml_to_cuda_ty(out_w.1)?;
        if k_dim > 256 || v_dim > 256 {
            return None;
        }
        let ssm_ptrs: Vec<*mut f32> = if let Some(snaps) = ssm_snaps {
            if snaps.len() < nb || snaps[..nb].iter().any(|s| s.len() != ssm_state.len()) {
                return None;
            }
            snaps[..nb].iter_mut().map(|s| s.as_mut_ptr()).collect()
        } else {
            Vec::new()
        };
        let conv_ptrs: Vec<*mut f32> = if let Some(snaps) = conv_snaps {
            if snaps.len() < nb || snaps[..nb].iter().any(|s| s.len() != conv_state.len()) {
                return None;
            }
            snaps[..nb].iter_mut().map(|s| s.as_mut_ptr()).collect()
        } else {
            Vec::new()
        };
        let h_ssm_snaps = if ssm_ptrs.is_empty() { std::ptr::null() } else { ssm_ptrs.as_ptr() };
        let h_conv_snaps = if conv_ptrs.is_empty() { std::ptr::null() } else { conv_ptrs.as_ptr() };
        let as_bytes = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };
        let mut cache = self.cache.lock().ok()?;
        let d_q = cache.get_or_upload(q_w.0)?;
        let d_k = cache.get_or_upload(k_w.0)?;
        let d_v = cache.get_or_upload(v_w.0)?;
        let d_a = cache.get_or_upload(a_w.0)?;
        let d_b = cache.get_or_upload(b_w.0)?;
        let d_g = cache.get_or_upload(g_w.0)?;
        let d_out = cache.get_or_upload(out_w.0)?;
        let d_conv_w = cache.get_or_upload_gdp(as_bytes(conv_w))?;
        let d_ssm_a = cache.get_or_upload_gdp(as_bytes(ssm_a))?;
        let d_ssm_dt = cache.get_or_upload_gdp(as_bytes(ssm_dt))?;
        let d_ssm_norm = cache.get_or_upload_gdp(as_bytes(ssm_norm))?;
        let d_ssm_state = cache.gdp_state_device(ssm_state)?;
        let d_conv_state = cache.gdp_state_device(conv_state)?;
        drop(cache);

        let _stream_guard = GLOBAL_STREAM_LOCK.lock().ok()?;
        let rc = unsafe {
            airtier_cuda_gdp_batch_dev(
                d_q, ty_q, d_k, ty_k, d_v, ty_v, d_a, ty_a, d_b, ty_b, d_g, ty_g, d_out, ty_out,
                d_conv_w, d_ssm_a, d_ssm_dt, d_ssm_norm, d_ssm_state, d_conv_state,
                xs_norm.as_ptr(), xs_out.as_mut_ptr(),
                h_ssm_snaps, h_conv_snaps,
                ssm_state.len() as i32, conv_state.len() as i32,
                dim as i32, nb as i32,
                n_heads as i32, k_dim as i32, v_dim as i32,
                q_len as i32, k_len as i32, v_len as i32,
                conv_k as i32, order as i32, rms_eps,
            )
        };
        if rc != 0 {
            return Some(Err(BackendError::CudaUnavailable));
        }
        let mut cache = self.cache.lock().ok()?;
        cache.gdp_mark_dirty(ssm_state);
        cache.gdp_mark_dirty(conv_state);
        drop(cache);
        Some(Ok(()))
    }
}
