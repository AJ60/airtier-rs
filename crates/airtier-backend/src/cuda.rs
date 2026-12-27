use crate::{BackendError, ComputeBackend, CpuBackend};
use airtier_format::GgmlType;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

unsafe extern "C" {
    fn airtier_cuda_device_count() -> i32;
    fn airtier_cuda_set_async_mode(enabled: i32);
    fn airtier_cuda_sync_stream();
    fn airtier_cuda_upload(h_src: *const c_void, bytes: usize) -> *mut c_void;
    fn airtier_cuda_alloc(bytes: usize) -> *mut c_void;
    fn airtier_cuda_free(d_ptr: *mut c_void);
    fn airtier_cuda_rmsnorm(x: *const f32, w: *const f32, out: *mut f32, n: i32, eps: f32) -> i32;
    fn airtier_cuda_swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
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
}

struct DevPtr(*mut c_void);
unsafe impl Send for DevPtr {}

struct CudaCache {
    weights: HashMap<usize, (DevPtr, usize)>,
    used_bytes: usize,
    budget_bytes: usize,
    d_x: Option<(DevPtr, usize)>,
    d_out: Option<(DevPtr, usize)>,
}

impl CudaCache {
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
        let d_ptr = unsafe { airtier_cuda_upload(host_slice.as_ptr() as *const c_void, host_slice.len()) };
        if d_ptr.is_null() {
            return None;
        }
        self.used_bytes += host_slice.len();
        self.weights.insert(key, (DevPtr(d_ptr), host_slice.len()));
        Some(d_ptr)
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
        let do_ok = self.d_out.as_ref().is_some_and(|(_, cap)| *cap >= out_bytes);
        if !do_ok {
            if let Some((old, _)) = self.d_out.take() {
                unsafe { airtier_cuda_free(old.0) };
            }
            let ptr = unsafe { airtier_cuda_alloc(out_bytes) };
            if ptr.is_null() {
                return None;
            }
            self.d_out = Some((DevPtr(ptr), out_bytes));
        }
        Some((self.d_x.as_ref()?.0.0, self.d_out.as_ref()?.0.0))
    }
}

impl Drop for CudaCache {
    fn drop(&mut self) {
        for (_, (ptr, _)) in self.weights.drain() {
            unsafe { airtier_cuda_free(ptr.0) };
        }
        if let Some((ptr, _)) = self.d_x.take() {
            unsafe { airtier_cuda_free(ptr.0) };
        }
        if let Some((ptr, _)) = self.d_out.take() {
            unsafe { airtier_cuda_free(ptr.0) };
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
                d_x: None,
                d_out: None,
            }),
            device_count: count,
        })
    }

    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    pub fn cached_vram_bytes(&self) -> usize {
        self.cache.lock().map(|c| c.used_bytes).unwrap_or(0)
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
        // Small norm vectors are faster on CPU than round-tripping through PCIe.
        if x.len() >= 4096 {
            let rc = unsafe {
                airtier_cuda_rmsnorm(x.as_ptr(), weight.as_ptr(), out.as_mut_ptr(), x.len() as i32, eps)
            };
            if rc == 0 {
                return Ok(());
            }
        }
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
        if gate.len() >= 8192 {
            let rc = unsafe {
                airtier_cuda_swiglu(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), gate.len() as i32)
            };
            if rc == 0 {
                return Ok(());
            }
        }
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

        let supported = matches!(
            weight_type,
            GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
        ) && (weight_type != GgmlType::Q8_0 || cols % 32 == 0)
            && (!matches!(weight_type, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) || cols % 256 == 0);

        if supported {
            if let Ok(mut cache) = self.cache.lock() {
                if let Some(d_w) = cache.get_or_upload(weight) {
                    if let Some((d_x, d_out)) = cache.ensure_scratch(cols * 4, rows * 4) {
                        let rc = match weight_type {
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

        self.fallback.matvec(weight, weight_type, rows, cols, x, out)
    }
}
