use crate::{BackendError, ComputeBackend, CpuBackend};
use airtier_format::GgmlType;

unsafe extern "C" {
    fn airtier_cuda_device_count() -> i32;
    fn airtier_cuda_rmsnorm(x: *const f32, w: *const f32, out: *mut f32, n: i32, eps: f32) -> i32;
    fn airtier_cuda_swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
    fn airtier_cuda_matvec_f32(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn airtier_cuda_matvec_q8_0(
        w: *const u8,
        w_bytes: usize,
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
}

/// Hybrid CUDA backend targeting `sm_86+` GPUs (RTX 3050 Laptop GPU) with CPU fallback for ops
/// not yet offloaded to device kernels.
#[derive(Debug)]
pub struct CudaBackend {
    fallback: CpuBackend,
    device_count: i32,
}

impl CudaBackend {
    pub fn new() -> Result<Self, BackendError> {
        let count = unsafe { airtier_cuda_device_count() };
        if count <= 0 {
            return Err(BackendError::CudaUnavailable);
        }
        Ok(Self {
            fallback: CpuBackend::new(),
            device_count: count,
        })
    }

    pub fn device_count(&self) -> i32 {
        self.device_count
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
        let rc = unsafe {
            airtier_cuda_rmsnorm(x.as_ptr(), weight.as_ptr(), out.as_mut_ptr(), x.len() as i32, eps)
        };
        if rc == 0 {
            Ok(())
        } else {
            self.fallback.rmsnorm(x, weight, eps, out)
        }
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
        let rc = unsafe {
            airtier_cuda_swiglu(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), gate.len() as i32)
        };
        if rc == 0 {
            Ok(())
        } else {
            self.fallback.swiglu(gate, up, out)
        }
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
        // Only dispatch large enough projections to CUDA so host<->device copy overhead stays amortized.
        if rows * cols >= 65_536 {
            match weight_type {
                GgmlType::F32 => {
                    let rc = unsafe {
                        airtier_cuda_matvec_f32(
                            weight.as_ptr() as *const f32,
                            x.as_ptr(),
                            out.as_mut_ptr(),
                            rows as i32,
                            cols as i32,
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                }
                GgmlType::Q8_0 if cols % 32 == 0 => {
                    let rc = unsafe {
                        airtier_cuda_matvec_q8_0(
                            weight.as_ptr(),
                            weight.len(),
                            x.as_ptr(),
                            out.as_mut_ptr(),
                            rows as i32,
                            cols as i32,
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        self.fallback.matvec(weight, weight_type, rows, cols, x, out)
    }
}
