#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>

extern "C" {

__device__ __forceinline__ float block_reduce_sum_warp(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    __shared__ float warp_sums[8]; // 256 threads = 8 warps
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
    }
    return val;
}

__global__ void k_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    float total = block_reduce_sum_warp(sum);
    __shared__ float s_inv;
    if (tid == 0) s_inv = rsqrtf(total / (float)n + eps);
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv * w[i];
    }
}

__global__ void k_swiglu(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_matvec_f32(const float* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const float* row = w + (size_t)r * cols;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        sum += row[c] * x[c];
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

__global__ void k_matvec_q8_0(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    const uint8_t* row = w + (size_t)r * row_bytes;

    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            bsum += (float)q[i] * xb[i];
        }
        sum += d * bsum;
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__global__ void k_matvec_q4_k(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* row = w + (size_t)r * row_bytes;

    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int bi = tid; bi < num_blocks; bi += blockDim.x) {
        const uint8_t* b = row + (size_t)bi * 144;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        uint16_t raw_dm = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        const uint8_t* scales = b + 4;
        const uint8_t* qs = b + 16;
        const float* xb = x + (size_t)bi * 256;

        int is = 0;
        int q_off = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(is, scales, &sc0, &m0);
            get_scale_min_k4_dev(is + 1, scales, &sc1, &m1);
            float d1 = d * (float)sc0;
            float min1 = dmin * (float)m0;
            float d2 = d * (float)sc1;
            float min2 = dmin * (float)m1;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                sum += (d1 * (float)(qs[q_off + l] & 0x0F) - min1) * xb[j + l];
            }
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                sum += (d2 * (float)(qs[q_off + l] >> 4) - min2) * xb[j + 32 + l];
            }
            q_off += 32;
            is += 2;
        }
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

__global__ void k_matvec_q5_k(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* row = w + (size_t)r * row_bytes;

    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int bi = tid; bi < num_blocks; bi += blockDim.x) {
        const uint8_t* b = row + (size_t)bi * 176;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        uint16_t raw_dm = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        const uint8_t* scales = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48;
        const float* xb = x + (size_t)bi * 256;

        int is = 0;
        int q_off = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(is, scales, &sc0, &m0);
            get_scale_min_k4_dev(is + 1, scales, &sc1, &m1);
            float d1 = d * (float)sc0;
            float min1 = dmin * (float)m0;
            float d2 = d * (float)sc1;
            float min2 = dmin * (float)m1;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float q1 = (float)((qs[q_off + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
                sum += (d1 * q1 - min1) * xb[j + l];
            }
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float q2 = (float)((qs[q_off + l] >> 4) + ((qh[l] & u2) ? 16 : 0));
                sum += (d2 * q2 - min2) * xb[j + 32 + l];
            }
            q_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

__global__ void k_matvec_q6_k(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* row = w + (size_t)r * row_bytes;

    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int bi = tid; bi < num_blocks; bi += blockDim.x) {
        const uint8_t* b = row + (size_t)bi * 210;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        uint16_t raw_d = (uint16_t)b[208] | ((uint16_t)b[209] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const float* xb = x + (size_t)bi * 256;

        for (int n = 0; n < 256; n += 128) {
            const uint8_t* ql_b = ql + n / 2;
            const uint8_t* qh_b = qh + n / 4;
            const int8_t* sc_b = sc + n / 16;
            const float* x_b = xb + n;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = ((int)((ql_b[l] & 0x0F) | (((qh_b[l] >> 0) & 3) << 4))) - 32;
                int q2 = ((int)((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4))) - 32;
                int q3 = ((int)((ql_b[l] >> 4) | (((qh_b[l] >> 4) & 3) << 4))) - 32;
                int q4 = ((int)((ql_b[l + 32] >> 4) | (((qh_b[l] >> 6) & 3) << 4))) - 32;
                sum += d * (float)sc_b[is] * (float)q1 * x_b[l];
                sum += d * (float)sc_b[is + 2] * (float)q2 * x_b[l + 32];
                sum += d * (float)sc_b[is + 4] * (float)q3 * x_b[l + 64];
                sum += d * (float)sc_b[is + 6] * (float)q4 * x_b[l + 96];
            }
        }
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

int airtier_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

void* airtier_cuda_upload(const void* h_src, size_t bytes) {
    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d_ptr, h_src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return nullptr;
    }
    return d_ptr;
}

void airtier_cuda_free(void* d_ptr) {
    if (d_ptr) cudaFree(d_ptr);
}

void* airtier_cuda_alloc(size_t bytes) {
    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) return nullptr;
    return d_ptr;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 4 rows per block, 1 warp (32 threads) per row — zero shared memory, zero __syncthreads()!
// Adjacent rows share the activation vector `x` hot in L1 cache.
__global__ void k_matvec_f32_wpr(const float* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const float* row = w + (size_t)r * cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        sum += row[c] * x[c];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

__global__ void k_matvec_q8_0_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            bsum += (float)q[i] * xb[i];
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

__global__ void k_matvec_q4_k_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* b = row + (size_t)bi * 144;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        uint16_t raw_dm = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        const uint8_t* scales = b + 4;
        const uint8_t* qs = b + 16;
        const float* xb = x + (size_t)bi * 256;
        int is = 0, q_off = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(is, scales, &sc0, &m0);
            get_scale_min_k4_dev(is + 1, scales, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                sum += (d1 * (float)(qs[q_off + l] & 0x0F) - min1) * xb[j + l];
            }
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                sum += (d2 * (float)(qs[q_off + l] >> 4) - min2) * xb[j + 32 + l];
            }
            q_off += 32; is += 2;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

__global__ void k_matvec_q5_k_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* b = row + (size_t)bi * 176;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        uint16_t raw_dm = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        const uint8_t* scales = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48;
        const float* xb = x + (size_t)bi * 256;
        int is = 0, q_off = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(is, scales, &sc0, &m0);
            get_scale_min_k4_dev(is + 1, scales, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                sum += (d1 * (float)((qs[q_off + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - min1) * xb[j + l];
            }
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                sum += (d2 * (float)((qs[q_off + l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - min2) * xb[j + 32 + l];
            }
            q_off += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

__global__ void k_matvec_q6_k_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* b = row + (size_t)bi * 210;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        uint16_t raw_d = (uint16_t)b[208] | ((uint16_t)b[209] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const float* xb = x + (size_t)bi * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* ql_b = ql + n / 2;
            const uint8_t* qh_b = qh + n / 4;
            const int8_t* sc_b = sc + n / 16;
            const float* x_b = xb + n;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = ((int)((ql_b[l] & 0x0F) | (((qh_b[l] >> 0) & 3) << 4))) - 32;
                int q2 = ((int)((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4))) - 32;
                int q3 = ((int)((ql_b[l] >> 4) | (((qh_b[l] >> 4) & 3) << 4))) - 32;
                int q4 = ((int)((ql_b[l + 32] >> 4) | (((qh_b[l] >> 6) & 3) << 4))) - 32;
                sum += d * (float)sc_b[is] * (float)q1 * x_b[l];
                sum += d * (float)sc_b[is + 2] * (float)q2 * x_b[l + 32];
                sum += d * (float)sc_b[is + 4] * (float)q3 * x_b[l + 64];
                sum += d * (float)sc_b[is + 6] * (float)q4 * x_b[l + 96];
            }
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Shape-based Magnitude-style dispatcher:
// - large projections (rows >= 3072): zero-barrier warp-per-row (4 rows/block, hot L1 reuse of `x`)
// - smaller projections (rows < 3072): 128-thread block-per-row (better SM occupancy)
int airtier_cuda_matvec_f32_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    if (cudaMemcpy(d_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (rows >= 3072) {
        k_matvec_f32_wpr<<<(rows + 3) / 4, 128>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_f32<<<rows, 128>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    if (cudaMemcpy(h_out, d_out, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int airtier_cuda_matvec_q8_0_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    if (cudaMemcpy(d_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (rows >= 3072) {
        k_matvec_q8_0_wpr<<<(rows + 3) / 4, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q8_0<<<rows, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    if (cudaMemcpy(h_out, d_out, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int airtier_cuda_matvec_q4_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    if (cudaMemcpy(d_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (rows >= 3072) {
        k_matvec_q4_k_wpr<<<(rows + 3) / 4, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q4_k<<<rows, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    if (cudaMemcpy(h_out, d_out, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int airtier_cuda_matvec_q5_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    if (cudaMemcpy(d_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (rows >= 3072) {
        k_matvec_q5_k_wpr<<<(rows + 3) / 4, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q5_k<<<rows, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    if (cudaMemcpy(h_out, d_out, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int airtier_cuda_matvec_q6_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    if (cudaMemcpy(d_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (rows >= 3072) {
        k_matvec_q6_k_wpr<<<(rows + 3) / 4, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q6_k<<<rows, 128>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    if (cudaMemcpy(h_out, d_out, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int airtier_cuda_rmsnorm(const float* h_x, const float* h_w, float* h_out, int n, float eps) {
    float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
    size_t bytes = (size_t)n * sizeof(float);
    if (cudaMalloc(&d_x, bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&d_w, bytes) != cudaSuccess) { cudaFree(d_x); return -1; }
    if (cudaMalloc(&d_out, bytes) != cudaSuccess) { cudaFree(d_x); cudaFree(d_w); return -1; }
    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w, bytes, cudaMemcpyHostToDevice);
    k_rmsnorm<<<1, 256>>>(d_x, d_w, d_out, n, eps);
    cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int airtier_cuda_swiglu(const float* h_gate, const float* h_up, float* h_out, int n) {
    float *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    size_t bytes = (size_t)n * sizeof(float);
    if (cudaMalloc(&d_g, bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&d_u, bytes) != cudaSuccess) { cudaFree(d_g); return -1; }
    if (cudaMalloc(&d_o, bytes) != cudaSuccess) { cudaFree(d_g); cudaFree(d_u); return -1; }
    cudaMemcpy(d_g, h_gate, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_up, bytes, cudaMemcpyHostToDevice);
    int grid = (n + 255) / 256;
    k_swiglu<<<grid, 256>>>(d_g, d_u, d_o, n);
    cudaMemcpy(h_out, d_o, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
