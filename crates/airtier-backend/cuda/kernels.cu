#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#include "iq_tables.cuh"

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
        int n_warps = (blockDim.x + 31) / 32; // actual warps in this block
        val = (lane < n_warps) ? warp_sums[lane] : 0.0f;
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

// Copy host bytes into an already-allocated device buffer (0 = success).
int airtier_cuda_upload_into(void* d_ptr, const void* h_src, size_t bytes) {
    if (!d_ptr || !h_src) return -1;
    return cudaMemcpy(d_ptr, h_src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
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
    if ((cols & 3) == 0 && (((uintptr_t)row & 15) == 0) && (((uintptr_t)x & 15) == 0)) {
        int c4 = cols >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int c = lane; c < c4; c += 32) {
            float4 wv = r4[c];
            float4 xv = x4[c];
            sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            sum += row[c] * x[c];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

__global__ void k_matvec_q8_0_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    bool v1 = (r_base + 1) < rows, v2 = (r_base + 2) < rows, v3 = (r_base + 3) < rows;
    const uint8_t* row0 = w + (size_t)r_base * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    const uint8_t* row2 = row1 + row_bytes;
    const uint8_t* row3 = row2 + row_bytes;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)b * 32);
        float4 xv[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) xv[g] = xf4[g];

        #define Q80_ACC(ROW, SUM) do { \
            const uint8_t* blk = (ROW) + (size_t)b * 34; \
            uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8); \
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d)); \
            const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2); \
            float bsum = 0.0f; \
            _Pragma("unroll") \
            for (int g = 0; g < 8; ++g) { \
                float4 v = xv[g]; \
                bsum += (float)q[g * 4 + 0] * v.x \
                      + (float)q[g * 4 + 1] * v.y \
                      + (float)q[g * 4 + 2] * v.z \
                      + (float)q[g * 4 + 3] * v.w; \
            } \
            (SUM) += d * bsum; \
        } while (0)

        Q80_ACC(row0, sum0);
        if (v1) Q80_ACC(row1, sum1);
        if (v2) Q80_ACC(row2, sum2);
        if (v3) Q80_ACC(row3, sum3);
        #undef Q80_ACC
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (v1) out[r_base + 1] = sum1;
        if (v2) out[r_base + 2] = sum2;
        if (v3) out[r_base + 3] = sum3;
    }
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
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)b * 32);
        float bsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xf4[g];
            bsum += (float)q[g * 4 + 0] * xv.x
                  + (float)q[g * 4 + 1] * xv.y
                  + (float)q[g * 4 + 2] * xv.z
                  + (float)q[g * 4 + 3] * xv.w;
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Sub-block parallel warp-per-row Q4_K: 8 sub-blocks per 256-elem super-block,
// vectorized uint4 loads (2x 128-bit loads for all 32 elems instead of 32 byte loads),
// and factored `dl * bsum - ml * xsum` (cuts FP32 math in half!).
__global__ void k_matvec_q4_k_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7; // 0..7 (32 elems each)
        const uint8_t* b = row + (size_t)bi * 144;
        uint32_t d_dm = *reinterpret_cast<const uint32_t*>(b);
        uint16_t raw_d = (uint16_t)(d_dm & 0xFFFFu);
        uint16_t raw_dm = (uint16_t)(d_dm >> 16);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        uint8_t sc, m;
        get_scale_min_k4_dev(sb, b + 4, &sc, &m);
        float dl = d * (float)sc;
        float ml = dmin * (float)m;
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(b + 16 + (sb >> 1) * 32);
        int shift = (sb & 1) ? 4 : 0;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        float bsum = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xf4[g];
            uint32_t qv = q32[g] >> shift;
            bsum += (float)(qv & 0x0Fu) * xv.x
                  + (float)((qv >> 8) & 0x0Fu) * xv.y
                  + (float)((qv >> 16) & 0x0Fu) * xv.z
                  + (float)((qv >> 24) & 0x0Fu) * xv.w;
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
        }
        sum += dl * bsum - ml * xsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Sub-block parallel warp-per-row Q5_K: vectorized uint32 loads + factored `dl * bsum - ml * xsum`.
__global__ void k_matvec_q5_k_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        const uint8_t* b = row + (size_t)bi * 176;
        uint32_t d_dm = *reinterpret_cast<const uint32_t*>(b);
        uint16_t raw_d = (uint16_t)(d_dm & 0xFFFFu);
        uint16_t raw_dm = (uint16_t)(d_dm >> 16);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        uint8_t sc, m;
        get_scale_min_k4_dev(sb, b + 4, &sc, &m);
        float dl = d * (float)sc;
        float ml = dmin * (float)m;
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(b + 16);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(b + 48 + (sb >> 1) * 32);
        int shift = (sb & 1) ? 4 : 0;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        float bsum = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xf4[g];
            uint32_t qv = qs32[g] >> shift;
            uint32_t hv = qh32[g] >> sb;
            uint32_t q0 = (qv & 0x0Fu) | ((hv & 1u) << 4);
            uint32_t q1 = ((qv >> 8) & 0x0Fu) | (((hv >> 8) & 1u) << 4);
            uint32_t q2 = ((qv >> 16) & 0x0Fu) | (((hv >> 16) & 1u) << 4);
            uint32_t q3 = ((qv >> 24) & 0x0Fu) | (((hv >> 24) & 1u) << 4);
            bsum += (float)q0 * xv.x
                  + (float)q1 * xv.y
                  + (float)q2 * xv.z
                  + (float)q3 * xv.w;
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
        }
        sum += dl * bsum - ml * xsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Sub-block parallel warp-per-row Q6_K: 8 sub-blocks per super-block -> 100% warp occupancy.
__global__ void k_matvec_q6_k_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7; // 0..7 (32 elems each)
        int half_idx = sb >> 2; // 0 or 1 (128 elems)
        int q_idx = sb & 3; // 0..3 within 128-elem half
        const uint8_t* b = row + (size_t)bi * 210;
        const uint8_t* ql = b + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + half_idx * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + half_idx * 8 + q_idx * 2;
        uint16_t raw_d = (uint16_t)b[208] | ((uint16_t)b[209] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        int ql_shift = (q_idx >= 2) ? 4 : 0;
        int qh_shift = q_idx * 2;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        // Split into the two 16-elem scale halves so `dsc0`/`dsc1` stay out of the inner loop.
        float bsum0 = 0.0f;
        float bsum1 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float4 xv = xf4[g];
            int l = g * 4;
            uint16_t ql0 = *reinterpret_cast<const uint16_t*>(ql + l);
            uint16_t ql1 = *reinterpret_cast<const uint16_t*>(ql + l + 2);
            uint16_t qh0 = *reinterpret_cast<const uint16_t*>(qh + l);
            uint16_t qh1 = *reinterpret_cast<const uint16_t*>(qh + l + 2);
            int q0 = ((int)(((ql0 >> ql_shift) & 0x0Fu) | (((qh0 >> qh_shift) & 3u) << 4))) - 32;
            int q1 = ((int)(((ql0 >> (ql_shift + 8)) & 0x0Fu) | (((qh0 >> (qh_shift + 8)) & 3u) << 4))) - 32;
            int q2 = ((int)(((ql1 >> ql_shift) & 0x0Fu) | (((qh1 >> qh_shift) & 3u) << 4))) - 32;
            int q3 = ((int)(((ql1 >> (ql_shift + 8)) & 0x0Fu) | (((qh1 >> (qh_shift + 8)) & 3u) << 4))) - 32;
            bsum0 += (float)q0 * xv.x + (float)q1 * xv.y + (float)q2 * xv.z + (float)q3 * xv.w;
        }
        #pragma unroll
        for (int g = 4; g < 8; ++g) {
            float4 xv = xf4[g];
            int l = g * 4;
            uint16_t ql0 = *reinterpret_cast<const uint16_t*>(ql + l);
            uint16_t ql1 = *reinterpret_cast<const uint16_t*>(ql + l + 2);
            uint16_t qh0 = *reinterpret_cast<const uint16_t*>(qh + l);
            uint16_t qh1 = *reinterpret_cast<const uint16_t*>(qh + l + 2);
            int q0 = ((int)(((ql0 >> ql_shift) & 0x0Fu) | (((qh0 >> qh_shift) & 3u) << 4))) - 32;
            int q1 = ((int)(((ql0 >> (ql_shift + 8)) & 0x0Fu) | (((qh0 >> (qh_shift + 8)) & 3u) << 4))) - 32;
            int q2 = ((int)(((ql1 >> ql_shift) & 0x0Fu) | (((qh1 >> qh_shift) & 3u) << 4))) - 32;
            int q3 = ((int)(((ql1 >> (ql_shift + 8)) & 0x0Fu) | (((qh1 >> (qh_shift + 8)) & 3u) << 4))) - 32;
            bsum1 += (float)q0 * xv.x + (float)q1 * xv.y + (float)q2 * xv.z + (float)q3 * xv.w;
        }
        sum += d * ((float)sc[0] * bsum0 + (float)sc[1] * bsum1);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Dedicated non-default stream + reusable pinned host staging buffers to remove
// pageable H2D/D2H staging copies inside every projection call.
static cudaStream_t g_stream = nullptr;
static float* g_h_x = nullptr;
static size_t g_h_x_cap = 0;
static float* g_h_out = nullptr;
static size_t g_h_out_cap = 0;

static void ensure_stream_and_pinned(size_t x_bytes, size_t out_bytes) {
    if (!g_stream) {
        cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    }
    if (x_bytes > g_h_x_cap) {
        if (g_h_x) cudaFreeHost(g_h_x);
        size_t alloc = x_bytes < 65536 ? 65536 : x_bytes;
        cudaMallocHost((void**)&g_h_x, alloc);
        g_h_x_cap = alloc;
    }
    if (out_bytes > g_h_out_cap) {
        if (g_h_out) cudaFreeHost(g_h_out);
        size_t alloc = out_bytes < 65536 ? 65536 : out_bytes;
        cudaMallocHost((void**)&g_h_out, alloc);
        g_h_out_cap = alloc;
    }
}

static inline int run_stream_roundtrip(void* d_x, void* d_out, const float* h_x, float* h_out, size_t x_bytes, size_t out_bytes) {
    ensure_stream_and_pinned(x_bytes, out_bytes);
    memcpy(g_h_x, h_x, x_bytes);
    cudaMemcpyAsync(d_x, g_h_x, x_bytes, cudaMemcpyHostToDevice, g_stream);
    return 0;
}

static inline int finish_stream_roundtrip(void* d_out, float* h_out, size_t out_bytes) {
    cudaMemcpyAsync(g_h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    memcpy(h_out, g_h_out, out_bytes);
    return 0;
}

// Optional async pipelined mode: skip per-projection D2H+sync while chaining GPU-resident layers.
static int g_async_mode = 0;

void airtier_cuda_set_async_mode(int enabled) {
    g_async_mode = enabled ? 1 : 0;
}

// Ensure the CUDA stream is initialized before any kernel launch.
// Called by device-resident matvec paths that bypass run_stream_roundtrip.
void airtier_cuda_ensure_stream() {
    if (!g_stream) {
        cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    }
}

void airtier_cuda_device_synchronize() {
    cudaDeviceSynchronize();
}

void airtier_cuda_sync_stream() {
    if (g_stream) {
        cudaStreamSynchronize(g_stream);
    }
}

// In async mode, launch kernel directly on g_stream with zero D2H stall or CPU spin-wait!
static inline int maybe_finish_stream(void* d_out, float* h_out, size_t out_bytes) {
    if (g_async_mode) {
        return 0;
    }
    return finish_stream_roundtrip(d_out, h_out, out_bytes);
}

// Shape-based Magnitude-style dispatcher:
// - large projections (rows >= 3072): zero-barrier warp-per-row (4 rows/block, hot L1 reuse of `x`)
// - smaller projections (rows < 3072): 128-thread block-per-row (better SM occupancy)
int airtier_cuda_matvec_f32_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 512) {
        k_matvec_f32_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_f32<<<rows, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q8_0_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 512) {
        k_matvec_q8_0_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q8_0<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

// 4-row-tiled exact FP32 Q4_K: loads float4 activations ONCE across 4 rows (zero Q8_1 noise).
__global__ void k_matvec_q4_k_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        size_t boff = (size_t)bi * 144;
        size_t qoff = boff + 16 + (sb >> 1) * 32;
        int shift = (sb & 1) ? 4 : 0;

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        const uint8_t* b2 = r2 + boff;
        const uint8_t* b3 = r3 + boff;
        uint32_t dm0 = *reinterpret_cast<const uint32_t*>(b0);
        uint32_t dm1 = *reinterpret_cast<const uint32_t*>(b1);
        uint32_t dm2 = *reinterpret_cast<const uint32_t*>(b2);
        uint32_t dm3 = *reinterpret_cast<const uint32_t*>(b3);
        uint8_t sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(sb, b0 + 4, &sc0, &m0);
        get_scale_min_k4_dev(sb, b1 + 4, &sc1, &m1);
        get_scale_min_k4_dev(sb, b2 + 4, &sc2, &m2);
        get_scale_min_k4_dev(sb, b3 + 4, &sc3, &m3);
        uint16_t hd0 = (uint16_t)dm0, hm0 = (uint16_t)(dm0 >> 16);
        uint16_t hd1 = (uint16_t)dm1, hm1 = (uint16_t)(dm1 >> 16);
        uint16_t hd2 = (uint16_t)dm2, hm2 = (uint16_t)(dm2 >> 16);
        uint16_t hd3 = (uint16_t)dm3, hm3 = (uint16_t)(dm3 >> 16);
        float dl0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * (float)sc0;
        float ml0 = __half2float(*reinterpret_cast<const __half*>(&hm0)) * (float)m0;
        float dl1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * (float)sc1;
        float ml1 = __half2float(*reinterpret_cast<const __half*>(&hm1)) * (float)m1;
        float dl2 = __half2float(*reinterpret_cast<const __half*>(&hd2)) * (float)sc2;
        float ml2 = __half2float(*reinterpret_cast<const __half*>(&hm2)) * (float)m2;
        float dl3 = __half2float(*reinterpret_cast<const __half*>(&hd3)) * (float)sc3;
        float ml3 = __half2float(*reinterpret_cast<const __half*>(&hm3)) * (float)m3;

        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qoff);
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(r2 + qoff);
        const uint32_t* q3 = reinterpret_cast<const uint32_t*>(r3 + qoff);
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f, xsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = __ldg(&xf4[g]);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            uint32_t v0 = __ldg(&q0[g]) >> shift;
            uint32_t v1 = __ldg(&q1[g]) >> shift;
            uint32_t v2 = __ldg(&q2[g]) >> shift;
            uint32_t v3 = __ldg(&q3[g]) >> shift;
            bs0 += (float)(v0 & 0x0Fu) * xv.x + (float)((v0 >> 8) & 0x0Fu) * xv.y
                 + (float)((v0 >> 16) & 0x0Fu) * xv.z + (float)((v0 >> 24) & 0x0Fu) * xv.w;
            bs1 += (float)(v1 & 0x0Fu) * xv.x + (float)((v1 >> 8) & 0x0Fu) * xv.y
                 + (float)((v1 >> 16) & 0x0Fu) * xv.z + (float)((v1 >> 24) & 0x0Fu) * xv.w;
            bs2 += (float)(v2 & 0x0Fu) * xv.x + (float)((v2 >> 8) & 0x0Fu) * xv.y
                 + (float)((v2 >> 16) & 0x0Fu) * xv.z + (float)((v2 >> 24) & 0x0Fu) * xv.w;
            bs3 += (float)(v3 & 0x0Fu) * xv.x + (float)((v3 >> 8) & 0x0Fu) * xv.y
                 + (float)((v3 >> 16) & 0x0Fu) * xv.z + (float)((v3 >> 24) & 0x0Fu) * xv.w;
        }
        sum0 += dl0 * bs0 - ml0 * xsum;
        sum1 += dl1 * bs1 - ml1 * xsum;
        sum2 += dl2 * bs2 - ml2 * xsum;
        sum3 += dl3 * bs3 - ml3 * xsum;
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

// 4-row-tiled exact FP32 Q5_K: loads float4 activations ONCE across 4 rows (zero Q8_1 noise).
__global__ void k_matvec_q5_k_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        size_t boff = (size_t)bi * 176;
        size_t qhoff = boff + 16;
        size_t qsoff = boff + 48 + (sb >> 1) * 32;
        int shift = (sb & 1) ? 4 : 0;

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        const uint8_t* b2 = r2 + boff;
        const uint8_t* b3 = r3 + boff;
        uint32_t dm0 = *reinterpret_cast<const uint32_t*>(b0);
        uint32_t dm1 = *reinterpret_cast<const uint32_t*>(b1);
        uint32_t dm2 = *reinterpret_cast<const uint32_t*>(b2);
        uint32_t dm3 = *reinterpret_cast<const uint32_t*>(b3);
        uint8_t sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(sb, b0 + 4, &sc0, &m0);
        get_scale_min_k4_dev(sb, b1 + 4, &sc1, &m1);
        get_scale_min_k4_dev(sb, b2 + 4, &sc2, &m2);
        get_scale_min_k4_dev(sb, b3 + 4, &sc3, &m3);
        uint16_t hd0 = (uint16_t)dm0, hm0 = (uint16_t)(dm0 >> 16);
        uint16_t hd1 = (uint16_t)dm1, hm1 = (uint16_t)(dm1 >> 16);
        uint16_t hd2 = (uint16_t)dm2, hm2 = (uint16_t)(dm2 >> 16);
        uint16_t hd3 = (uint16_t)dm3, hm3 = (uint16_t)(dm3 >> 16);
        float dl0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * (float)sc0;
        float ml0 = __half2float(*reinterpret_cast<const __half*>(&hm0)) * (float)m0;
        float dl1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * (float)sc1;
        float ml1 = __half2float(*reinterpret_cast<const __half*>(&hm1)) * (float)m1;
        float dl2 = __half2float(*reinterpret_cast<const __half*>(&hd2)) * (float)sc2;
        float ml2 = __half2float(*reinterpret_cast<const __half*>(&hm2)) * (float)m2;
        float dl3 = __half2float(*reinterpret_cast<const __half*>(&hd3)) * (float)sc3;
        float ml3 = __half2float(*reinterpret_cast<const __half*>(&hm3)) * (float)m3;

        const uint32_t* h0 = reinterpret_cast<const uint32_t*>(r0 + qhoff);
        const uint32_t* h1 = reinterpret_cast<const uint32_t*>(r1 + qhoff);
        const uint32_t* h2 = reinterpret_cast<const uint32_t*>(r2 + qhoff);
        const uint32_t* h3 = reinterpret_cast<const uint32_t*>(r3 + qhoff);
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qsoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qsoff);
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(r2 + qsoff);
        const uint32_t* q3 = reinterpret_cast<const uint32_t*>(r3 + qsoff);
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f, xsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = __ldg(&xf4[g]);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            uint32_t u0 = ((__ldg(&q0[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h0[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u1 = ((__ldg(&q1[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h1[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u2 = ((__ldg(&q2[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h2[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u3 = ((__ldg(&q3[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h3[g]) >> sb) & 0x01010101u) << 4);
            bs0 += (float)(u0 & 0xFFu) * xv.x + (float)((u0 >> 8) & 0xFFu) * xv.y
                 + (float)((u0 >> 16) & 0xFFu) * xv.z + (float)(u0 >> 24) * xv.w;
            bs1 += (float)(u1 & 0xFFu) * xv.x + (float)((u1 >> 8) & 0xFFu) * xv.y
                 + (float)((u1 >> 16) & 0xFFu) * xv.z + (float)(u1 >> 24) * xv.w;
            bs2 += (float)(u2 & 0xFFu) * xv.x + (float)((u2 >> 8) & 0xFFu) * xv.y
                 + (float)((u2 >> 16) & 0xFFu) * xv.z + (float)(u2 >> 24) * xv.w;
            bs3 += (float)(u3 & 0xFFu) * xv.x + (float)((u3 >> 8) & 0xFFu) * xv.y
                 + (float)((u3 >> 16) & 0xFFu) * xv.z + (float)(u3 >> 24) * xv.w;
        }
        sum0 += dl0 * bs0 - ml0 * xsum;
        sum1 += dl1 * bs1 - ml1 * xsum;
        sum2 += dl2 * bs2 - ml2 * xsum;
        sum3 += dl3 * bs3 - ml3 * xsum;
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

// 4-row-tiled exact FP32 Q6_K: loads float4 activations ONCE across 4 rows (zero Q8_1 noise).
__global__ void k_matvec_q6_k_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int half_idx = sb >> 2;
        int q_idx = sb & 3;
        size_t boff = (size_t)bi * 210;
        size_t qloff = boff + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
        size_t qhoff = boff + 128 + half_idx * 32;
        size_t scoff = boff + 192 + half_idx * 8 + q_idx * 2;
        int ql_shift = (q_idx >= 2) ? 4 : 0;
        int qh_shift = q_idx * 2;

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        const uint8_t* b2 = r2 + boff;
        const uint8_t* b3 = r3 + boff;
        uint16_t hd0 = (uint16_t)b0[208] | ((uint16_t)b0[209] << 8);
        uint16_t hd1 = (uint16_t)b1[208] | ((uint16_t)b1[209] << 8);
        uint16_t hd2 = (uint16_t)b2[208] | ((uint16_t)b2[209] << 8);
        uint16_t hd3 = (uint16_t)b3[208] | ((uint16_t)b3[209] << 8);
        float d0 = __half2float(*reinterpret_cast<const __half*>(&hd0));
        float d1 = __half2float(*reinterpret_cast<const __half*>(&hd1));
        float d2 = __half2float(*reinterpret_cast<const __half*>(&hd2));
        float d3 = __half2float(*reinterpret_cast<const __half*>(&hd3));
        const int8_t* sc0 = reinterpret_cast<const int8_t*>(r0 + scoff);
        const int8_t* sc1 = reinterpret_cast<const int8_t*>(r1 + scoff);
        const int8_t* sc2 = reinterpret_cast<const int8_t*>(r2 + scoff);
        const int8_t* sc3 = reinterpret_cast<const int8_t*>(r3 + scoff);
        const uint8_t* ql0 = r0 + qloff; const uint8_t* qh0 = r0 + qhoff;
        const uint8_t* ql1 = r1 + qloff; const uint8_t* qh1 = r1 + qhoff;
        const uint8_t* ql2 = r2 + qloff; const uint8_t* qh2 = r2 + qhoff;
        const uint8_t* ql3 = r3 + qloff; const uint8_t* qh3 = r3 + qhoff;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);

        float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
        float a2_lo = 0.0f, a2_hi = 0.0f, a3_lo = 0.0f, a3_hi = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = __ldg(&xf4[g]);
            int l = g * 4;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float xk = (k == 0) ? xv.x : ((k == 1) ? xv.y : ((k == 2) ? xv.z : xv.w));
                p0 += (float)(((int)(((ql0[l+k] >> ql_shift) & 0x0Fu) | (((qh0[l+k] >> qh_shift) & 3u) << 4))) - 32) * xk;
                p1 += (float)(((int)(((ql1[l+k] >> ql_shift) & 0x0Fu) | (((qh1[l+k] >> qh_shift) & 3u) << 4))) - 32) * xk;
                p2 += (float)(((int)(((ql2[l+k] >> ql_shift) & 0x0Fu) | (((qh2[l+k] >> qh_shift) & 3u) << 4))) - 32) * xk;
                p3 += (float)(((int)(((ql3[l+k] >> ql_shift) & 0x0Fu) | (((qh3[l+k] >> qh_shift) & 3u) << 4))) - 32) * xk;
            }
            if (g < 4) { a0_lo += p0; a1_lo += p1; a2_lo += p2; a3_lo += p3; }
            else       { a0_hi += p0; a1_hi += p1; a2_hi += p2; a3_hi += p3; }
        }
        sum0 += d0 * ((float)sc0[0] * a0_lo + (float)sc0[1] * a0_hi);
        sum1 += d1 * ((float)sc1[0] * a1_lo + (float)sc1[1] * a1_hi);
        sum2 += d2 * ((float)sc2[0] * a2_lo + (float)sc2[1] * a2_hi);
        sum3 += d3 * ((float)sc3[0] * a3_lo + (float)sc3[1] * a3_hi);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

// 2-row-tiled exact FP32 Q4_K: loads float4 activations ONCE across 2 rows (zero Q8_1 noise).
__global__ void k_matvec_q4_k_wpr_r2(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 2;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        size_t boff = (size_t)bi * 144;
        size_t qoff = boff + 16 + (sb >> 1) * 32;
        int shift = (sb & 1) ? 4 : 0;

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        uint32_t dm0 = *reinterpret_cast<const uint32_t*>(b0);
        uint32_t dm1 = *reinterpret_cast<const uint32_t*>(b1);
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_dev(sb, b0 + 4, &sc0, &m0);
        get_scale_min_k4_dev(sb, b1 + 4, &sc1, &m1);
        uint16_t hd0 = (uint16_t)dm0, hm0 = (uint16_t)(dm0 >> 16);
        uint16_t hd1 = (uint16_t)dm1, hm1 = (uint16_t)(dm1 >> 16);
        float dl0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * (float)sc0;
        float ml0 = __half2float(*reinterpret_cast<const __half*>(&hm0)) * (float)m0;
        float dl1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * (float)sc1;
        float ml1 = __half2float(*reinterpret_cast<const __half*>(&hm1)) * (float)m1;

        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qoff);
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        float bs0 = 0.0f, bs1 = 0.0f, xsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = __ldg(&xf4[g]);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            uint32_t v0 = __ldg(&q0[g]) >> shift;
            uint32_t v1 = __ldg(&q1[g]) >> shift;
            bs0 += (float)(v0 & 0x0Fu) * xv.x + (float)((v0 >> 8) & 0x0Fu) * xv.y
                 + (float)((v0 >> 16) & 0x0Fu) * xv.z + (float)((v0 >> 24) & 0x0Fu) * xv.w;
            bs1 += (float)(v1 & 0x0Fu) * xv.x + (float)((v1 >> 8) & 0x0Fu) * xv.y
                 + (float)((v1 >> 16) & 0x0Fu) * xv.z + (float)((v1 >> 24) & 0x0Fu) * xv.w;
        }
        sum0 += dl0 * bs0 - ml0 * xsum;
        sum1 += dl1 * bs1 - ml1 * xsum;
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
    }
}

// 2-row-tiled exact FP32 Q5_K: loads float4 activations ONCE across 2 rows (zero Q8_1 noise).
__global__ void k_matvec_q5_k_wpr_r2(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 2;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        size_t boff = (size_t)bi * 176;
        size_t qhoff = boff + 16;
        size_t qsoff = boff + 48 + (sb >> 1) * 32;
        int shift = (sb & 1) ? 4 : 0;

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        uint32_t dm0 = *reinterpret_cast<const uint32_t*>(b0);
        uint32_t dm1 = *reinterpret_cast<const uint32_t*>(b1);
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_dev(sb, b0 + 4, &sc0, &m0);
        get_scale_min_k4_dev(sb, b1 + 4, &sc1, &m1);
        uint16_t hd0 = (uint16_t)dm0, hm0 = (uint16_t)(dm0 >> 16);
        uint16_t hd1 = (uint16_t)dm1, hm1 = (uint16_t)(dm1 >> 16);
        float dl0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * (float)sc0;
        float ml0 = __half2float(*reinterpret_cast<const __half*>(&hm0)) * (float)m0;
        float dl1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * (float)sc1;
        float ml1 = __half2float(*reinterpret_cast<const __half*>(&hm1)) * (float)m1;

        const uint32_t* h0 = reinterpret_cast<const uint32_t*>(r0 + qhoff);
        const uint32_t* h1 = reinterpret_cast<const uint32_t*>(r1 + qhoff);
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qsoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qsoff);
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        float bs0 = 0.0f, bs1 = 0.0f, xsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = __ldg(&xf4[g]);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            uint32_t u0 = ((__ldg(&q0[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h0[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u1 = ((__ldg(&q1[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h1[g]) >> sb) & 0x01010101u) << 4);
            bs0 += (float)(u0 & 0xFFu) * xv.x + (float)((u0 >> 8) & 0xFFu) * xv.y
                 + (float)((u0 >> 16) & 0xFFu) * xv.z + (float)(u0 >> 24) * xv.w;
            bs1 += (float)(u1 & 0xFFu) * xv.x + (float)((u1 >> 8) & 0xFFu) * xv.y
                 + (float)((u1 >> 16) & 0xFFu) * xv.z + (float)(u1 >> 24) * xv.w;
        }
        sum0 += dl0 * bs0 - ml0 * xsum;
        sum1 += dl1 * bs1 - ml1 * xsum;
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
    }
}

// 2-row-tiled exact FP32 Q6_K: loads float4 activations ONCE across 2 rows (zero Q8_1 noise).
__global__ void k_matvec_q6_k_wpr_r2(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 2;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int half_idx = sb >> 2;
        int q_idx = sb & 3;
        size_t boff = (size_t)bi * 210;
        size_t qloff = boff + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
        size_t qhoff = boff + 128 + half_idx * 32;
        size_t scoff = boff + 192 + half_idx * 8 + q_idx * 2;
        int ql_shift = (q_idx >= 2) ? 4 : 0;
        int qh_shift = q_idx * 2;

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        uint16_t hd0 = (uint16_t)b0[208] | ((uint16_t)b0[209] << 8);
        uint16_t hd1 = (uint16_t)b1[208] | ((uint16_t)b1[209] << 8);
        float d0 = __half2float(*reinterpret_cast<const __half*>(&hd0));
        float d1 = __half2float(*reinterpret_cast<const __half*>(&hd1));
        const int8_t* sc0 = reinterpret_cast<const int8_t*>(r0 + scoff);
        const int8_t* sc1 = reinterpret_cast<const int8_t*>(r1 + scoff);
        const uint8_t* ql0 = r0 + qloff;
        const uint8_t* qh0 = r0 + qhoff;
        const uint8_t* ql1 = r1 + qloff;
        const uint8_t* qh1 = r1 + qhoff;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);

        float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = __ldg(&xf4[g]);
            int l = g * 4;
            int q00 = ((int)(((ql0[l] >> ql_shift) & 0x0Fu) | (((qh0[l] >> qh_shift) & 3u) << 4))) - 32;
            int q01 = ((int)(((ql0[l+1] >> ql_shift) & 0x0Fu) | (((qh0[l+1] >> qh_shift) & 3u) << 4))) - 32;
            int q02 = ((int)(((ql0[l+2] >> ql_shift) & 0x0Fu) | (((qh0[l+2] >> qh_shift) & 3u) << 4))) - 32;
            int q03 = ((int)(((ql0[l+3] >> ql_shift) & 0x0Fu) | (((qh0[l+3] >> qh_shift) & 3u) << 4))) - 32;
            int q10 = ((int)(((ql1[l] >> ql_shift) & 0x0Fu) | (((qh1[l] >> qh_shift) & 3u) << 4))) - 32;
            int q11 = ((int)(((ql1[l+1] >> ql_shift) & 0x0Fu) | (((qh1[l+1] >> qh_shift) & 3u) << 4))) - 32;
            int q12 = ((int)(((ql1[l+2] >> ql_shift) & 0x0Fu) | (((qh1[l+2] >> qh_shift) & 3u) << 4))) - 32;
            int q13 = ((int)(((ql1[l+3] >> ql_shift) & 0x0Fu) | (((qh1[l+3] >> qh_shift) & 3u) << 4))) - 32;
            float p0 = (float)q00 * xv.x + (float)q01 * xv.y + (float)q02 * xv.z + (float)q03 * xv.w;
            float p1 = (float)q10 * xv.x + (float)q11 * xv.y + (float)q12 * xv.z + (float)q13 * xv.w;
            if (g < 4) { a0_lo += p0; a1_lo += p1; } else { a0_hi += p0; a1_hi += p1; }
        }
        sum0 += d0 * ((float)sc0[0] * a0_lo + (float)sc0[1] * a0_hi);
        sum1 += d1 * ((float)sc1[0] * a1_lo + (float)sc1[1] * a1_hi);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
    }
}

extern "C" int airtier_cuda_matvec_q4_k_dp4a_dev(const void* d_w, const float* d_x, float* d_out, int rows, int cols);
extern "C" int airtier_cuda_matvec_q5_k_dp4a_dev(const void* d_w, const float* d_x, float* d_out, int rows, int cols);
extern "C" int airtier_cuda_matvec_q6_k_dp4a_dev(const void* d_w, const float* d_x, float* d_out, int rows, int cols);

int airtier_cuda_matvec_q4_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 1024) {
        k_matvec_q4_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q4_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q5_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 1024) {
        k_matvec_q5_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q5_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q6_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 1024) {
        k_matvec_q6_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q6_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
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

// ---- Device-resident kernels (no host round-trip) ------------------------------

typedef enum {
    GGML_F32 = 0, GGML_Q8_0 = 1, GGML_Q4_K = 2, GGML_Q5_K = 3, GGML_Q6_K = 4, GGML_Q2_0 = 5,
    GGML_IQ2_XXS = 6, GGML_IQ2_XS = 7, GGML_IQ1_S = 8, GGML_IQ2_S = 9, GGML_MXFP4 = 10, GGML_IQ4_XS = 11
} GgmlTypeTy;

// Exact warp-per-row IQ2_XXS (256 elems / 66 bytes per block, float4 x + 4-row tile when rows>=4).
__global__ void k_matvec_iq2_xxs_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 66;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    bool v1 = (r_base + 1) < rows, v2 = (r_base + 2) < rows, v3 = (r_base + 3) < rows;
    const uint8_t* row0 = w + (size_t)r_base * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    const uint8_t* row2 = row1 + row_bytes;
    const uint8_t* row3 = row2 + row_bytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const float4* xp4 = x4 + ((size_t)bi * 64 + ib * 8);
        float4 xv[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) xv[l] = xp4[l];

        #define IQ2XXS_ACC(ROW, SUM) do { \
            const uint8_t* b = (ROW) + (size_t)bi * 66; \
            uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8); \
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d)); \
            const uint8_t* qsub = b + 2 + ib * 8; \
            uint32_t aux1 = (uint32_t)qsub[4] | ((uint32_t)qsub[5] << 8) \
                          | ((uint32_t)qsub[6] << 16) | ((uint32_t)qsub[7] << 24); \
            float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f; \
            float sacc = 0.0f; \
            _Pragma("unroll") \
            for (int l = 0; l < 4; ++l) { \
                uint64_t g = __ldg(&c_iq2xxs_grid[qsub[l]]); \
                uint8_t signs = __ldg(&c_ksigns_iq2xs[(aux1 >> (7 * l)) & 0x7Fu]); \
                float4 a = xv[l * 2]; \
                float4 c = xv[l * 2 + 1]; \
                sacc += (((signs & 1u) ? -1.0f : 1.0f) * (float)((g      ) & 0xFFu)) * a.x; \
                sacc += (((signs & 2u) ? -1.0f : 1.0f) * (float)((g >>  8) & 0xFFu)) * a.y; \
                sacc += (((signs & 4u) ? -1.0f : 1.0f) * (float)((g >> 16) & 0xFFu)) * a.z; \
                sacc += (((signs & 8u) ? -1.0f : 1.0f) * (float)((g >> 24) & 0xFFu)) * a.w; \
                sacc += (((signs & 16u)? -1.0f : 1.0f) * (float)((g >> 32) & 0xFFu)) * c.x; \
                sacc += (((signs & 32u)? -1.0f : 1.0f) * (float)((g >> 40) & 0xFFu)) * c.y; \
                sacc += (((signs & 64u)? -1.0f : 1.0f) * (float)((g >> 48) & 0xFFu)) * c.z; \
                sacc += (((signs & 128u)?-1.0f : 1.0f) * (float)((g >> 56) & 0xFFu)) * c.w; \
            } \
            (SUM) += db * sacc; \
        } while (0)

        IQ2XXS_ACC(row0, sum0);
        if (v1) IQ2XXS_ACC(row1, sum1);
        if (v2) IQ2XXS_ACC(row2, sum2);
        if (v3) IQ2XXS_ACC(row3, sum3);
        #undef IQ2XXS_ACC
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (v1) out[r_base + 1] = sum1;
        if (v2) out[r_base + 2] = sum2;
        if (v3) out[r_base + 3] = sum3;
    }
}

// Exact warp-per-row IQ2_XXS (256 elems / 66 bytes per block, constant-cache codebook).
__global__ void k_matvec_iq2_xxs_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 66;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 66;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qsub = b + 2 + ib * 8;
        uint32_t aux1 = (uint32_t)qsub[4] | ((uint32_t)qsub[5] << 8)
                      | ((uint32_t)qsub[6] << 16) | ((uint32_t)qsub[7] << 24);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const float* xp = x + (size_t)bi * 256 + ib * 32;
        float sacc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g = __ldg(&c_iq2xxs_grid[qsub[l]]);
            uint8_t signs = __ldg(&c_ksigns_iq2xs[(aux1 >> (7 * l)) & 0x7Fu]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float)((g >> (j * 8)) & 0xFFu);
                float sv = ((signs >> j) & 1u) ? -mag : mag;
                sacc += sv * xp[l * 8 + j];
            }
        }
        sum += db * sacc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Exact 4-row-tiled IQ2_XS (256 elems / 74 bytes per block, float4 x reuse across 4 rows).
__global__ void k_matvec_iq2_xs_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 74;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    bool v1 = (r_base + 1) < rows, v2 = (r_base + 2) < rows, v3 = (r_base + 3) < rows;
    const uint8_t* row0 = w + (size_t)r_base * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    const uint8_t* row2 = row1 + row_bytes;
    const uint8_t* row3 = row2 + row_bytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const float4* xp4 = x4 + ((size_t)bi * 64 + ib * 8);
        float4 xv[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) xv[l] = xp4[l];

        #define IQ2XS_ACC(ROW, SUM) do { \
            const uint8_t* b = (ROW) + (size_t)bi * 74; \
            uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8); \
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d)); \
            uint8_t sc = b[66 + ib]; \
            float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f; \
            float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f; \
            const uint8_t* qsub = b + 2 + ib * 8; \
            float s0 = 0.0f, s1 = 0.0f; \
            _Pragma("unroll") \
            for (int l = 0; l < 4; ++l) { \
                uint16_t q16 = (uint16_t)qsub[l * 2] | ((uint16_t)qsub[l * 2 + 1] << 8); \
                uint64_t g = __ldg(&c_iq2xs_grid[q16 & 0x1FFu]); \
                uint8_t signs = __ldg(&c_ksigns_iq2xs[q16 >> 9]); \
                float4 a = xv[l * 2]; \
                float4 c = xv[l * 2 + 1]; \
                float ls = 0.0f; \
                ls += (((signs & 1u) ? -1.0f : 1.0f) * (float)((g      ) & 0xFFu)) * a.x; \
                ls += (((signs & 2u) ? -1.0f : 1.0f) * (float)((g >>  8) & 0xFFu)) * a.y; \
                ls += (((signs & 4u) ? -1.0f : 1.0f) * (float)((g >> 16) & 0xFFu)) * a.z; \
                ls += (((signs & 8u) ? -1.0f : 1.0f) * (float)((g >> 24) & 0xFFu)) * a.w; \
                ls += (((signs & 16u)? -1.0f : 1.0f) * (float)((g >> 32) & 0xFFu)) * c.x; \
                ls += (((signs & 32u)? -1.0f : 1.0f) * (float)((g >> 40) & 0xFFu)) * c.y; \
                ls += (((signs & 64u)? -1.0f : 1.0f) * (float)((g >> 48) & 0xFFu)) * c.z; \
                ls += (((signs & 128u)?-1.0f : 1.0f) * (float)((g >> 56) & 0xFFu)) * c.w; \
                if (l < 2) s0 += ls; else s1 += ls; \
            } \
            (SUM) += db0 * s0 + db1 * s1; \
        } while (0)

        IQ2XS_ACC(row0, sum0);
        if (v1) IQ2XS_ACC(row1, sum1);
        if (v2) IQ2XS_ACC(row2, sum2);
        if (v3) IQ2XS_ACC(row3, sum3);
        #undef IQ2XS_ACC
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (v1) out[r_base + 1] = sum1;
        if (v2) out[r_base + 2] = sum2;
        if (v3) out[r_base + 3] = sum3;
    }
}

// Exact warp-per-row IQ2_XS (256 elems / 74 bytes per block, constant-cache codebook).
__global__ void k_matvec_iq2_xs_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 74;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 74;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        uint8_t sc = b[66 + ib];
        float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const uint8_t* qsub = b + 2 + ib * 8;
        const float* xp = x + (size_t)bi * 256 + ib * 32;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint16_t q16 = (uint16_t)qsub[l * 2] | ((uint16_t)qsub[l * 2 + 1] << 8);
            uint64_t g = __ldg(&c_iq2xs_grid[q16 & 0x1FFu]);
            uint8_t signs = __ldg(&c_ksigns_iq2xs[q16 >> 9]);
            float ls = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float)((g >> (j * 8)) & 0xFFu);
                float sv = ((signs >> j) & 1u) ? -mag : mag;
                ls += sv * xp[l * 8 + j];
            }
            if (l < 2) s0 += ls; else s1 += ls;
        }
        sum += db0 * s0 + db1 * s1;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Exact 4-row-tiled IQ1_S (256 elems / 50 bytes per block, float4 x reuse across 4 rows).
__global__ void k_matvec_iq1_s_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 50;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    bool v1 = (r_base + 1) < rows, v2 = (r_base + 2) < rows, v3 = (r_base + 3) < rows;
    const uint8_t* row0 = w + (size_t)r_base * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    const uint8_t* row2 = row1 + row_bytes;
    const uint8_t* row3 = row2 + row_bytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const float4* xp4 = x4 + ((size_t)bi * 64 + ib * 8);
        float4 xv[8];
        float sx = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            xv[l] = xp4[l];
            sx += (xv[l].x + xv[l].y) + (xv[l].z + xv[l].w);
        }

        #define IQ1S_ACC(ROW, SUM) do { \
            const uint8_t* b = (ROW) + (size_t)bi * 50; \
            uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8); \
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d)); \
            const uint8_t* qs = b + 2 + ib * 4; \
            uint16_t qhi = (uint16_t)b[34 + ib * 2] | ((uint16_t)b[35 + ib * 2] << 8); \
            float dl = d * (float)(2 * ((qhi >> 12) & 7u) + 1); \
            float delta = (qhi & 0x8000u) ? -0.125f : 0.125f; \
            float sg = 0.0f; \
            _Pragma("unroll") \
            for (int l = 0; l < 4; ++l) { \
                uint32_t g_idx = (uint32_t)qs[l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8); \
                uint64_t g = __ldg(&c_iq1s_grid[g_idx]); \
                float4 a = xv[l * 2]; \
                float4 c = xv[l * 2 + 1]; \
                sg += (float)(int8_t)((g      ) & 0xFFu) * a.x; \
                sg += (float)(int8_t)((g >>  8) & 0xFFu) * a.y; \
                sg += (float)(int8_t)((g >> 16) & 0xFFu) * a.z; \
                sg += (float)(int8_t)((g >> 24) & 0xFFu) * a.w; \
                sg += (float)(int8_t)((g >> 32) & 0xFFu) * c.x; \
                sg += (float)(int8_t)((g >> 40) & 0xFFu) * c.y; \
                sg += (float)(int8_t)((g >> 48) & 0xFFu) * c.z; \
                sg += (float)(int8_t)((g >> 56) & 0xFFu) * c.w; \
            } \
            (SUM) += dl * (sg + delta * sx); \
        } while (0)

        IQ1S_ACC(row0, sum0);
        if (v1) IQ1S_ACC(row1, sum1);
        if (v2) IQ1S_ACC(row2, sum2);
        if (v3) IQ1S_ACC(row3, sum3);
        #undef IQ1S_ACC
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (v1) out[r_base + 1] = sum1;
        if (v2) out[r_base + 2] = sum2;
        if (v3) out[r_base + 3] = sum3;
    }
}

// Exact warp-per-row IQ1_S (256 elems / 50 bytes per block, factored delta * sum(x)).
__global__ void k_matvec_iq1_s_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 50;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 50;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qs = b + 2 + ib * 4;
        uint16_t qhi = (uint16_t)b[34 + ib * 2] | ((uint16_t)b[35 + ib * 2] << 8);
        float dl = d * (float)(2 * ((qhi >> 12) & 7u) + 1);
        float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
        const float* xp = x + (size_t)bi * 256 + ib * 32;
        float sg = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t g_idx = (uint32_t)qs[l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8);
            uint64_t g = __ldg(&c_iq1s_grid[g_idx]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int8_t gv = (int8_t)((g >> (j * 8)) & 0xFFu);
                float xv = xp[l * 8 + j];
                sg += (float)gv * xv;
                sx += xv;
            }
        }
        sum += dl * (sg + delta * sx);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Exact 4-row-tiled IQ2_S (256 elems / 82 bytes per block, float4 x reuse across 4 rows).
__global__ void k_matvec_iq2_s_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 82;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    bool v1 = (r_base + 1) < rows, v2 = (r_base + 2) < rows, v3 = (r_base + 3) < rows;
    const uint8_t* row0 = w + (size_t)r_base * row_bytes;
    const uint8_t* row1 = row0 + row_bytes;
    const uint8_t* row2 = row1 + row_bytes;
    const uint8_t* row3 = row2 + row_bytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const float4* xp4 = x4 + ((size_t)bi * 64 + ib * 8);
        float4 xv[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) xv[l] = xp4[l];

        #define IQ2S_ACC(ROW, SUM) do { \
            const uint8_t* b = (ROW) + (size_t)bi * 82; \
            uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8); \
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d)); \
            const uint8_t* qs = b + 2 + ib * 4; \
            const uint8_t* signs_sub = b + 34 + ib * 4; \
            int qhi = (int)b[66 + ib]; \
            uint8_t sc = b[74 + ib]; \
            float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f; \
            float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f; \
            float s0 = 0.0f, s1 = 0.0f; \
            _Pragma("unroll") \
            for (int l = 0; l < 4; ++l) { \
                int g_idx = (int)qs[l] | ((qhi << (8 - 2 * l)) & 0x300); \
                uint64_t g = __ldg(&c_iq2s_grid[g_idx]); \
                uint8_t signs = signs_sub[l]; \
                float4 a = xv[l * 2]; \
                float4 c = xv[l * 2 + 1]; \
                float ls = 0.0f; \
                ls += (((signs & 1u) ? -1.0f : 1.0f) * (float)((g      ) & 0xFFu)) * a.x; \
                ls += (((signs & 2u) ? -1.0f : 1.0f) * (float)((g >>  8) & 0xFFu)) * a.y; \
                ls += (((signs & 4u) ? -1.0f : 1.0f) * (float)((g >> 16) & 0xFFu)) * a.z; \
                ls += (((signs & 8u) ? -1.0f : 1.0f) * (float)((g >> 24) & 0xFFu)) * a.w; \
                ls += (((signs & 16u)? -1.0f : 1.0f) * (float)((g >> 32) & 0xFFu)) * c.x; \
                ls += (((signs & 32u)? -1.0f : 1.0f) * (float)((g >> 40) & 0xFFu)) * c.y; \
                ls += (((signs & 64u)? -1.0f : 1.0f) * (float)((g >> 48) & 0xFFu)) * c.z; \
                ls += (((signs & 128u)?-1.0f : 1.0f) * (float)((g >> 56) & 0xFFu)) * c.w; \
                if (l < 2) s0 += ls; else s1 += ls; \
            } \
            (SUM) += db0 * s0 + db1 * s1; \
        } while (0)

        IQ2S_ACC(row0, sum0);
        if (v1) IQ2S_ACC(row1, sum1);
        if (v2) IQ2S_ACC(row2, sum2);
        if (v3) IQ2S_ACC(row3, sum3);
        #undef IQ2S_ACC
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (v1) out[r_base + 1] = sum1;
        if (v2) out[r_base + 2] = sum2;
        if (v3) out[r_base + 3] = sum3;
    }
}

// Exact warp-per-row IQ2_S (256 elems / 82 bytes per block, __ldg read-only codebook).
__global__ void k_matvec_iq2_s_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 82;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 82;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qs = b + 2 + ib * 4;
        const uint8_t* signs_sub = b + 34 + ib * 4;
        int qhi = (int)b[66 + ib];
        uint8_t sc = b[74 + ib];
        float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const float* xp = x + (size_t)bi * 256 + ib * 32;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g_idx = (int)qs[l] | ((qhi << (8 - 2 * l)) & 0x300);
            uint64_t g = __ldg(&c_iq2s_grid[g_idx]);
            uint8_t signs = signs_sub[l];
            float ls = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float)((g >> (j * 8)) & 0xFFu);
                float sv = ((signs >> j) & 1u) ? -mag : mag;
                ls += sv * xp[l * 8 + j];
            }
            if (l < 2) s0 += ls; else s1 += ls;
        }
        sum += db0 * s0 + db1 * s1;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Exact warp-per-row MXFP4 (32 elems / 17 bytes per block, E8M0 scale + doubled E2M1 LUT).
__device__ const int8_t c_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

__device__ __forceinline__ float e8m0_to_f32_half_dev(uint8_t e) {
    uint32_t bits = (e < 2u) ? (0x00200000u << e) : (((uint32_t)e - 1u) << 23);
    return __uint_as_float(bits);
}

__global__ void k_matvec_mxfp4_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 17;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* b = row + (size_t)bi * 17;
        float d = e8m0_to_f32_half_dev(b[0]);
        const uint8_t* qs = b + 1;
        const float* xp = x + (size_t)bi * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            bsum += (float)c_kvalues_mxfp4[q & 0x0Fu] * xp[j]
                  + (float)c_kvalues_mxfp4[q >> 4] * xp[j + 16];
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Exact warp-per-row IQ4_XS (256 elems / 136 bytes per block, non-linear 4-bit LUT).
__device__ const int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__global__ void k_matvec_iq4_xs_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 136;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 136;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        uint8_t ls = (uint8_t)(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
        float dl = d * (float)((int)ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        const float* xp = x + (size_t)bi * 256 + ib * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            bsum += (float)c_kvalues_iq4nl[q & 0x0Fu] * xp[j]
                  + (float)c_kvalues_iq4nl[q >> 4] * xp[j + 16];
        }
        sum += dl * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

__device__ __forceinline__ float warp_reduce_sum_dev(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Per-head RMSNorm (one warp per head; warp-shuffle broadcast, zero shared memory or __syncthreads).
__global__ void k_rmsnorm_per_head_dev(float* x, const float* w, int head_dim, int n_heads, float eps) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + warp;
    if (h >= n_heads) return;
    float* head = x + (size_t)h * head_dim;
    float sum = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = head[i];
        sum += v * v;
    }
    sum = warp_reduce_sum_dev(sum);
    float inv = rsqrtf(sum / (float)head_dim + eps);
    inv = __shfl_sync(0xffffffff, inv, 0);
    for (int i = lane; i < head_dim; i += 32) {
        head[i] *= inv * w[i];
    }
}

// RoPE (one warp per head, even/odd pairs).
__global__ void k_rope_wpr_dev(float* qk, int head_dim, int pos, float theta_base, int n_heads) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + warp;
    if (h >= n_heads) return;
    float* head = qk + (size_t)h * head_dim;
    for (int i = lane; i < head_dim; i += 32) {
        if (i + 1 >= head_dim) break;
        float freq = powf(theta_base, -(float)i / (float)head_dim);
        float angle = (float)pos * freq;
        float s = sinf(angle), c = cosf(angle);
        float x0 = head[i];
        float x1 = head[i + 1];
        head[i]     = x0 * c - x1 * s;
        head[i + 1] = x0 * s + x1 * c;
    }
}

// Elementwise dst += src.
__global__ void k_vec_add_dev(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Q2_0 matvec kernels (block-per-row and warp-per-row).
// Exact llama.cpp-prism layout: QK2_0 = 64 elems / 18 bytes: f16 scale `d` at [0..2],
// packed 2-bit codes at [2..18] (4 per byte, LSB first), signed value = ((int)q - 1) * d.
__global__ void k_matvec_q2_0(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 64;
    size_t row_bytes = (size_t)num_blocks * 18;
    const uint8_t* row = w + (size_t)r * row_bytes;

    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int bi = tid; bi < num_blocks; bi += blockDim.x) {
        const uint8_t* b = row + (size_t)bi * 18;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qs = b + 2;
        const float* xb = x + (size_t)bi * 64;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t qb = qs[j];
            float q0 = (float)((int)(qb & 0x03u) - 1);
            float q1 = (float)((int)((qb >> 2) & 0x03u) - 1);
            float q2 = (float)((int)((qb >> 4) & 0x03u) - 1);
            float q3 = (float)((int)((qb >> 6) & 0x03u) - 1);
            bsum += q0 * xb[j * 4]
                  + q1 * xb[j * 4 + 1]
                  + q2 * xb[j * 4 + 2]
                  + q3 * xb[j * 4 + 3];
        }
        sum += d * bsum;
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

__global__ void k_matvec_q2_0_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 64;
    size_t row_bytes = (size_t)num_blocks * 18;
    const uint8_t* row = w + (size_t)r * row_bytes;

    // Coalesced per-warp tile staging (32 blocks = 576 bytes = 288 uint16_t = 9 uint16_t/lane).
    // Turns 18B-strided uncoalesced byte loads into sequential coalesced 16/32-bit bursts!
    __shared__ __align__(16) uint8_t s_row[4][576];
    uint8_t* sb = s_row[warp];

    float sum = 0.0f;
    for (int base = 0; base < num_blocks; base += 32) {
        int cnt = num_blocks - base;
        if (cnt > 32) cnt = 32;
        int tile_bytes = cnt * 18;
        const uint8_t* src = row + (size_t)base * 18;
        if ((tile_bytes & 3) == 0 && (((uintptr_t)src) & 3) == 0) {
            int n32 = tile_bytes >> 2;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(sb);
            for (int i = lane; i < n32; i += 32) {
                d32[i] = __ldg(&s32[i]);
            }
        } else {
            int n16 = tile_bytes >> 1;
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
            uint16_t* d16 = reinterpret_cast<uint16_t*>(sb);
            for (int i = lane; i < n16; i += 32) {
                d16[i] = __ldg(&s16[i]);
            }
        }
        __syncwarp();

        if (lane < cnt) {
            const uint8_t* b = sb + lane * 18;
            uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
            const uint8_t* qs = b + 2;
            const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)(base + lane) * 64);
            float bsum = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t qw = (uint32_t)qs[g * 4]
                            | ((uint32_t)qs[g * 4 + 1] << 8)
                            | ((uint32_t)qs[g * 4 + 2] << 16)
                            | ((uint32_t)qs[g * 4 + 3] << 24);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 xv = __ldg(&xf4[g * 4 + k]);
                    uint32_t qb = (qw >> (k * 8)) & 0xFFu;
                    bsum += (float)(qb & 3u) * xv.x
                          + (float)((qb >> 2) & 3u) * xv.y
                          + (float)((qb >> 4) & 3u) * xv.z
                          + (float)((qb >> 6) & 3u) * xv.w;
                    xsum += (xv.x + xv.y) + (xv.z + xv.w);
                }
            }
            sum += d * (bsum - xsum);
        }
        __syncwarp();
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Fast on-GPU Q8_1 quantization (group 64) for Q2_0 __dp4a matvec.
// 1 block of 64 threads per 64-element block.
__global__ void k_quant_q8_64(const float* x, int32_t* q8_packed, float* ds, int32_t* qsums, int num_blocks) {
    int bi = blockIdx.x;
    if (bi >= num_blocks) return;
    int tid = threadIdx.x; // 0..63
    float val = x[(size_t)bi * 64 + tid];
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_amax[2];
    if ((tid & 31) == 0) s_amax[tid >> 5] = amax;
    __syncthreads();
    amax = fmaxf(s_amax[0], s_amax[1]);
    float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    // Pack 4 int8 values per uint32 via warp shuffle.
    int32_t sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    __shared__ int32_t s_sum[2];
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __shared__ int8_t s_q[64];
    s_q[tid] = (int8_t)q;
    __syncthreads();
    if (tid < 16) {
        uint8_t q0 = (uint8_t)s_q[tid * 4];
        uint8_t q1 = (uint8_t)s_q[tid * 4 + 1];
        uint8_t q2 = (uint8_t)s_q[tid * 4 + 2];
        uint8_t q3 = (uint8_t)s_q[tid * 4 + 3];
        q8_packed[(size_t)bi * 16 + tid] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (tid == 0) {
        ds[bi] = d;
        qsums[bi] = s_sum[0] + s_sum[1];
    }
}

// 4-row-tiled Q2_0 x Q8_1 __dp4a kernel: coalesced uint16/uint32 staging or direct __ldg,
// loads q8_packed/ds/qsums ONCE and reuses across 4 output rows simultaneously!
// 1 warp (32 lanes) computes 4 rows; 4 warps/block = 16 rows/block.
// Each lane handles a distinct 64-elem block `bi = lane, lane+32, ...`.
__global__ void k_matvec_q2_0_dp4a_r4(
    const uint8_t* w,
    const int32_t* q8_packed,
    const float* ds,
    const int32_t* qsums,
    float* out,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 64;
    size_t row_bytes = (size_t)num_blocks * 18;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;

    for (int bi = lane; bi < num_blocks; bi += 32) {
        float d8 = __ldg(&ds[bi]);
        int32_t qs_sum = __ldg(&qsums[bi]);
        const int32_t* qp = q8_packed + (size_t)bi * 16;

        // Preload 16 packed int32 activations into registers once for all 4 rows.
        int32_t xv[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) xv[j] = __ldg(&qp[j]);

        const uint16_t* b0 = reinterpret_cast<const uint16_t*>(r0 + (size_t)bi * 18);
        const uint16_t* b1 = reinterpret_cast<const uint16_t*>(r1 + (size_t)bi * 18);
        const uint16_t* b2 = reinterpret_cast<const uint16_t*>(r2 + (size_t)bi * 18);
        const uint16_t* b3 = reinterpret_cast<const uint16_t*>(r3 + (size_t)bi * 18);

        uint16_t hd0 = __ldg(&b0[0]), hd1 = __ldg(&b1[0]), hd2 = __ldg(&b2[0]), hd3 = __ldg(&b3[0]);
        float d0 = __half2float(*reinterpret_cast<const __half*>(&hd0));
        float d1 = __half2float(*reinterpret_cast<const __half*>(&hd1));
        float d2 = __half2float(*reinterpret_cast<const __half*>(&hd2));
        float d3 = __half2float(*reinterpret_cast<const __half*>(&hd3));

        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint16_t w0 = __ldg(&b0[1 + g]);
            uint16_t w1 = __ldg(&b1[1 + g]);
            uint16_t w2 = __ldg(&b2[1 + g]);
            uint16_t w3 = __ldg(&b3[1 + g]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t c0 = (w0 >> (k * 8)) & 0xFFu;
                uint32_t c1 = (w1 >> (k * 8)) & 0xFFu;
                uint32_t c2 = (w2 >> (k * 8)) & 0xFFu;
                uint32_t c3 = (w3 >> (k * 8)) & 0xFFu;
                int32_t u0 = (int32_t)((c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24));
                int32_t u1 = (int32_t)((c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24));
                int32_t u2 = (int32_t)((c2 & 3u) | (((c2 >> 2) & 3u) << 8) | (((c2 >> 4) & 3u) << 16) | (((c2 >> 6) & 3u) << 24));
                int32_t u3 = (int32_t)((c3 & 3u) | (((c3 >> 2) & 3u) << 8) | (((c3 >> 4) & 3u) << 16) | (((c3 >> 6) & 3u) << 24));
                int32_t xw = xv[g * 2 + k];
                a0 = __dp4a(u0, xw, a0);
                a1 = __dp4a(u1, xw, a1);
                a2 = __dp4a(u2, xw, a2);
                a3 = __dp4a(u3, xw, a3);
            }
        }
        sum0 += d0 * d8 * (float)(a0 - qs_sum);
        sum1 += d1 * d8 * (float)(a1 - qs_sum);
        sum2 += d2 * d8 * (float)(a2 - qs_sum);
        sum3 += d3 * d8 * (float)(a3 - qs_sum);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

// Fast warp-per-block on-GPU Q8_1 quantization (group 32) for Q4_K / Q5_K / Q6_K __dp4a matvec.
// Zero __syncthreads(), zero shared memory — pure warp shuffles!
// Writes qsums_hi/lo (per 16 elems) so Q6_K gets exact 16-elem sums for free.
__global__ void k_quant_q8_32(
    const float* x,
    int32_t* q8_packed,
    float* ds,
    int32_t* qsums16,
    int num_blocks
) {
    int bi = blockIdx.x;
    if (bi >= num_blocks) return;
    int lane = threadIdx.x; // 0..31
    float val = x[(size_t)bi * 32 + lane];
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    // Pack 4 consecutive lanes into 1 int32_t via warp shuffle.
    uint32_t qb = (uint32_t)(uint8_t)q;
    int32_t p0 = (int32_t)__shfl_down_sync(0xFFFFFFFFu, qb, 0);
    int32_t p1 = (int32_t)__shfl_down_sync(0xFFFFFFFFu, qb, 1);
    int32_t p2 = (int32_t)__shfl_down_sync(0xFFFFFFFFu, qb, 2);
    int32_t p3 = (int32_t)__shfl_down_sync(0xFFFFFFFFu, qb, 3);
    if ((lane & 3) == 0) {
        q8_packed[(size_t)bi * 8 + (lane >> 2)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }

    // Separate 16-elem sums (lanes 0..15 and 16..31) in parallel.
    int32_t s16 = q;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s16 += __shfl_xor_sync(0xFFFFFFFFu, s16, off);
    }
    if (lane == 0) {
        ds[bi] = d;
        qsums16[bi * 2] = s16;
    }
    if (lane == 16) {
        qsums16[bi * 2 + 1] = s16;
    }
}

// 4-row-tiled Q4_K x Q8_1 __dp4a kernel: reuses x/q8 across 4 rows simultaneously.
__global__ void k_matvec_q4_k_dp4a_r4(
    const uint8_t* w,
    const int32_t* q8_packed,
    const float* ds,
    const int32_t* qsums16,
    float* out,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int shift = (sb & 1) ? 4 : 0;
        size_t boff = (size_t)bi * 144;
        size_t qoff = boff + 16 + (sb >> 1) * 32;

        float d8 = __ldg(&ds[si]);
        int32_t qs_sum = __ldg(&qsums16[si * 2]) + __ldg(&qsums16[si * 2 + 1]);
        const int32_t* qp = q8_packed + (size_t)si * 8;
        int32_t xv[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) xv[g] = __ldg(&qp[g]);

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        const uint8_t* b2 = r2 + boff;
        const uint8_t* b3 = r3 + boff;
        uint32_t dm0 = *reinterpret_cast<const uint32_t*>(b0);
        uint32_t dm1 = *reinterpret_cast<const uint32_t*>(b1);
        uint32_t dm2 = *reinterpret_cast<const uint32_t*>(b2);
        uint32_t dm3 = *reinterpret_cast<const uint32_t*>(b3);
        uint8_t sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(sb, b0 + 4, &sc0, &m0);
        get_scale_min_k4_dev(sb, b1 + 4, &sc1, &m1);
        get_scale_min_k4_dev(sb, b2 + 4, &sc2, &m2);
        get_scale_min_k4_dev(sb, b3 + 4, &sc3, &m3);
        uint16_t hd0 = (uint16_t)dm0, hm0 = (uint16_t)(dm0 >> 16);
        uint16_t hd1 = (uint16_t)dm1, hm1 = (uint16_t)(dm1 >> 16);
        uint16_t hd2 = (uint16_t)dm2, hm2 = (uint16_t)(dm2 >> 16);
        uint16_t hd3 = (uint16_t)dm3, hm3 = (uint16_t)(dm3 >> 16);
        float dl0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * (float)sc0;
        float ml0 = __half2float(*reinterpret_cast<const __half*>(&hm0)) * (float)m0;
        float dl1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * (float)sc1;
        float ml1 = __half2float(*reinterpret_cast<const __half*>(&hm1)) * (float)m1;
        float dl2 = __half2float(*reinterpret_cast<const __half*>(&hd2)) * (float)sc2;
        float ml2 = __half2float(*reinterpret_cast<const __half*>(&hm2)) * (float)m2;
        float dl3 = __half2float(*reinterpret_cast<const __half*>(&hd3)) * (float)sc3;
        float ml3 = __half2float(*reinterpret_cast<const __half*>(&hm3)) * (float)m3;

        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qoff);
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(r2 + qoff);
        const uint32_t* q3 = reinterpret_cast<const uint32_t*>(r3 + qoff);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int32_t xw = xv[g];
            a0 = __dp4a((int32_t)((__ldg(&q0[g]) >> shift) & 0x0F0F0F0Fu), xw, a0);
            a1 = __dp4a((int32_t)((__ldg(&q1[g]) >> shift) & 0x0F0F0F0Fu), xw, a1);
            a2 = __dp4a((int32_t)((__ldg(&q2[g]) >> shift) & 0x0F0F0F0Fu), xw, a2);
            a3 = __dp4a((int32_t)((__ldg(&q3[g]) >> shift) & 0x0F0F0F0Fu), xw, a3);
        }
        sum0 += d8 * (dl0 * (float)a0 - ml0 * (float)qs_sum);
        sum1 += d8 * (dl1 * (float)a1 - ml1 * (float)qs_sum);
        sum2 += d8 * (dl2 * (float)a2 - ml2 * (float)qs_sum);
        sum3 += d8 * (dl3 * (float)a3 - ml3 * (float)qs_sum);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

// 4-row-tiled Q5_K x Q8_1 __dp4a kernel.
__global__ void k_matvec_q5_k_dp4a_r4(
    const uint8_t* w,
    const int32_t* q8_packed,
    const float* ds,
    const int32_t* qsums16,
    float* out,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int shift = (sb & 1) ? 4 : 0;
        size_t boff = (size_t)bi * 176;
        size_t qhoff = boff + 16;
        size_t qsoff = boff + 48 + (sb >> 1) * 32;

        float d8 = __ldg(&ds[si]);
        int32_t qs_sum = __ldg(&qsums16[si * 2]) + __ldg(&qsums16[si * 2 + 1]);
        const int32_t* qp = q8_packed + (size_t)si * 8;
        int32_t xv[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) xv[g] = __ldg(&qp[g]);

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        const uint8_t* b2 = r2 + boff;
        const uint8_t* b3 = r3 + boff;
        uint32_t dm0 = *reinterpret_cast<const uint32_t*>(b0);
        uint32_t dm1 = *reinterpret_cast<const uint32_t*>(b1);
        uint32_t dm2 = *reinterpret_cast<const uint32_t*>(b2);
        uint32_t dm3 = *reinterpret_cast<const uint32_t*>(b3);
        uint8_t sc0, m0, sc1, m1, sc2, m2, sc3, m3;
        get_scale_min_k4_dev(sb, b0 + 4, &sc0, &m0);
        get_scale_min_k4_dev(sb, b1 + 4, &sc1, &m1);
        get_scale_min_k4_dev(sb, b2 + 4, &sc2, &m2);
        get_scale_min_k4_dev(sb, b3 + 4, &sc3, &m3);
        uint16_t hd0 = (uint16_t)dm0, hm0 = (uint16_t)(dm0 >> 16);
        uint16_t hd1 = (uint16_t)dm1, hm1 = (uint16_t)(dm1 >> 16);
        uint16_t hd2 = (uint16_t)dm2, hm2 = (uint16_t)(dm2 >> 16);
        uint16_t hd3 = (uint16_t)dm3, hm3 = (uint16_t)(dm3 >> 16);
        float dl0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * (float)sc0;
        float ml0 = __half2float(*reinterpret_cast<const __half*>(&hm0)) * (float)m0;
        float dl1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * (float)sc1;
        float ml1 = __half2float(*reinterpret_cast<const __half*>(&hm1)) * (float)m1;
        float dl2 = __half2float(*reinterpret_cast<const __half*>(&hd2)) * (float)sc2;
        float ml2 = __half2float(*reinterpret_cast<const __half*>(&hm2)) * (float)m2;
        float dl3 = __half2float(*reinterpret_cast<const __half*>(&hd3)) * (float)sc3;
        float ml3 = __half2float(*reinterpret_cast<const __half*>(&hm3)) * (float)m3;

        const uint32_t* h0 = reinterpret_cast<const uint32_t*>(r0 + qhoff);
        const uint32_t* h1 = reinterpret_cast<const uint32_t*>(r1 + qhoff);
        const uint32_t* h2 = reinterpret_cast<const uint32_t*>(r2 + qhoff);
        const uint32_t* h3 = reinterpret_cast<const uint32_t*>(r3 + qhoff);
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qsoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qsoff);
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(r2 + qsoff);
        const uint32_t* q3 = reinterpret_cast<const uint32_t*>(r3 + qsoff);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int32_t xw = xv[g];
            uint32_t u0 = ((__ldg(&q0[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h0[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u1 = ((__ldg(&q1[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h1[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u2 = ((__ldg(&q2[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h2[g]) >> sb) & 0x01010101u) << 4);
            uint32_t u3 = ((__ldg(&q3[g]) >> shift) & 0x0F0F0F0Fu) | (((__ldg(&h3[g]) >> sb) & 0x01010101u) << 4);
            a0 = __dp4a((int32_t)u0, xw, a0);
            a1 = __dp4a((int32_t)u1, xw, a1);
            a2 = __dp4a((int32_t)u2, xw, a2);
            a3 = __dp4a((int32_t)u3, xw, a3);
        }
        sum0 += d8 * (dl0 * (float)a0 - ml0 * (float)qs_sum);
        sum1 += d8 * (dl1 * (float)a1 - ml1 * (float)qs_sum);
        sum2 += d8 * (dl2 * (float)a2 - ml2 * (float)qs_sum);
        sum3 += d8 * (dl3 * (float)a3 - ml3 * (float)qs_sum);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

// Persistent device scratch for Q8_1 quantization (allocated lazily once).
static int32_t* g_q8_packed = nullptr;
static float*   g_q8_ds = nullptr;
static int32_t* g_q8_sums = nullptr;
static int      g_q8_blocks_cap = 0;

static inline bool ensure_q8_scratch(int num_blocks) {
    if (num_blocks <= g_q8_blocks_cap) return true;
    int32_t* new_packed = nullptr;
    float*   new_ds = nullptr;
    int32_t* new_sums = nullptr;
    if (cudaMalloc(&new_packed, (size_t)num_blocks * 16 * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&new_ds,     (size_t)num_blocks * sizeof(float)) != cudaSuccess) {
        cudaFree(new_packed);
        return false;
    }
    if (cudaMalloc(&new_sums,   (size_t)num_blocks * 2 * sizeof(int32_t)) != cudaSuccess) {
        cudaFree(new_packed);
        cudaFree(new_ds);
        return false;
    }
    if (g_stream) cudaStreamSynchronize(g_stream);
    if (g_q8_packed) cudaFree(g_q8_packed);
    if (g_q8_ds)     cudaFree(g_q8_ds);
    if (g_q8_sums)   cudaFree(g_q8_sums);
    g_q8_packed = new_packed;
    g_q8_ds = new_ds;
    g_q8_sums = new_sums;
    g_q8_blocks_cap = num_blocks;
    return true;
}

extern "C" int airtier_cuda_matvec_q4_k_dp4a_dev(
    const void* d_w, const float* d_x, float* d_out, int rows, int cols
) {
    int num_blocks = cols / 32;
    if (!ensure_q8_scratch(num_blocks)) return -1;
    k_quant_q8_32<<<num_blocks, 32, 0, g_stream>>>(d_x, g_q8_packed, g_q8_ds, g_q8_sums, num_blocks);
    int grid = (rows + 15) / 16;
    k_matvec_q4_k_dp4a_r4<<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, g_q8_packed, g_q8_ds, g_q8_sums, d_out, rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int airtier_cuda_matvec_q5_k_dp4a_dev(
    const void* d_w, const float* d_x, float* d_out, int rows, int cols
) {
    int num_blocks = cols / 32;
    if (!ensure_q8_scratch(num_blocks)) return -1;
    k_quant_q8_32<<<num_blocks, 32, 0, g_stream>>>(d_x, g_q8_packed, g_q8_ds, g_q8_sums, num_blocks);
    int grid = (rows + 15) / 16;
    k_matvec_q5_k_dp4a_r4<<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, g_q8_packed, g_q8_ds, g_q8_sums, d_out, rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// 4-row-tiled Q6_K x Q8_1 __dp4a kernel: reuses qsums16 already computed by k_quant_q8_32.
__global__ void k_matvec_q6_k_dp4a_r4(
    const uint8_t* w,
    const int32_t* q8_packed,
    const float* ds,
    const int32_t* qsums16,
    float* out,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int half_idx = sb >> 2;
        int q_idx = sb & 3;
        size_t boff = (size_t)bi * 210;
        size_t qloff = boff + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
        size_t qhoff = boff + 128 + half_idx * 32;
        size_t scoff = boff + 192 + half_idx * 8 + q_idx * 2;
        int ql_shift = (q_idx >= 2) ? 4 : 0;
        int qh_shift = q_idx * 2;

        float d8 = __ldg(&ds[si]);
        int32_t s_lo = __ldg(&qsums16[si * 2]) * 32;
        int32_t s_hi = __ldg(&qsums16[si * 2 + 1]) * 32;
        const int32_t* qp = q8_packed + (size_t)si * 8;
        int32_t xv[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) xv[g] = __ldg(&qp[g]);

        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        const uint8_t* b2 = r2 + boff;
        const uint8_t* b3 = r3 + boff;
        uint16_t hd0 = (uint16_t)b0[208] | ((uint16_t)b0[209] << 8);
        uint16_t hd1 = (uint16_t)b1[208] | ((uint16_t)b1[209] << 8);
        uint16_t hd2 = (uint16_t)b2[208] | ((uint16_t)b2[209] << 8);
        uint16_t hd3 = (uint16_t)b3[208] | ((uint16_t)b3[209] << 8);
        float d0 = __half2float(*reinterpret_cast<const __half*>(&hd0)) * d8;
        float d1 = __half2float(*reinterpret_cast<const __half*>(&hd1)) * d8;
        float d2 = __half2float(*reinterpret_cast<const __half*>(&hd2)) * d8;
        float d3 = __half2float(*reinterpret_cast<const __half*>(&hd3)) * d8;

        const int8_t* sc0 = reinterpret_cast<const int8_t*>(r0 + scoff);
        const int8_t* sc1 = reinterpret_cast<const int8_t*>(r1 + scoff);
        const int8_t* sc2 = reinterpret_cast<const int8_t*>(r2 + scoff);
        const int8_t* sc3 = reinterpret_cast<const int8_t*>(r3 + scoff);

        int32_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;
        int32_t a2_lo = 0, a2_hi = 0, a3_lo = 0, a3_hi = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int l = g * 4;
            int32_t xw = xv[g];
            uint32_t l0 = ((__ldg(&r0[qloff + l]) >> ql_shift) & 0x0Fu) | (((__ldg(&r0[qhoff + l]) >> qh_shift) & 3u) << 4)
                        | ((((__ldg(&r0[qloff + l + 1]) >> ql_shift) & 0x0Fu) | (((__ldg(&r0[qhoff + l + 1]) >> qh_shift) & 3u) << 4)) << 8)
                        | ((((__ldg(&r0[qloff + l + 2]) >> ql_shift) & 0x0Fu) | (((__ldg(&r0[qhoff + l + 2]) >> qh_shift) & 3u) << 4)) << 16)
                        | ((((__ldg(&r0[qloff + l + 3]) >> ql_shift) & 0x0Fu) | (((__ldg(&r0[qhoff + l + 3]) >> qh_shift) & 3u) << 4)) << 24);
            uint32_t l1 = ((__ldg(&r1[qloff + l]) >> ql_shift) & 0x0Fu) | (((__ldg(&r1[qhoff + l]) >> qh_shift) & 3u) << 4)
                        | ((((__ldg(&r1[qloff + l + 1]) >> ql_shift) & 0x0Fu) | (((__ldg(&r1[qhoff + l + 1]) >> qh_shift) & 3u) << 4)) << 8)
                        | ((((__ldg(&r1[qloff + l + 2]) >> ql_shift) & 0x0Fu) | (((__ldg(&r1[qhoff + l + 2]) >> qh_shift) & 3u) << 4)) << 16)
                        | ((((__ldg(&r1[qloff + l + 3]) >> ql_shift) & 0x0Fu) | (((__ldg(&r1[qhoff + l + 3]) >> qh_shift) & 3u) << 4)) << 24);
            uint32_t l2 = ((__ldg(&r2[qloff + l]) >> ql_shift) & 0x0Fu) | (((__ldg(&r2[qhoff + l]) >> qh_shift) & 3u) << 4)
                        | ((((__ldg(&r2[qloff + l + 1]) >> ql_shift) & 0x0Fu) | (((__ldg(&r2[qhoff + l + 1]) >> qh_shift) & 3u) << 4)) << 8)
                        | ((((__ldg(&r2[qloff + l + 2]) >> ql_shift) & 0x0Fu) | (((__ldg(&r2[qhoff + l + 2]) >> qh_shift) & 3u) << 4)) << 16)
                        | ((((__ldg(&r2[qloff + l + 3]) >> ql_shift) & 0x0Fu) | (((__ldg(&r2[qhoff + l + 3]) >> qh_shift) & 3u) << 4)) << 24);
            uint32_t l3 = ((__ldg(&r3[qloff + l]) >> ql_shift) & 0x0Fu) | (((__ldg(&r3[qhoff + l]) >> qh_shift) & 3u) << 4)
                        | ((((__ldg(&r3[qloff + l + 1]) >> ql_shift) & 0x0Fu) | (((__ldg(&r3[qhoff + l + 1]) >> qh_shift) & 3u) << 4)) << 8)
                        | ((((__ldg(&r3[qloff + l + 2]) >> ql_shift) & 0x0Fu) | (((__ldg(&r3[qhoff + l + 2]) >> qh_shift) & 3u) << 4)) << 16)
                        | ((((__ldg(&r3[qloff + l + 3]) >> ql_shift) & 0x0Fu) | (((__ldg(&r3[qhoff + l + 3]) >> qh_shift) & 3u) << 4)) << 24);
            if (g < 4) {
                a0_lo = __dp4a((int32_t)l0, xw, a0_lo);
                a1_lo = __dp4a((int32_t)l1, xw, a1_lo);
                a2_lo = __dp4a((int32_t)l2, xw, a2_lo);
                a3_lo = __dp4a((int32_t)l3, xw, a3_lo);
            } else {
                a0_hi = __dp4a((int32_t)l0, xw, a0_hi);
                a1_hi = __dp4a((int32_t)l1, xw, a1_hi);
                a2_hi = __dp4a((int32_t)l2, xw, a2_hi);
                a3_hi = __dp4a((int32_t)l3, xw, a3_hi);
            }
        }
        sum0 += d0 * ((float)sc0[0] * (float)(a0_lo - s_lo) + (float)sc0[1] * (float)(a0_hi - s_hi));
        sum1 += d1 * ((float)sc1[0] * (float)(a1_lo - s_lo) + (float)sc1[1] * (float)(a1_hi - s_hi));
        sum2 += d2 * ((float)sc2[0] * (float)(a2_lo - s_lo) + (float)sc2[1] * (float)(a2_hi - s_hi));
        sum3 += d3 * ((float)sc3[0] * (float)(a3_lo - s_lo) + (float)sc3[1] * (float)(a3_hi - s_hi));
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    sum2 = warp_reduce_sum(sum2);
    sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < rows) out[r_base + 1] = sum1;
        if (r_base + 2 < rows) out[r_base + 2] = sum2;
        if (r_base + 3 < rows) out[r_base + 3] = sum3;
    }
}

extern "C" int airtier_cuda_matvec_q6_k_dp4a_dev(
    const void* d_w, const float* d_x, float* d_out, int rows, int cols
) {
    int num_blocks = cols / 32;
    if (!ensure_q8_scratch(num_blocks)) return -1;
    k_quant_q8_32<<<num_blocks, 32, 0, g_stream>>>(d_x, g_q8_packed, g_q8_ds, g_q8_sums, num_blocks);
    int grid = (rows + 15) / 16;
    k_matvec_q6_k_dp4a_r4<<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, g_q8_packed, g_q8_ds, g_q8_sums, d_out, rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int airtier_cuda_matvec_q2_0_dp4a_dev(
    const void* d_w, const float* d_x, float* d_out, int rows, int cols
) {
    int num_blocks = cols / 64;
    if (!ensure_q8_scratch(num_blocks)) return -1;
    k_quant_q8_64<<<num_blocks, 64, 0, g_stream>>>(d_x, g_q8_packed, g_q8_ds, g_q8_sums, num_blocks);
    int grid = (rows + 15) / 16;
    k_matvec_q2_0_dp4a_r4<<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, g_q8_packed, g_q8_ds, g_q8_sums, d_out, rows, cols);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Coalesced Q2_0 x Q8_1 __dp4a: 1 warp loads 32 blocks (576B) sequentially via uint32_t
// or uint16_t? Actually test r4 above first!
int airtier_cuda_h2d_async(void* d_dst, const float* h_src, size_t bytes) {
    ensure_stream_and_pinned(bytes, 0);
    memcpy(g_h_x, h_src, bytes);
    return cudaMemcpyAsync(d_dst, g_h_x, bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess ? 0 : -1;
}

int airtier_cuda_d2h_sync(const void* d_src, float* h_dst, size_t bytes) {
    ensure_stream_and_pinned(0, bytes);
    if (cudaMemcpyAsync(g_h_out, d_src, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -2;
    memcpy(h_dst, g_h_out, bytes);
    return 0;
}

// Matvec against already-resident device weights with device-resident x/out (no host round-trip).
int airtier_cuda_matvec_dev_no_host(const void* d_w, int ty_code, void* d_x, void* d_out, int rows, int cols) {
    if (ty_code == GGML_IQ2_XXS) {
        k_matvec_iq2_xxs_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_IQ2_XS) {
        k_matvec_iq2_xs_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_IQ1_S) {
        k_matvec_iq1_s_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_IQ2_S) {
        k_matvec_iq2_s_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_MXFP4) {
        k_matvec_mxfp4_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_IQ4_XS) {
        k_matvec_iq4_xs_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_Q2_0 && rows >= 1024) {
        return airtier_cuda_matvec_q2_0_dp4a_dev(d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (rows >= 1024 && (ty_code == GGML_Q4_K || ty_code == GGML_Q5_K || ty_code == GGML_Q6_K)) {
        switch (ty_code) {
            case GGML_Q4_K: k_matvec_q4_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q5_K: k_matvec_q5_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q6_K: k_matvec_q6_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            default: return -1;
        }
    } else if (rows >= 512) {
        switch (ty_code) {
            case GGML_F32:  k_matvec_f32_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q8_0: k_matvec_q8_0_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q4_K: k_matvec_q4_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q5_K: k_matvec_q5_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q6_K: k_matvec_q6_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q2_0: k_matvec_q2_0_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            default: return -1;
        }
    } else {
        switch (ty_code) {
            case GGML_F32:  k_matvec_f32<<<rows, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q8_0: k_matvec_q8_0<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q4_K: k_matvec_q4_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q5_K: k_matvec_q5_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q6_K: k_matvec_q6_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q2_0: k_matvec_q2_0_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            default: return -1;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Device-resident RMSNorm (x,w,out all on device).
int airtier_cuda_rmsnorm_dev(const float* d_x, const float* d_w, float* d_out, int n, float eps) {
    k_rmsnorm<<<1, 256, 0, g_stream>>>(d_x, d_w, d_out, n, eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Device-resident SwiGLU.
int airtier_cuda_swiglu_dev(const float* d_gate, const float* d_up, float* d_out, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_swiglu<<<blocks, threads, 0, g_stream>>>(d_gate, d_up, d_out, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Device-resident RoPE.
int airtier_cuda_rope_dev(float* d_qk, int head_dim, int pos, float theta_base, int n_heads) {
    int threads = 256;
    int blocks = (n_heads + 3) / 4;
    k_rope_wpr_dev<<<blocks, threads, 0, g_stream>>>(d_qk, head_dim, pos, theta_base, n_heads);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Host->device upload wrapper.
void* airtier_cuda_upload_host(const void* h_src, size_t bytes) {
    return airtier_cuda_upload(h_src, bytes);
}

// Device->host download wrapper.
void airtier_cuda_download_host(const void* d_src, void* h_dst, size_t bytes) {
    if (!d_src || !h_dst) return;
    if (g_stream) cudaStreamSynchronize(g_stream);
    cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost);
}

// Free VRAM query.
size_t airtier_cuda_free_bytes() {
    size_t free = 0, total = 0;
    cudaMemGetInfo(&free, &total);
    return free;
}

// Total VRAM query (bytes).
size_t airtier_cuda_total_bytes() {
    size_t free = 0, total = 0;
    cudaMemGetInfo(&free, &total);
    return total;
}

// Fused device-resident layer forward. All activations stay on device except the single
// H2D upload of `x` and `attn_out` and the single D2H download of the result.
int airtier_cuda_matvec_dev_no_host(const void* d_w, int ty_code, void* d_x, void* d_out, int rows, int cols);
int airtier_cuda_layer_forward_dev(
    const void* d_attn_q, const void* d_attn_k, const void* d_attn_v, const void* d_attn_out_w,
    const void* d_ffn_gate, const void* d_ffn_up, const void* d_ffn_down,
    int ty_q, int ty_k, int ty_v, int ty_attn_out,
    int ty_ffn_gate, int ty_ffn_up, int ty_ffn_down,
    const float* d_attn_norm_w, const float* d_ffn_norm_w,
    const float* d_attn_q_norm_w, const float* d_attn_k_norm_w,
    const float* d_post_attn_norm_w, const float* d_post_ffn_norm_w,
    int has_qk_norm, int has_post_attn_norm, int has_post_ffn_norm,
    float* d_x, float* d_x_norm, float* d_q, float* d_k, float* d_v,
    float* d_attn_out_buf, float* d_proj_out, float* d_gate, float* d_up, float* d_act,
    int dim, int q_dim, int kv_dim, int ffn_dim,
    int head_dim, int n_heads, int n_kv_heads,
    int pos, float theta_base, float rms_norm_eps, float post_norm_eps,
    int layer, int seq_len
) {
    // 1. RMSNorm(x) -> x_norm
    if (d_attn_norm_w == nullptr || airtier_cuda_rmsnorm_dev(d_x, d_attn_norm_w, d_x_norm, dim, rms_norm_eps) != 0) return -1;

    // 2. Q/K/V matvecs (device)
    if (airtier_cuda_matvec_dev_no_host(d_attn_q, ty_q, d_x_norm, d_q, q_dim, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_attn_k, ty_k, d_x_norm, d_k, kv_dim, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_attn_v, ty_v, d_x_norm, d_v, kv_dim, dim) != 0) return -1;

    // 3. Q/K norm (optional) - per-head RMSNorm
    if (has_qk_norm != 0 && d_attn_q_norm_w != nullptr) {
        int blocks = (n_heads + 3) / 4;
        k_rmsnorm_per_head_dev<<<blocks, 256, 0, g_stream>>>(d_q, d_attn_q_norm_w, head_dim, n_heads, rms_norm_eps);
    }
    if (has_qk_norm != 0 && d_attn_k_norm_w != nullptr) {
        int blocks = (n_kv_heads + 3) / 4;
        k_rmsnorm_per_head_dev<<<blocks, 256, 0, g_stream>>>(d_k, d_attn_k_norm_w, head_dim, n_kv_heads, rms_norm_eps);
    }

    // 4. RoPE(q, k)
    if (airtier_cuda_rope_dev(d_q, head_dim, pos, theta_base, n_heads) != 0) return -1;
    if (airtier_cuda_rope_dev(d_k, head_dim, pos, theta_base, n_kv_heads) != 0) return -1;

    // 5. attn_out (CPU-computed by caller) is in d_attn_out_buf; matvec -> proj_out
    if (airtier_cuda_matvec_dev_no_host(d_attn_out_w, ty_attn_out, d_attn_out_buf, d_proj_out, dim, q_dim) != 0) return -1;

    // 6. Post-attention norm + residual
    if (has_post_attn_norm != 0 && d_post_attn_norm_w != nullptr) {
        airtier_cuda_rmsnorm_dev(d_proj_out, d_post_attn_norm_w, d_proj_out, dim, post_norm_eps);
    }
    k_vec_add_dev<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_x, d_proj_out, dim);

    // 7. RMSNorm(x) -> x_norm (FFN)
    if (d_ffn_norm_w == nullptr || airtier_cuda_rmsnorm_dev(d_x, d_ffn_norm_w, d_x_norm, dim, rms_norm_eps) != 0) return -1;

    // 8. FFN gate/up matvecs
    if (airtier_cuda_matvec_dev_no_host(d_ffn_gate, ty_ffn_gate, d_x_norm, d_gate, ffn_dim, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_ffn_up, ty_ffn_up, d_x_norm, d_up, ffn_dim, dim) != 0) return -1;

    // 9. SwiGLU
    if (airtier_cuda_swiglu_dev(d_gate, d_up, d_act, ffn_dim) != 0) return -1;

    // 10. FFN down matvec
    if (airtier_cuda_matvec_dev_no_host(d_ffn_down, ty_ffn_down, d_act, d_proj_out, dim, ffn_dim) != 0) return -1;

    // 11. Post-FFN norm + residual
    if (has_post_ffn_norm != 0 && d_post_ffn_norm_w != nullptr) {
        airtier_cuda_rmsnorm_dev(d_proj_out, d_post_ffn_norm_w, d_proj_out, dim, post_norm_eps);
    }
    k_vec_add_dev<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_x, d_proj_out, dim);

    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    return 0;
}

// ============================================================================
// Mamba2 SSM Selective Scan (inference step - one token at a time)
// ============================================================================

// Per-element SSM step: h = exp(dt * A) * h + dt * B * x_conv
// y = C * h + D * x_conv
// out = y * z (gated)
// Each thread handles one state dimension within one group.
__global__ void k_mamba2_ssm_step(
    const float* __restrict__ A,      // [state_size] - diagonal A (shared across groups)
    const float* __restrict__ D,      // [state_size] - skip connection (shared across groups)
    const float* __restrict__ C,      // [state_size] - output projection (shared across groups)
    const float* __restrict__ dt,     // [n_groups * state_size] - delta per group/state
    const float* __restrict__ B,      // [n_groups * state_size] - input projection
    const float* __restrict__ x_conv, // [n_groups * state_size] - conv1d output
    float* __restrict__ h,            // [n_groups * state_size] - SSM state (in/out)
    const float* __restrict__ z,      // [n_groups * state_size] - gate (optional, may be null)
    float* __restrict__ out,          // [n_groups * state_size] - final output
    int state_size,
    int n_groups
) {
    int g = blockIdx.x;
    int n = threadIdx.x;
    if (g >= n_groups || n >= state_size) return;

    int idx = g * state_size + n;

    float a = A[n];
    float d = D[n];
    float c = C[n];
    float delta = dt[idx];
    float b = B[idx];
    float x = x_conv[idx];

    // Discretize: A_bar = exp(dt * A)
    float a_bar = expf(delta * a);

    // SSM recurrence: h = A_bar * h + dt * B * x_conv
    float h_prev = h[idx];
    float h_new = a_bar * h_prev + delta * b * x;
    h[idx] = h_new;

    // Output: y = C * h + D * x_conv
    float y = c * h_new + d * x;

    // Gate: out = y * z (if z provided)
    if (z != nullptr) {
        out[idx] = y * z[idx];
    } else {
        out[idx] = y;
    }
}

// FFI wrapper for Mamba2 SSM step
int airtier_cuda_mamba2_ssm_step(
    const float* A, const float* D, const float* C,
    const float* dt, const float* B, const float* x_conv,
    float* h, const float* z, float* out,
    int state_size, int n_groups
) {
    dim3 grid(n_groups);
    dim3 block(state_size);
    if (state_size > 1024) {
        return -1; // state_size too large for single block
    }
    k_mamba2_ssm_step<<<grid, block, 0, g_stream>>>(
        A, D, C, dt, B, x_conv, h, z, out, state_size, n_groups
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Mamba2 Conv1D: depthwise 1D convolution along sequence dimension
// For inference: x_conv[t] = sum_{k=0}^{K-1} w[k] * x[t-k]
// State: conv_state[K-1, d_ssm] holds previous K-1 inputs
__global__ void k_mamba2_conv1d_step(
    const float* __restrict__ weight,   // [conv_kernel, d_ssm]
    const float* __restrict__ x,        // [d_ssm] - current input
    float* __restrict__ conv_state,     // [conv_kernel - 1, d_ssm] - state (in/out)
    float* __restrict__ x_conv,         // [d_ssm] - output
    int conv_kernel,
    int d_ssm
) {
    int d = threadIdx.x;
    if (d >= d_ssm) return;

    float acc = 0.0f;
    int w_idx = d; // weight[0, d] contributes to current x[d]

    // weight[0] * x[t] (current input)
    acc += weight[d] * x[d];

    // weight[k] * conv_state[k-1, d] for k = 1..conv_kernel-1
    for (int k = 1; k < conv_kernel; k++) {
        acc += weight[k * d_ssm + d] * conv_state[(k - 1) * d_ssm + d];
    }

    x_conv[d] = acc;

    // Update conv_state: shift left, insert new x at position conv_kernel-2
    // conv_state[k, d] = conv_state[k+1, d] for k = 0..conv_kernel-3
    // conv_state[conv_kernel-2, d] = x[d]
    for (int k = 0; k < conv_kernel - 2; k++) {
        conv_state[k * d_ssm + d] = conv_state[(k + 1) * d_ssm + d];
    }
    if (conv_kernel >= 2) {
        conv_state[(conv_kernel - 2) * d_ssm + d] = x[d];
    }
}

// FFI wrapper for Mamba2 Conv1D step
int airtier_cuda_mamba2_conv1d_step(
    const float* weight, const float* x,
    float* conv_state, float* x_conv,
    int conv_kernel, int d_ssm
) {
    if (d_ssm > 1024) return -1;
    k_mamba2_conv1d_step<<<1, d_ssm, 0, g_stream>>>(
        weight, x, conv_state, x_conv, conv_kernel, d_ssm
    );
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Exact NemoChonk clipped ReLU^2: (16 * tanh(max(x, 0) / 16))^2.
__global__ void k_relu2_tanh16_dev(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = x[i];
    if (r <= 0.0f) {
        x[i] = 0.0f;
    } else if (r >= 96.0f) {
        x[i] = 256.0f;
    } else {
        float c = 16.0f * tanhf(r * (1.0f / 16.0f));
        x[i] = c * c;
    }
}

// Launch shared expert + ALL VRAM-resident routed experts in a SINGLE H2D / SINGLE D2H / SINGLE sync.
// Layout:
//   d_x        : [shexp_norm(dim), latent_in(latent_dim)]
//   d_proj_out : [sh_out(dim),     gpu_eo(n_exp * latent_dim)]
//   d_act      : scratch of max(sh_len, exp_ffn) floats
int airtier_cuda_moe_shared_and_experts(
    const void* d_sh_up, int ty_sh_up,
    const void* d_sh_dn, int ty_sh_dn,
    int sh_len, int dim,
    const float* h_shexp_norm, float* h_sh_out,
    int n_exp,
    const void* const* d_up_ptrs, int ty_up,
    const void* const* d_dn_ptrs, int ty_dn,
    int exp_ffn, int latent_dim,
    const float* h_latent_in, float* h_gpu_eo,
    float* d_x, float* d_proj_out, float* d_act
) {
    size_t in_floats = (sh_len > 0 ? (size_t)dim : 0) + (n_exp > 0 ? (size_t)latent_dim : 0);
    size_t out_floats = (sh_len > 0 ? (size_t)dim : 0) + (n_exp > 0 ? (size_t)n_exp * (size_t)latent_dim : 0);
    if (in_floats == 0 || out_floats == 0) return 0;
    size_t in_bytes = in_floats * sizeof(float);
    size_t out_bytes = out_floats * sizeof(float);
    ensure_stream_and_pinned(in_bytes, out_bytes);

    size_t h_off = 0;
    if (sh_len > 0) {
        memcpy(g_h_x + h_off, h_shexp_norm, (size_t)dim * sizeof(float));
        h_off += (size_t)dim;
    }
    if (n_exp > 0) {
        memcpy(g_h_x + h_off, h_latent_in, (size_t)latent_dim * sizeof(float));
    }
    if (cudaMemcpyAsync(d_x, g_h_x, in_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;

    float* d_sh_in = d_x;
    float* d_lat_in = d_x + (sh_len > 0 ? (size_t)dim : 0);
    float* d_sh_out = d_proj_out;
    float* d_eo_base = d_proj_out + (sh_len > 0 ? (size_t)dim : 0);

    if (sh_len > 0 && d_sh_up != nullptr && d_sh_dn != nullptr) {
        if (airtier_cuda_matvec_dev_no_host(d_sh_up, ty_sh_up, d_sh_in, d_act, sh_len, dim) != 0) return -1;
        k_relu2_tanh16_dev<<<(sh_len + 255) / 256, 256, 0, g_stream>>>(d_act, sh_len);
        if (airtier_cuda_matvec_dev_no_host(d_sh_dn, ty_sh_dn, d_act, d_sh_out, dim, sh_len) != 0) return -1;
    }
    for (int g = 0; g < n_exp; ++g) {
        if (airtier_cuda_matvec_dev_no_host(d_up_ptrs[g], ty_up, d_lat_in, d_act, exp_ffn, latent_dim) != 0) return -1;
        k_relu2_tanh16_dev<<<(exp_ffn + 255) / 256, 256, 0, g_stream>>>(d_act, exp_ffn);
        if (airtier_cuda_matvec_dev_no_host(d_dn_ptrs[g], ty_dn, d_act, d_eo_base + (size_t)g * (size_t)latent_dim, latent_dim, exp_ffn) != 0) return -1;
    }

    if (cudaMemcpyAsync(g_h_out, d_proj_out, out_bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -2;

    size_t o_off = 0;
    if (sh_len > 0) {
        memcpy(h_sh_out, g_h_out + o_off, (size_t)dim * sizeof(float));
        o_off += (size_t)dim;
    }
    if (n_exp > 0) {
        memcpy(h_gpu_eo, g_h_out + o_off, (size_t)n_exp * (size_t)latent_dim * sizeof(float));
    }
    return 0;
}

} // extern "C" (templates require C++ linkage)

// ============================================================================
// Batched multi-X warp-per-row kernels (reads each weight byte ONCE for NB<=8!)
// xs_p layout (when cols % 4 == 0): interleaved float4 [cols/4, nb, 4] so all
// `nb` tokens for the same 4 weight columns sit in ONE cache line!
// Compile-time template<NB> keeps accumulators 100% in registers (zero spill!).
// out layout: [nb, rows] row-major
// ============================================================================

template <int NB>
__global__ void k_matmul_f32_wpr_t(const float* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const float* row = w + (size_t)r * cols;
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    if ((cols & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* xs4 = reinterpret_cast<const float4*>(xs);
        int c4_end = cols >> 2;
        for (int c4 = lane; c4 < c4_end; c4 += 32) {
            float4 wv = row4[c4];
            const float4* xp = xs4 + (size_t)c4 * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 xv = __ldg(&xp[m]);
                sum[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            float wv = row[c];
            #pragma unroll
            for (int m = 0; m < NB; ++m) sum[m] += wv * xs[(size_t)m * cols + c];
        }
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_q8_0_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* blk = row + (size_t)bi * 34;
        uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        const float4* xb = xs4 + (size_t)bi * 8 * NB;
        float bsum[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float q0 = (float)q[g * 4 + 0];
            float q1 = (float)q[g * 4 + 1];
            float q2 = (float)q[g * 4 + 2];
            float q3 = (float)q[g * 4 + 3];
            const float4* xp = xb + g * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 xv = __ldg(&xp[m]);
                bsum[m] += q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += d * bsum[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_q4_k_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        const uint8_t* b = row + (size_t)bi * 144;
        uint32_t d_dm = *reinterpret_cast<const uint32_t*>(b);
        uint16_t raw_d = (uint16_t)(d_dm & 0xFFFFu);
        uint16_t raw_dm = (uint16_t)(d_dm >> 16);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        uint8_t sc, msc;
        get_scale_min_k4_dev(sb, b + 4, &sc, &msc);
        float dl = d * (float)sc;
        float ml = dmin * (float)msc;
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(b + 16 + (sb >> 1) * 32);
        int shift = (sb & 1) ? 4 : 0;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float bsum[NB], xsum[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { bsum[m] = 0.0f; xsum[m] = 0.0f; }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qv = q32[g] >> shift;
            float q0 = (float)(qv & 0x0Fu);
            float q1 = (float)((qv >> 8) & 0x0Fu);
            float q2 = (float)((qv >> 16) & 0x0Fu);
            float q3 = (float)((qv >> 24) & 0x0Fu);
            const float4* xp = xb + g * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 xv = __ldg(&xp[m]);
                bsum[m] += q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
                xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += dl * bsum[m] - ml * xsum[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_q5_k_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 176;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        const uint8_t* b = row + (size_t)bi * 176;
        uint32_t d_dm = *reinterpret_cast<const uint32_t*>(b);
        uint16_t raw_d = (uint16_t)(d_dm & 0xFFFFu);
        uint16_t raw_dm = (uint16_t)(d_dm >> 16);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        uint8_t sc, msc;
        get_scale_min_k4_dev(sb, b + 4, &sc, &msc);
        float dl = d * (float)sc;
        float ml = dmin * (float)msc;
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(b + 16);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(b + 48 + (sb >> 1) * 32);
        int shift = (sb & 1) ? 4 : 0;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float bsum[NB], xsum[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { bsum[m] = 0.0f; xsum[m] = 0.0f; }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qv = qs32[g] >> shift;
            uint32_t hv = qh32[g] >> sb;
            float q0 = (float)((qv & 0x0Fu) | ((hv & 1u) << 4));
            float q1 = (float)(((qv >> 8) & 0x0Fu) | (((hv >> 8) & 1u) << 4));
            float q2 = (float)(((qv >> 16) & 0x0Fu) | (((hv >> 16) & 1u) << 4));
            float q3 = (float)(((qv >> 24) & 0x0Fu) | (((hv >> 24) & 1u) << 4));
            const float4* xp = xb + g * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 xv = __ldg(&xp[m]);
                bsum[m] += q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
                xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += dl * bsum[m] - ml * xsum[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_q6_k_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 210;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int half_idx = sb >> 2;
        int q_idx = sb & 3;
        const uint8_t* b = row + (size_t)bi * 210;
        const uint8_t* ql = b + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + half_idx * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + half_idx * 8 + q_idx * 2;
        uint16_t raw_d = (uint16_t)b[208] | ((uint16_t)b[209] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dsc0 = d * (float)sc[0];
        float dsc1 = d * (float)sc[1];
        int ql_shift = (q_idx >= 2) ? 4 : 0;
        int qh_shift = q_idx * 2;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float s0[NB], s1[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int l = g * 4;
            float q00 = (float)((int)((((ql[l] >> ql_shift) & 0x0Fu) | (((qh[l] >> qh_shift) & 3u) << 4))) - 32);
            float q01 = (float)((int)((((ql[l+1] >> ql_shift) & 0x0Fu) | (((qh[l+1] >> qh_shift) & 3u) << 4))) - 32);
            float q02 = (float)((int)((((ql[l+2] >> ql_shift) & 0x0Fu) | (((qh[l+2] >> qh_shift) & 3u) << 4))) - 32);
            float q03 = (float)((int)((((ql[l+3] >> ql_shift) & 0x0Fu) | (((qh[l+3] >> qh_shift) & 3u) << 4))) - 32);
            float q10 = (float)((int)((((ql[l+16] >> ql_shift) & 0x0Fu) | (((qh[l+16] >> qh_shift) & 3u) << 4))) - 32);
            float q11 = (float)((int)((((ql[l+17] >> ql_shift) & 0x0Fu) | (((qh[l+17] >> qh_shift) & 3u) << 4))) - 32);
            float q12 = (float)((int)((((ql[l+18] >> ql_shift) & 0x0Fu) | (((qh[l+18] >> qh_shift) & 3u) << 4))) - 32);
            float q13 = (float)((int)((((ql[l+19] >> ql_shift) & 0x0Fu) | (((qh[l+19] >> qh_shift) & 3u) << 4))) - 32);
            const float4* xp0 = xb + g * NB;
            const float4* xp1 = xb + (g + 4) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                s0[m] += q00 * x0.x + q01 * x0.y + q02 * x0.z + q03 * x0.w;
                s1[m] += q10 * x1.x + q11 * x1.y + q12 * x1.z + q13 * x1.w;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += dsc0 * s0[m] + dsc1 * s1[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_iq2_xxs_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 66;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 66;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qsub = b + 2 + ib * 8;
        uint32_t aux1 = (uint32_t)qsub[4] | ((uint32_t)qsub[5] << 8)
                      | ((uint32_t)qsub[6] << 16) | ((uint32_t)qsub[7] << 24);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float sacc[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) sacc[m] = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g = __ldg(&c_iq2xxs_grid[qsub[l]]);
            uint8_t signs = __ldg(&c_ksigns_iq2xs[(aux1 >> (7 * l)) & 0x7Fu]);
            float wv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float)((g >> (j * 8)) & 0xFFu);
                wv[j] = ((signs >> j) & 1u) ? -mag : mag;
            }
            const float4* xp0 = xb + (l * 2) * NB;
            const float4* xp1 = xb + (l * 2 + 1) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                sacc[m] += wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
                         + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += db * sacc[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_iq2_xs_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 74;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 74;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        uint8_t sc = b[66 + ib];
        float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const uint8_t* qsub = b + 2 + ib * 8;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float s0[NB], s1[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint16_t q16 = (uint16_t)qsub[l * 2] | ((uint16_t)qsub[l * 2 + 1] << 8);
            uint64_t g = __ldg(&c_iq2xs_grid[q16 & 0x1FFu]);
            uint8_t signs = __ldg(&c_ksigns_iq2xs[q16 >> 9]);
            float wv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float)((g >> (j * 8)) & 0xFFu);
                wv[j] = ((signs >> j) & 1u) ? -mag : mag;
            }
            const float4* xp0 = xb + (l * 2) * NB;
            const float4* xp1 = xb + (l * 2 + 1) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                float v = wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
                        + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
                if (l < 2) s0[m] += v; else s1[m] += v;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += db0 * s0[m] + db1 * s1[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_iq2_s_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 82;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 82;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qs = b + 2 + ib * 4;
        const uint8_t* signs_sub = b + 34 + ib * 4;
        int qhi = (int)b[66 + ib];
        uint8_t sc = b[74 + ib];
        float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float s0[NB], s1[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g_idx = (int)qs[l] | ((qhi << (8 - 2 * l)) & 0x300);
            uint64_t g = __ldg(&c_iq2s_grid[g_idx]);
            uint8_t signs = signs_sub[l];
            float wv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float)((g >> (j * 8)) & 0xFFu);
                wv[j] = ((signs >> j) & 1u) ? -mag : mag;
            }
            const float4* xp0 = xb + (l * 2) * NB;
            const float4* xp1 = xb + (l * 2 + 1) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                float v = wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
                        + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
                if (l < 2) s0[m] += v; else s1[m] += v;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += db0 * s0[m] + db1 * s1[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_iq1_s_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 50;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 50;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const uint8_t* qs = b + 2 + ib * 4;
        uint16_t qhi = (uint16_t)b[34 + ib * 2] | ((uint16_t)b[35 + ib * 2] << 8);
        float dl = d * (float)(2 * ((qhi >> 12) & 7u) + 1);
        float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float sg[NB], sx[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { sg[m] = 0.0f; sx[m] = 0.0f; }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t g_idx = (uint32_t)qs[l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8);
            uint64_t g = __ldg(&c_iq1s_grid[g_idx]);
            float wv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = (float)(int8_t)((g >> (j * 8)) & 0xFFu);
            const float4* xp0 = xb + (l * 2) * NB;
            const float4* xp1 = xb + (l * 2 + 1) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                sg[m] += wv[0]*x0.x + wv[1]*x0.y + wv[2]*x0.z + wv[3]*x0.w
                       + wv[4]*x1.x + wv[5]*x1.y + wv[6]*x1.z + wv[7]*x1.w;
                sx[m] += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += dl * (sg[m] + delta * sx[m]);
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

// 4-row-tiled warp GEMM for Q4_K / Q5_K / Q6_K: each warp loads `xv` from L2 ONCE
// and reuses it across 4 output rows simultaneously -> 4x LESS L2 cache traffic!
// For `lm_head` (262144x3072, nb=8), cuts L2 reads from 25.2 GB -> 6.3 GB!
template <int NB>
__global__ void k_matmul_q4_k_r4_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[4][NB];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr)
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[rr][m] = 0.0f;

    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int shift = (sb & 1) ? 4 : 0;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float dl[4], ml[4];
        const uint32_t* q32_p[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int r = (r_base + rr < rows) ? (r_base + rr) : (rows - 1);
            const uint8_t* b = w + (size_t)r * row_bytes + (size_t)bi * 144;
            uint32_t d_dm = *reinterpret_cast<const uint32_t*>(b);
            uint16_t raw_d = (uint16_t)(d_dm & 0xFFFFu);
            uint16_t raw_dm = (uint16_t)(d_dm >> 16);
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
            float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
            uint8_t sc, msc;
            get_scale_min_k4_dev(sb, b + 4, &sc, &msc);
            dl[rr] = d * (float)sc;
            ml[rr] = dmin * (float)msc;
            q32_p[rr] = reinterpret_cast<const uint32_t*>(b + 16 + (sb >> 1) * 32);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qv[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) qv[rr] = q32_p[rr][g] >> shift;
            const float4* xp = xb + g * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 xv = __ldg(&xp[m]);
                float xsum_v = (xv.x + xv.y) + (xv.z + xv.w);
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    uint32_t q = qv[rr];
                    float b = (float)(q & 0x0Fu) * xv.x
                            + (float)((q >> 8) & 0x0Fu) * xv.y
                            + (float)((q >> 16) & 0x0Fu) * xv.z
                            + (float)((q >> 24) & 0x0Fu) * xv.w;
                    sum[rr][m] += dl[rr] * b - ml[rr] * xsum_v;
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int r = r_base + rr;
        if (r < rows) {
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float s = warp_reduce_sum(sum[rr][m]);
                if (lane == 0) out[(size_t)m * rows + r] = s;
            }
        }
    }
}

template <int NB>
__global__ void k_matmul_q5_k_r4_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 176;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[4][NB];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr)
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[rr][m] = 0.0f;

    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int shift = (sb & 1) ? 4 : 0;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float dl[4], ml[4];
        const uint32_t* qh32_p[4];
        const uint32_t* qs32_p[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int r = (r_base + rr < rows) ? (r_base + rr) : (rows - 1);
            const uint8_t* b = w + (size_t)r * row_bytes + (size_t)bi * 176;
            uint32_t d_dm = *reinterpret_cast<const uint32_t*>(b);
            uint16_t raw_d = (uint16_t)(d_dm & 0xFFFFu);
            uint16_t raw_dm = (uint16_t)(d_dm >> 16);
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
            float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
            uint8_t sc, msc;
            get_scale_min_k4_dev(sb, b + 4, &sc, &msc);
            dl[rr] = d * (float)sc;
            ml[rr] = dmin * (float)msc;
            qh32_p[rr] = reinterpret_cast<const uint32_t*>(b + 16);
            qs32_p[rr] = reinterpret_cast<const uint32_t*>(b + 48 + (sb >> 1) * 32);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t qv[4], hv[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                qv[rr] = qs32_p[rr][g] >> shift;
                hv[rr] = qh32_p[rr][g] >> sb;
            }
            const float4* xp = xb + g * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 xv = __ldg(&xp[m]);
                float xsum_v = (xv.x + xv.y) + (xv.z + xv.w);
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    uint32_t q = qv[rr];
                    uint32_t h = hv[rr];
                    float b = (float)((q & 0x0Fu) | ((h & 1u) << 4)) * xv.x
                            + (float)(((q >> 8) & 0x0Fu) | (((h >> 8) & 1u) << 4)) * xv.y
                            + (float)(((q >> 16) & 0x0Fu) | (((h >> 16) & 1u) << 4)) * xv.z
                            + (float)(((q >> 24) & 0x0Fu) | (((h >> 24) & 1u) << 4)) * xv.w;
                    sum[rr][m] += dl[rr] * b - ml[rr] * xsum_v;
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int r = r_base + rr;
        if (r < rows) {
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float s = warp_reduce_sum(sum[rr][m]);
                if (lane == 0) out[(size_t)m * rows + r] = s;
            }
        }
    }
}

template <int NB>
__global__ void k_matmul_q6_k_r4_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 210;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[4][NB];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr)
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[rr][m] = 0.0f;

    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int sb = si & 7;
        int half_idx = sb >> 2;
        int q_idx = sb & 3;
        int ql_shift = (q_idx >= 2) ? 4 : 0;
        int qh_shift = q_idx * 2;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float dsc0[4], dsc1[4];
        const uint8_t* ql_p[4];
        const uint8_t* qh_p[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int r = (r_base + rr < rows) ? (r_base + rr) : (rows - 1);
            const uint8_t* b = w + (size_t)r * row_bytes + (size_t)bi * 210;
            ql_p[rr] = b + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
            qh_p[rr] = b + 128 + half_idx * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + half_idx * 8 + q_idx * 2;
            uint16_t raw_d = (uint16_t)b[208] | ((uint16_t)b[209] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
            dsc0[rr] = d * (float)sc[0];
            dsc1[rr] = d * (float)sc[1];
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int l = g * 4;
            const float4* xp0 = xb + g * NB;
            const float4* xp1 = xb + (g + 4) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const uint8_t* ql = ql_p[rr];
                    const uint8_t* qh = qh_p[rr];
                    float s0 = (float)((int)(((ql[l]   >> ql_shift) & 0x0Fu) | (((qh[l]   >> qh_shift) & 3u) << 4)) - 32) * x0.x
                             + (float)((int)(((ql[l+1] >> ql_shift) & 0x0Fu) | (((qh[l+1] >> qh_shift) & 3u) << 4)) - 32) * x0.y
                             + (float)((int)(((ql[l+2] >> ql_shift) & 0x0Fu) | (((qh[l+2] >> qh_shift) & 3u) << 4)) - 32) * x0.z
                             + (float)((int)(((ql[l+3] >> ql_shift) & 0x0Fu) | (((qh[l+3] >> qh_shift) & 3u) << 4)) - 32) * x0.w;
                    float s1 = (float)((int)(((ql[l+16] >> ql_shift) & 0x0Fu) | (((qh[l+16] >> qh_shift) & 3u) << 4)) - 32) * x1.x
                             + (float)((int)(((ql[l+17] >> ql_shift) & 0x0Fu) | (((qh[l+17] >> qh_shift) & 3u) << 4)) - 32) * x1.y
                             + (float)((int)(((ql[l+18] >> ql_shift) & 0x0Fu) | (((qh[l+18] >> qh_shift) & 3u) << 4)) - 32) * x1.z
                             + (float)((int)(((ql[l+19] >> ql_shift) & 0x0Fu) | (((qh[l+19] >> qh_shift) & 3u) << 4)) - 32) * x1.w;
                    sum[rr][m] += dsc0[rr] * s0 + dsc1[rr] * s1;
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int r = r_base + rr;
        if (r < rows) {
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float s = warp_reduce_sum(sum[rr][m]);
                if (lane == 0) out[(size_t)m * rows + r] = s;
            }
        }
    }
}

template <int NB>
__global__ void k_matmul_mxfp4_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 17;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* b = row + (size_t)bi * 17;
        float d = e8m0_to_f32_half_dev(b[0]);
        const uint8_t* qs = b + 1;
        const float4* xb = xs4 + (size_t)bi * 8 * NB;
        float bsum[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j = g * 4;
            float q00 = (float)c_kvalues_mxfp4[qs[j]   & 0x0Fu];
            float q01 = (float)c_kvalues_mxfp4[qs[j+1] & 0x0Fu];
            float q02 = (float)c_kvalues_mxfp4[qs[j+2] & 0x0Fu];
            float q03 = (float)c_kvalues_mxfp4[qs[j+3] & 0x0Fu];
            float q10 = (float)c_kvalues_mxfp4[qs[j]   >> 4];
            float q11 = (float)c_kvalues_mxfp4[qs[j+1] >> 4];
            float q12 = (float)c_kvalues_mxfp4[qs[j+2] >> 4];
            float q13 = (float)c_kvalues_mxfp4[qs[j+3] >> 4];
            const float4* xp0 = xb + g * NB;
            const float4* xp1 = xb + (g + 4) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                bsum[m] += q00*x0.x + q01*x0.y + q02*x0.z + q03*x0.w
                         + q10*x1.x + q11*x1.y + q12*x1.z + q13*x1.w;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += d * bsum[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
__global__ void k_matmul_iq4_xs_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 136;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        const uint8_t* b = row + (size_t)bi * 136;
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        uint8_t ls = (uint8_t)(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
        float dl = d * (float)((int)ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        const float4* xb = xs4 + (size_t)si * 8 * NB;
        float bsum[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j = g * 4;
            float q00 = (float)c_kvalues_iq4nl[qs[j]   & 0x0Fu];
            float q01 = (float)c_kvalues_iq4nl[qs[j+1] & 0x0Fu];
            float q02 = (float)c_kvalues_iq4nl[qs[j+2] & 0x0Fu];
            float q03 = (float)c_kvalues_iq4nl[qs[j+3] & 0x0Fu];
            float q10 = (float)c_kvalues_iq4nl[qs[j]   >> 4];
            float q11 = (float)c_kvalues_iq4nl[qs[j+1] >> 4];
            float q12 = (float)c_kvalues_iq4nl[qs[j+2] >> 4];
            float q13 = (float)c_kvalues_iq4nl[qs[j+3] >> 4];
            const float4* xp0 = xb + g * NB;
            const float4* xp1 = xb + (g + 4) * NB;
            #pragma unroll
            for (int m = 0; m < NB; ++m) {
                float4 x0 = __ldg(&xp0[m]);
                float4 x1 = __ldg(&xp1[m]);
                bsum[m] += q00*x0.x + q01*x0.y + q02*x0.z + q03*x0.w
                         + q10*x1.x + q11*x1.y + q12*x1.z + q13*x1.w;
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += dl * bsum[m];
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

// 4-row-tiled batched Q2_0 x Q8_1 __dp4a kernel: reads each Q2_0 weight row ONCE across NB tokens!
// `xs_inter` is AoS-4 interleaved `[cols/4, NB, 4]` from `k_interleave_x4`, or we pass row-major
// `[NB, cols]` directly via `k_matmul_q2_0_wpr_t<NB>` (exact f32, works with existing `matvec_batch_same_xs`).
template <int NB>
__global__ void k_matmul_q2_0_wpr_t(const uint8_t* w, const float* xs, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 64;
    size_t row_bytes = (size_t)num_blocks * 18;
    const uint8_t* row = w + (size_t)r * row_bytes;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;

    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(row + (size_t)bi * 18);
        uint16_t raw_d = __ldg(&b[0]);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const float4* xb = xs4 + (size_t)bi * 16 * NB;
        float bsum[NB], xsum[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) { bsum[m] = 0.0f; xsum[m] = 0.0f; }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint16_t qw = __ldg(&b[1 + g]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t qb = (qw >> (k * 8)) & 0xFFu;
                float q0 = (float)(qb & 3u);
                float q1 = (float)((qb >> 2) & 3u);
                float q2 = (float)((qb >> 4) & 3u);
                float q3 = (float)((qb >> 6) & 3u);
                const float4* xp = xb + (g * 2 + k) * NB;
                #pragma unroll
                for (int m = 0; m < NB; ++m) {
                    float4 xv = __ldg(&xp[m]);
                    bsum[m] += q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
                    xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < NB; ++m) sum[m] += d * (bsum[m] - xsum[m]);
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

// Fast batched on-GPU Q8_1 quantization (group 64) reading AoS-4 interleaved `[cols/4, nb, 4]`.
// 1 block of 16 threads? Actually 1 block per (bi, m) with 64 threads -> zero sync bugs!
__global__ void k_quant_q8_64_aos4(
    const float4* xs_aos4,
    int32_t* q8_packed,
    float* ds,
    int32_t* qsums,
    int num_blocks,
    int nb
) {
    int bi = blockIdx.x;
    int m = blockIdx.y;
    if (bi >= num_blocks || m >= nb) return;
    int tid = threadIdx.x; // 0..63
    int g = tid >> 2;      // 0..15
    int k = tid & 3;       // 0..3
    float4 xv = xs_aos4[((size_t)bi * 16 + g) * nb + m];
    float val = (k == 0) ? xv.x : ((k == 1) ? xv.y : ((k == 2) ? xv.z : xv.w));
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_amax[2];
    if ((tid & 31) == 0) s_amax[tid >> 5] = amax;
    __syncthreads();
    amax = fmaxf(s_amax[0], s_amax[1]);
    float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int32_t sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    __shared__ int32_t s_sum[2];
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __shared__ int8_t s_q[64];
    s_q[tid] = (int8_t)q;
    __syncthreads();
    if (tid < 16) {
        uint8_t q0 = (uint8_t)s_q[tid * 4];
        uint8_t q1 = (uint8_t)s_q[tid * 4 + 1];
        uint8_t q2 = (uint8_t)s_q[tid * 4 + 2];
        uint8_t q3 = (uint8_t)s_q[tid * 4 + 3];
        q8_packed[((size_t)bi * 16 + tid) * nb + m] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (tid == 0) {
        ds[(size_t)bi * nb + m] = d;
        qsums[(size_t)bi * nb + m] = s_sum[0] + s_sum[1];
    }
}

static int32_t* g_q8b_packed = nullptr;
static float*   g_q8b_ds = nullptr;
static int32_t* g_q8b_sums = nullptr;
static int      g_q8b_cap = 0;

static inline bool ensure_q8b_scratch(int total_bm) {
    if (total_bm <= g_q8b_cap) return true;
    int32_t* new_packed = nullptr;
    float*   new_ds = nullptr;
    int32_t* new_sums = nullptr;
    if (cudaMalloc(&new_packed, (size_t)total_bm * 16 * sizeof(int32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&new_ds,     (size_t)total_bm * sizeof(float)) != cudaSuccess) {
        cudaFree(new_packed);
        return false;
    }
    if (cudaMalloc(&new_sums,   (size_t)total_bm * sizeof(int32_t)) != cudaSuccess) {
        cudaFree(new_packed);
        cudaFree(new_ds);
        return false;
    }
    if (g_stream) cudaStreamSynchronize(g_stream);
    if (g_q8b_packed) cudaFree(g_q8b_packed);
    if (g_q8b_ds)     cudaFree(g_q8b_ds);
    if (g_q8b_sums)   cudaFree(g_q8b_sums);
    g_q8b_packed = new_packed;
    g_q8b_ds = new_ds;
    g_q8b_sums = new_sums;
    g_q8b_cap = total_bm;
    return true;
}

// Batched Q2_0 x Q8_1 __dp4a kernel: unpacks each Q2_0 weight block ONCE and computes
// all NB tokens in parallel with integer __dp4a!
template <int NB>
__global__ void k_matmul_q2_0_dp4a_t(
    const uint8_t* w,
    const int32_t* q8_packed,
    const float* ds,
    const int32_t* qsums,
    float* out,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 64;
    size_t row_bytes = (size_t)num_blocks * 18;
    const uint8_t* row = w + (size_t)r * row_bytes;
    float sum[NB];
    #pragma unroll
    for (int m = 0; m < NB; ++m) sum[m] = 0.0f;

    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(row + (size_t)bi * 18);
        uint16_t raw_d = __ldg(&b[0]);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const int32_t* qp = q8_packed + (size_t)bi * 16 * NB;
        int32_t acc[NB];
        #pragma unroll
        for (int m = 0; m < NB; ++m) acc[m] = 0;
        for (int g = 0; g < 8; ++g) {
            uint16_t qw = __ldg(&b[1 + g]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t c = (qw >> (k * 8)) & 0xFFu;
                int32_t u4 = (int32_t)((c & 3u) | (((c >> 2) & 3u) << 8) | (((c >> 4) & 3u) << 16) | (((c >> 6) & 3u) << 24));
                const int32_t* xp = qp + (g * 2 + k) * NB;
                #pragma unroll
                for (int m = 0; m < NB; ++m) {
                    acc[m] = __dp4a(u4, __ldg(&xp[m]), acc[m]);
                }
            }
        }
        const float* dp = ds + (size_t)bi * NB;
        const int32_t* sp = qsums + (size_t)bi * NB;
        #pragma unroll
        for (int m = 0; m < NB; ++m) {
            sum[m] += d * __ldg(&dp[m]) * (float)(acc[m] - __ldg(&sp[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < NB; ++m) {
        float s = warp_reduce_sum(sum[m]);
        if (lane == 0) out[(size_t)m * rows + r] = s;
    }
}

template <int NB>
static inline int dispatch_matmul_t(const void* d_w, int ty_code, const float* d_xs, float* d_outs, int rows, int cols) {
    int grid = (rows + 3) / 4;
    int grid_r4 = (rows + 15) / 16;
    if (ty_code == GGML_Q2_0 && rows >= 1024) {
        int num_blocks = cols / 64;
        if (!ensure_q8b_scratch(num_blocks * NB)) return -1;
        dim3 qgrid(num_blocks, NB);
        k_quant_q8_64_aos4<<<qgrid, 64, 0, g_stream>>>(
            reinterpret_cast<const float4*>(d_xs), g_q8b_packed, g_q8b_ds, g_q8b_sums, num_blocks, NB
        );
        // Verified via nvcc --ptxas-options=-v (sm_86): NB=7 uses 48 regs, NB=8 uses 40 regs, 0 spills.
        k_matmul_q2_0_dp4a_t<NB><<<grid, 128, 0, g_stream>>>(
            (const uint8_t*)d_w, g_q8b_packed, g_q8b_ds, g_q8b_sums, d_outs, rows, cols
        );
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    switch (ty_code) {
        case GGML_F32:     k_matmul_f32_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const float*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_Q8_0:    k_matmul_q8_0_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_Q4_K:    k_matmul_q4_k_r4_t<NB><<<grid_r4, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_Q5_K:    k_matmul_q5_k_r4_t<NB><<<grid_r4, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_Q6_K:    k_matmul_q6_k_r4_t<NB><<<grid_r4, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_Q2_0:    k_matmul_q2_0_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_IQ2_XXS: k_matmul_iq2_xxs_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_IQ2_XS:  k_matmul_iq2_xs_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_IQ2_S:   k_matmul_iq2_s_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_IQ1_S:   k_matmul_iq1_s_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_MXFP4:   k_matmul_mxfp4_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        case GGML_IQ4_XS:  k_matmul_iq4_xs_wpr_t<NB><<<grid, 128, 0, g_stream>>>((const uint8_t*)d_w, d_xs, d_outs, rows, cols); break;
        default: return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" {

int airtier_cuda_matvec_multi_x_dev_no_host(
    const void* d_w, int ty_code, void* d_xs, void* d_outs, int rows, int cols, int nb
) {
    switch (nb) {
        case 1: return airtier_cuda_matvec_dev_no_host(d_w, ty_code, d_xs, d_outs, rows, cols);
        case 2: return dispatch_matmul_t<2>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 3: return dispatch_matmul_t<3>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 4: return dispatch_matmul_t<4>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 5: return dispatch_matmul_t<5>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 6: return dispatch_matmul_t<6>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 7: return dispatch_matmul_t<7>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 8: return dispatch_matmul_t<8>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 9: return dispatch_matmul_t<9>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 10: return dispatch_matmul_t<10>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 11: return dispatch_matmul_t<11>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 12: return dispatch_matmul_t<12>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 13: return dispatch_matmul_t<13>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 14: return dispatch_matmul_t<14>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 15: return dispatch_matmul_t<15>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        case 16: return dispatch_matmul_t<16>(d_w, ty_code, (const float*)d_xs, (float*)d_outs, rows, cols);
        default: return -1;
    }
}

// Fast GPU interleave: [nb, cols] -> [cols/4, nb, 4] in-place via scratch or direct out.
__global__ void k_interleave_x4(const float* src, float* dst, int cols, int nb) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int c4_end = cols >> 2;
    if (c4 >= c4_end) return;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst) + (size_t)c4 * nb;
    for (int m = 0; m < nb; ++m) {
        d4[m] = s4[(size_t)m * c4_end + c4];
    }
}

// Batched shared expert [nb] + unique VRAM-pinned routed experts in ONE sync!
// Uses AoS-4 interleaved activations (`k_interleave_x4`) right on device for 100% L1 hits!
int airtier_cuda_moe_batch_gpu(
    const void* d_sh_up, int ty_sh_up,
    const void* d_sh_dn, int ty_sh_dn,
    int sh_len, int dim, int nb,
    const float* h_shexp_in, float* h_sh_out,
    int n_exp,
    const void* const* d_up_ptrs, int ty_up,
    const void* const* d_dn_ptrs, int ty_dn,
    const int* exp_counts,
    int exp_ffn, int latent_dim,
    const float* h_exp_xs, int total_exp_x, float* h_exp_outs,
    float* d_x, float* d_proj_out, float* d_act
) {
    size_t in_floats = (sh_len > 0 ? (size_t)nb * dim : 0) + (size_t)total_exp_x * latent_dim;
    size_t out_floats = (sh_len > 0 ? (size_t)nb * dim : 0) + (size_t)total_exp_x * latent_dim;
    if (in_floats == 0) return 0;
    size_t in_bytes = in_floats * sizeof(float);
    size_t out_bytes = out_floats * sizeof(float);
    ensure_stream_and_pinned(in_bytes, out_bytes);

    size_t h_off = 0;
    if (sh_len > 0) {
        memcpy(g_h_x + h_off, h_shexp_in, (size_t)nb * dim * sizeof(float));
        h_off += (size_t)nb * dim;
    }
    if (total_exp_x > 0) {
        memcpy(g_h_x + h_off, h_exp_xs, (size_t)total_exp_x * latent_dim * sizeof(float));
    }
    if (cudaMemcpyAsync(d_x, g_h_x, in_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;

    // d_act is sized to 2 * max(nb * sh_len, max_m * exp_ffn) floats:
    //   d_h_buf   = d_act[0 .. half]       (intermediate activations)
    //   d_h_inter = d_act[half .. 2*half]  (AoS-4 interleaved inputs for up/down)
    size_t act_half = (size_t)nb * (size_t)sh_len;
    for (int g = 0; g < n_exp; ++g) {
        size_t cand = (size_t)exp_counts[g] * (size_t)exp_ffn;
        if (cand > act_half) act_half = cand;
    }
    if ((size_t)nb * (size_t)dim > act_half) act_half = (size_t)nb * (size_t)dim;
    float* d_h_buf = d_act;
    float* d_h_inter = d_act + act_half;

    float* d_sh_in = d_x;
    float* d_sh_out = d_proj_out;
    float* d_exp_in_cur = d_x + (sh_len > 0 ? (size_t)nb * dim : 0);
    float* d_exp_out_cur = d_proj_out + (sh_len > 0 ? (size_t)nb * dim : 0);

    if (sh_len > 0 && d_sh_up != nullptr && d_sh_dn != nullptr) {
        if (nb > 1) {
            k_interleave_x4<<<((dim >> 2) + 127) / 128, 128, 0, g_stream>>>(d_sh_in, d_h_inter, dim, nb);
            if (airtier_cuda_matvec_multi_x_dev_no_host(d_sh_up, ty_sh_up, d_h_inter, d_h_buf, sh_len, dim, nb) != 0) return -1;
            int sh_tot = nb * sh_len;
            k_relu2_tanh16_dev<<<(sh_tot + 255) / 256, 256, 0, g_stream>>>(d_h_buf, sh_tot);
            k_interleave_x4<<<((sh_len >> 2) + 127) / 128, 128, 0, g_stream>>>(d_h_buf, d_h_inter, sh_len, nb);
            if (airtier_cuda_matvec_multi_x_dev_no_host(d_sh_dn, ty_sh_dn, d_h_inter, d_sh_out, dim, sh_len, nb) != 0) return -1;
        } else {
            if (airtier_cuda_matvec_dev_no_host(d_sh_up, ty_sh_up, d_sh_in, d_h_buf, sh_len, dim) != 0) return -1;
            k_relu2_tanh16_dev<<<(sh_len + 255) / 256, 256, 0, g_stream>>>(d_h_buf, sh_len);
            if (airtier_cuda_matvec_dev_no_host(d_sh_dn, ty_sh_dn, d_h_buf, d_sh_out, dim, sh_len) != 0) return -1;
        }
    }
    for (int g = 0; g < n_exp; ++g) {
        int m = exp_counts[g];
        if (m <= 0) continue;
        if (m > 1) {
            k_interleave_x4<<<((latent_dim >> 2) + 127) / 128, 128, 0, g_stream>>>(d_exp_in_cur, d_h_inter, latent_dim, m);
            if (airtier_cuda_matvec_multi_x_dev_no_host(d_up_ptrs[g], ty_up, d_h_inter, d_h_buf, exp_ffn, latent_dim, m) != 0) return -1;
            int e_tot = m * exp_ffn;
            k_relu2_tanh16_dev<<<(e_tot + 255) / 256, 256, 0, g_stream>>>(d_h_buf, e_tot);
            k_interleave_x4<<<((exp_ffn >> 2) + 127) / 128, 128, 0, g_stream>>>(d_h_buf, d_h_inter, exp_ffn, m);
            if (airtier_cuda_matvec_multi_x_dev_no_host(d_dn_ptrs[g], ty_dn, d_h_inter, d_exp_out_cur, latent_dim, exp_ffn, m) != 0) return -1;
        } else {
            if (airtier_cuda_matvec_dev_no_host(d_up_ptrs[g], ty_up, d_exp_in_cur, d_h_buf, exp_ffn, latent_dim) != 0) return -1;
            k_relu2_tanh16_dev<<<(exp_ffn + 255) / 256, 256, 0, g_stream>>>(d_h_buf, exp_ffn);
            if (airtier_cuda_matvec_dev_no_host(d_dn_ptrs[g], ty_dn, d_h_buf, d_exp_out_cur, latent_dim, exp_ffn) != 0) return -1;
        }
        d_exp_in_cur += (size_t)m * latent_dim;
        d_exp_out_cur += (size_t)m * latent_dim;
    }

    if (cudaMemcpyAsync(g_h_out, d_proj_out, out_bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -2;

    size_t o_off = 0;
    if (sh_len > 0) {
        memcpy(h_sh_out, g_h_out + o_off, (size_t)nb * dim * sizeof(float));
        o_off += (size_t)nb * dim;
    }
    if (total_exp_x > 0) {
        memcpy(h_exp_outs, g_h_out + o_off, (size_t)total_exp_x * latent_dim * sizeof(float));
    }
    return 0;
}

// ============================================================================
// Fused Gated DeltaProduct (rank-order) SSM step for NemoChonk Mamba2 layers.
// Keeps conv_state & ssm_state permanently in VRAM, eliminating 2 host<->device
// syncs, 10k-channel CPU conv1d, and 24-head CPU Rayon barrier per layer.
// ============================================================================

__device__ __forceinline__ float gdp_block_sum(float val, float* sh_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) sh_red[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < n_warps) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            w += __shfl_down_sync(0xffffffffu, w, offset);
        }
        if (lane == 0) sh_red[0] = w;
    }
    __syncthreads();
    return sh_red[0];
}

__global__ void k_gdp_conv1d_silu(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_conv,
    int conv_ch,
    int conv_k
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_ch) return;
    int hist_len = conv_k - 1;
    const float* w = conv_w + (size_t)c * conv_k;
    float acc = 0.0f;
    if (hist_len > 0) {
        float prev = conv_state[c];
        acc += w[0] * prev;
        for (int t = 1; t < hist_len; ++t) {
            float cur = conv_state[(size_t)t * conv_ch + c];
            acc += w[t] * cur;
            conv_state[(size_t)(t - 1) * conv_ch + c] = cur;
        }
        float qv = qkv[c];
        acc += w[hist_len] * qv;
        conv_state[(size_t)(hist_len - 1) * conv_ch + c] = qv;
    } else {
        acc = qkv[c];
    }
    qkv_conv[c] = acc / (1.0f + expf(-acc));
}

__global__ void k_gdp_state_and_norm(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ gate,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state,
    float* __restrict__ y_norm,
    int n_heads,
    int k_dim,
    int v_dim,
    int q_len,
    int k_len,
    int order,
    float rms_eps
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int vi = threadIdx.x;
    __shared__ float sh_red[8];
    __shared__ float sh_vec[256];

    const float* q_all = qkv_conv;
    const float* k_all = qkv_conv + q_len;
    const float* v_all = qkv_conv + q_len + k_len;
    float* state = ssm_state + (size_t)h * (size_t)k_dim * (size_t)v_dim;

    float sp = alpha_raw[h] + ssm_dt[h];
    if (sp < -20.0f) sp = -20.0f;
    float softplus = (sp > 20.0f) ? sp : logf(1.0f + expf(sp));
    float g = expf(ssm_a[h] * softplus);
    if (g < 0.0f) g = 0.0f;
    if (g > 1.0f) g = 1.0f;

    int decayed = 0;
    for (int j = 0; j < order; ++j) {
        size_t k_off = (size_t)(j * n_heads + h) * (size_t)k_dim;
        size_t v_off = (size_t)(j * n_heads + h) * (size_t)v_dim;
        const float* kj = k_all + k_off;
        const float* vj = v_all + v_off;

        float k_sq = 0.0f;
        for (int ki = vi; ki < k_dim; ki += blockDim.x) {
            float kv = kj[ki];
            k_sq += kv * kv;
        }
        float inv_k = 1.0f / fmaxf(sqrtf(gdp_block_sum(k_sq, sh_red)), 1e-6f);
        for (int ki = vi; ki < k_dim; ki += blockDim.x) {
            sh_vec[ki] = kj[ki] * inv_k;
        }
        __syncthreads();

        if (vi < v_dim) {
            float beta = 1.0f / (1.0f + expf(-beta_raw[j * n_heads + h]));
            float sk = 0.0f;
            if (!decayed) {
                for (int ki = 0; ki < k_dim; ++ki) {
                    size_t idx = (size_t)ki * (size_t)v_dim + (size_t)vi;
                    float sv = state[idx] * g;
                    state[idx] = sv;
                    sk += sv * sh_vec[ki];
                }
            } else {
                for (int ki = 0; ki < k_dim; ++ki) {
                    size_t idx = (size_t)ki * (size_t)v_dim + (size_t)vi;
                    sk += state[idx] * sh_vec[ki];
                }
            }
            sk = beta * (vj[vi] - sk);
            for (int ki = 0; ki < k_dim; ++ki) {
                size_t idx = (size_t)ki * (size_t)v_dim + (size_t)vi;
                state[idx] += sh_vec[ki] * sk;
            }
        }
        decayed = 1;
        __syncthreads();
    }

    // Readout y_h = S^T q_hat + fused silu(gate) + RMSNormGated.
    size_t q_off = (size_t)h * (size_t)k_dim;
    const float* qh = q_all + q_off;
    float q_sq = 0.0f;
    for (int ki = vi; ki < k_dim; ki += blockDim.x) {
        float qv = qh[ki];
        q_sq += qv * qv;
    }
    float q_norm = fmaxf(sqrtf(gdp_block_sum(q_sq, sh_red)), 1e-6f);
    float q_scale = rsqrtf((float)k_dim) / q_norm;
    for (int ki = vi; ki < k_dim; ki += blockDim.x) {
        sh_vec[ki] = qh[ki] * q_scale;
    }
    __syncthreads();

    float yv = 0.0f;
    if (vi < v_dim) {
        float yh = 0.0f;
        for (int ki = 0; ki < k_dim; ++ki) {
            yh += state[(size_t)ki * (size_t)v_dim + (size_t)vi] * sh_vec[ki];
        }
        float gv = gate[(size_t)h * (size_t)v_dim + (size_t)vi];
        yv = yh * (gv / (1.0f + expf(-gv)));
    }
    float ss = gdp_block_sum(yv * yv, sh_red);
    if (vi < v_dim) {
        float inv_rms = rsqrtf(ss / (float)v_dim + rms_eps);
        size_t gi = (size_t)h * (size_t)v_dim + (size_t)vi;
        y_norm[gi] = yv * inv_rms * ssm_norm[gi];
    }
}

static float* g_gdp_scratch = nullptr;
static size_t g_gdp_scratch_cap = 0;

int airtier_cuda_gdp_step_dev(
    const void* d_q_w, int ty_q,
    const void* d_k_w, int ty_k,
    const void* d_v_w, int ty_v,
    const void* d_a_w, int ty_a,
    const void* d_b_w, int ty_b,
    const void* d_g_w, int ty_g,
    const void* d_out_w, int ty_out,
    const void* d_conv_w,
    const void* d_ssm_a,
    const void* d_ssm_dt,
    const void* d_ssm_norm,
    void* d_ssm_state,
    void* d_conv_state,
    const float* h_x_norm,
    float* h_out,
    int dim,
    int n_heads,
    int k_dim,
    int v_dim,
    int q_len,
    int k_len,
    int v_len,
    int conv_k,
    int order,
    float rms_eps
) {
    int conv_ch = q_len + k_len + v_len;
    int inner_dim = n_heads * v_dim;
    int beta_len = n_heads * order;
    if (k_dim > 256 || v_dim > 256) return -1;

    size_t x_bytes = (size_t)dim * sizeof(float);
    size_t out_bytes = (size_t)dim * sizeof(float);
    ensure_stream_and_pinned(x_bytes, out_bytes);

    size_t need_floats = (size_t)dim + (size_t)conv_ch * 2 + (size_t)n_heads + (size_t)beta_len + (size_t)inner_dim * 2 + (size_t)dim;
    if (need_floats * sizeof(float) > g_gdp_scratch_cap) {
        if (g_gdp_scratch) { cudaStreamSynchronize(g_stream); cudaFree(g_gdp_scratch); }
        size_t alloc = need_floats * sizeof(float);
        if (cudaMalloc((void**)&g_gdp_scratch, alloc) != cudaSuccess) {
            g_gdp_scratch = nullptr;
            g_gdp_scratch_cap = 0;
            return -1;
        }
        g_gdp_scratch_cap = alloc;
    }

    float* d_x = g_gdp_scratch;
    float* d_qkv = d_x + dim;
    float* d_qkv_conv = d_qkv + conv_ch;
    float* d_alpha = d_qkv_conv + conv_ch;
    float* d_beta = d_alpha + n_heads;
    float* d_gate = d_beta + beta_len;
    float* d_y_norm = d_gate + inner_dim;
    float* d_out = d_y_norm + inner_dim;

    memcpy(g_h_x, h_x_norm, x_bytes);
    if (cudaMemcpyAsync(d_x, g_h_x, x_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;

    if (airtier_cuda_matvec_dev_no_host(d_q_w, ty_q, d_x, d_qkv, q_len, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_k_w, ty_k, d_x, d_qkv + q_len, k_len, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_v_w, ty_v, d_x, d_qkv + q_len + k_len, v_len, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_a_w, ty_a, d_x, d_alpha, n_heads, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_b_w, ty_b, d_x, d_beta, beta_len, dim) != 0) return -1;
    if (airtier_cuda_matvec_dev_no_host(d_g_w, ty_g, d_x, d_gate, inner_dim, dim) != 0) return -1;

    k_gdp_conv1d_silu<<<(conv_ch + 255) / 256, 256, 0, g_stream>>>(
        d_qkv, (const float*)d_conv_w, (float*)d_conv_state, d_qkv_conv, conv_ch, conv_k);

    int block = 32;
    while (block < v_dim && block < 256) block <<= 1;
    k_gdp_state_and_norm<<<n_heads, block, 0, g_stream>>>(
        d_qkv_conv, d_alpha, d_beta, d_gate,
        (const float*)d_ssm_a, (const float*)d_ssm_dt, (const float*)d_ssm_norm,
        (float*)d_ssm_state, d_y_norm,
        n_heads, k_dim, v_dim, q_len, k_len, order, rms_eps);

    if (airtier_cuda_matvec_dev_no_host(d_out_w, ty_out, d_y_norm, d_out, dim, inner_dim) != 0) return -1;

    if (cudaMemcpyAsync(g_h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -2;
    memcpy(h_out, g_h_out, out_bytes);
    return 0;
}

__global__ void k_gdp_conv1d_silu_split(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_conv,
    int q_len,
    int k_len,
    int v_len,
    int conv_k
) {
    int conv_ch = q_len + k_len + v_len;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_ch) return;
    float qv = (c < q_len) ? q[c] : ((c < q_len + k_len) ? k[c - q_len] : v[c - q_len - k_len]);
    int hist_len = conv_k - 1;
    const float* w = conv_w + (size_t)c * conv_k;
    float acc = 0.0f;
    if (hist_len > 0) {
        float prev = conv_state[c];
        acc += w[0] * prev;
        for (int t = 1; t < hist_len; ++t) {
            float cur = conv_state[(size_t)t * conv_ch + c];
            acc += w[t] * cur;
            conv_state[(size_t)(t - 1) * conv_ch + c] = cur;
        }
        acc += w[hist_len] * qv;
        conv_state[(size_t)(hist_len - 1) * conv_ch + c] = qv;
    } else {
        acc = qv;
    }
    qkv_conv[c] = acc / (1.0f + expf(-acc));
}

// Batched GDP Mamba2 step for nb in [1, 16]:
// - Reads each weight matrix ONCE across all nb tokens using airtier_cuda_matvec_multi_x_dev_no_host
// - Advances device-resident conv_state and ssm_state sequentially on g_stream (zero host sync!)
// - Runs a single batched output projection and a single H2D / D2H / sync per layer.
int airtier_cuda_gdp_batch_dev(
    const void* d_q_w, int ty_q,
    const void* d_k_w, int ty_k,
    const void* d_v_w, int ty_v,
    const void* d_a_w, int ty_a,
    const void* d_b_w, int ty_b,
    const void* d_g_w, int ty_g,
    const void* d_out_w, int ty_out,
    const void* d_conv_w,
    const void* d_ssm_a,
    const void* d_ssm_dt,
    const void* d_ssm_norm,
    void* d_ssm_state,
    void* d_conv_state,
    const float* h_xs_norm,
    float* h_outs,
    float* const* h_ssm_snaps,
    float* const* h_conv_snaps,
    int ssm_len,
    int conv_len,
    int dim,
    int nb,
    int n_heads,
    int k_dim,
    int v_dim,
    int q_len,
    int k_len,
    int v_len,
    int conv_k,
    int order,
    float rms_eps
) {
    if (nb <= 0 || nb > 16 || k_dim > 256 || v_dim > 256) return -1;
    int conv_ch = q_len + k_len + v_len;
    int inner_dim = n_heads * v_dim;
    int beta_len = n_heads * order;

    size_t xs_bytes = (size_t)nb * (size_t)dim * sizeof(float);
    size_t outs_bytes = (size_t)nb * (size_t)dim * sizeof(float);
    ensure_stream_and_pinned(xs_bytes, outs_bytes);

    size_t need_floats =
        (size_t)nb * (size_t)dim * 2 +
        (size_t)nb * (size_t)q_len +
        (size_t)nb * (size_t)k_len +
        (size_t)nb * (size_t)v_len +
        (size_t)conv_ch +
        (size_t)nb * (size_t)n_heads +
        (size_t)nb * (size_t)beta_len +
        (size_t)nb * (size_t)inner_dim * 3 +
        (size_t)nb * (size_t)dim;
    if (need_floats * sizeof(float) > g_gdp_scratch_cap) {
        if (g_gdp_scratch) { cudaStreamSynchronize(g_stream); cudaFree(g_gdp_scratch); }
        size_t alloc = need_floats * sizeof(float);
        if (cudaMalloc((void**)&g_gdp_scratch, alloc) != cudaSuccess) {
            g_gdp_scratch = nullptr;
            g_gdp_scratch_cap = 0;
            return -1;
        }
        g_gdp_scratch_cap = alloc;
    }

    float* d_xs = g_gdp_scratch;
    float* d_xs_il = d_xs + (size_t)nb * (size_t)dim;
    float* d_q = d_xs_il + (size_t)nb * (size_t)dim;
    float* d_k = d_q + (size_t)nb * (size_t)q_len;
    float* d_v = d_k + (size_t)nb * (size_t)k_len;
    float* d_qkv_conv = d_v + (size_t)nb * (size_t)v_len;
    float* d_alpha = d_qkv_conv + (size_t)conv_ch;
    float* d_beta = d_alpha + (size_t)nb * (size_t)n_heads;
    float* d_gate = d_beta + (size_t)nb * (size_t)beta_len;
    float* d_y_norm = d_gate + (size_t)nb * (size_t)inner_dim;
    float* d_y_il = d_y_norm + (size_t)nb * (size_t)inner_dim;
    float* d_outs = d_y_il + (size_t)nb * (size_t)inner_dim;

    memcpy(g_h_x, h_xs_norm, xs_bytes);
    if (cudaMemcpyAsync(d_xs, g_h_x, xs_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;

    // dispatch_matmul_t<NB> expects [cols/4, NB, 4] layout when cols % 4 == 0.
    float* d_xs_mat = d_xs;
    if ((dim & 3) == 0 && nb > 1) {
        int c4 = dim >> 2;
        k_interleave_x4<<<(c4 + 255) / 256, 256, 0, g_stream>>>(d_xs, d_xs_il, dim, nb);
        d_xs_mat = d_xs_il;
    }

    if (airtier_cuda_matvec_multi_x_dev_no_host(d_q_w, ty_q, d_xs_mat, d_q, q_len, dim, nb) != 0) return -1;
    if (airtier_cuda_matvec_multi_x_dev_no_host(d_k_w, ty_k, d_xs_mat, d_k, k_len, dim, nb) != 0) return -1;
    if (airtier_cuda_matvec_multi_x_dev_no_host(d_v_w, ty_v, d_xs_mat, d_v, v_len, dim, nb) != 0) return -1;
    if (airtier_cuda_matvec_multi_x_dev_no_host(d_a_w, ty_a, d_xs_mat, d_alpha, n_heads, dim, nb) != 0) return -1;
    if (airtier_cuda_matvec_multi_x_dev_no_host(d_b_w, ty_b, d_xs_mat, d_beta, beta_len, dim, nb) != 0) return -1;
    if (airtier_cuda_matvec_multi_x_dev_no_host(d_g_w, ty_g, d_xs_mat, d_gate, inner_dim, dim, nb) != 0) return -1;

    int block = 32;
    while (block < v_dim && block < 256) block <<= 1;
    for (int b = 0; b < nb; ++b) {
        k_gdp_conv1d_silu_split<<<(conv_ch + 255) / 256, 256, 0, g_stream>>>(
            d_q + (size_t)b * (size_t)q_len,
            d_k + (size_t)b * (size_t)k_len,
            d_v + (size_t)b * (size_t)v_len,
            (const float*)d_conv_w,
            (float*)d_conv_state,
            d_qkv_conv,
            q_len, k_len, v_len, conv_k);

        k_gdp_state_and_norm<<<n_heads, block, 0, g_stream>>>(
            d_qkv_conv,
            d_alpha + (size_t)b * (size_t)n_heads,
            d_beta + (size_t)b * (size_t)beta_len,
            d_gate + (size_t)b * (size_t)inner_dim,
            (const float*)d_ssm_a, (const float*)d_ssm_dt, (const float*)d_ssm_norm,
            (float*)d_ssm_state,
            d_y_norm + (size_t)b * (size_t)inner_dim,
            n_heads, k_dim, v_dim, q_len, k_len, order, rms_eps);
        if (h_ssm_snaps && h_ssm_snaps[b] && ssm_len > 0) {
            if (cudaMemcpyAsync(h_ssm_snaps[b], d_ssm_state, (size_t)ssm_len * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
        }
        if (h_conv_snaps && h_conv_snaps[b] && conv_len > 0) {
            if (cudaMemcpyAsync(h_conv_snaps[b], d_conv_state, (size_t)conv_len * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
        }
    }

    float* d_y_mat = d_y_norm;
    if ((inner_dim & 3) == 0 && nb > 1) {
        int c4 = inner_dim >> 2;
        k_interleave_x4<<<(c4 + 255) / 256, 256, 0, g_stream>>>(d_y_norm, d_y_il, inner_dim, nb);
        d_y_mat = d_y_il;
    }

    if (airtier_cuda_matvec_multi_x_dev_no_host(d_out_w, ty_out, d_y_mat, d_outs, dim, inner_dim, nb) != 0) return -1;

    if (cudaMemcpyAsync(g_h_out, d_outs, outs_bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -2;
    memcpy(h_outs, g_h_out, outs_bytes);
    return 0;
}

} // extern "C"
