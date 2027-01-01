#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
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
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        cudaFree(d_ptr);
        return nullptr;
    }
    return d_ptr;
}

void airtier_cuda_free(void* d_ptr) {
    if (d_ptr) cudaFree(d_ptr);
}

// Copy host bytes into an already-allocated device buffer (0 = success).
// Synchronize stream 0 so non-blocking `g_stream` kernels cannot observe partial uploads.
int airtier_cuda_upload_into(void* d_ptr, const void* h_src, size_t bytes) {
    if (!d_ptr || !h_src) return -1;
    if (cudaMemcpy(d_ptr, h_src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    return cudaStreamSynchronize(0) == cudaSuccess ? 0 : -1;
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

// Coalesced Q8_0 warp-per-row for long-row / small-rows matrices (e.g. hc_down_inject 260x8192):
// 8 consecutive lanes cooperatively read ONE 34-byte Q8_0 block (4 contiguous bytes + 1 float4 each),
// so 1 warp reads 4 CONSECUTIVE blocks (136 bytes ≈ 1 cache line) instead of 32 strided cache lines!
__global__ void k_matvec_q8_0_coal(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    const uint8_t* row = w + (size_t)r * row_bytes;
    int blk_in_warp = lane >> 3;   // 0..3
    int grp = lane & 7;            // 0..7 (each lane owns 4 contiguous elems inside block)
    float sum = 0.0f;
    for (int b = blk_in_warp; b < num_blocks; b += 4) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2 + grp * 4);
        float4 xv = reinterpret_cast<const float4*>(x + (size_t)b * 32)[grp];
        float p = (float)q[0] * xv.x + (float)q[1] * xv.y + (float)q[2] * xv.z + (float)q[3] * xv.w;
        sum += d * p;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Coalesced 2-row Q8_0 warp-per-row for medium-large matrices (e.g. ssm_out 2048x4096, attn_q 8192x2048):
// 8 lanes cooperatively read ONE 34-byte block (136 contiguous bytes/warp) and reuse float4 xv across 2 rows.
__global__ void k_matvec_q8_0_coal_r2(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 2;
    if (r_base >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    const uint8_t* row0 = w + (size_t)r_base * row_bytes;
    bool v1 = (r_base + 1) < rows;
    const uint8_t* row1 = row0 + row_bytes;
    int blk_in_warp = lane >> 3;   // 0..3
    int grp = lane & 7;            // 0..7
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int b = blk_in_warp; b < num_blocks; b += 4) {
        float4 xv = reinterpret_cast<const float4*>(x + (size_t)b * 32)[grp];
        {
            const uint8_t* blk = row0 + (size_t)b * 34;
            uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
            const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2 + grp * 4);
            sum0 += d * ((float)q[0] * xv.x + (float)q[1] * xv.y + (float)q[2] * xv.z + (float)q[3] * xv.w);
        }
        if (v1) {
            const uint8_t* blk = row1 + (size_t)b * 34;
            uint16_t raw_d = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
            const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2 + grp * 4);
            sum1 += d * ((float)q[0] * xv.x + (float)q[1] * xv.y + (float)q[2] * xv.z + (float)q[3] * xv.w);
        }
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        out[r_base] = sum0;
        if (v1) out[r_base + 1] = sum1;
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
        size_t alloc = g_h_x_cap ? g_h_x_cap : 65536;
        while (alloc < x_bytes) alloc <<= 1;
        cudaMallocHost((void**)&g_h_x, alloc);
        g_h_x_cap = alloc;
    }
    if (out_bytes > g_h_out_cap) {
        if (g_h_out) cudaFreeHost(g_h_out);
        size_t alloc = g_h_out_cap ? g_h_out_cap : 65536;
        while (alloc < out_bytes) alloc <<= 1;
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
    if (rows >= 16384) {
        k_matvec_q8_0_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (rows >= 512 && cols >= 2048) {
        k_matvec_q8_0_coal_r2<<<(rows + 7) / 8, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (rows >= 512) {
        k_matvec_q8_0_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (rows >= 64 && cols >= 2048) {
        k_matvec_q8_0_coal<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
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
    GGML_IQ2_XXS = 6, GGML_IQ2_XS = 7, GGML_IQ1_S = 8, GGML_IQ2_S = 9, GGML_MXFP4 = 10, GGML_IQ4_XS = 11,
    GGML_BF16 = 12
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

__device__ __forceinline__ float qwen4_iq4_xs_d_scale(const uint8_t* b, int ib) {
    uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
    uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
    uint8_t ls = (uint8_t)(((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
    return d * (float)((int)ls - 32);
}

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
        float dl = qwen4_iq4_xs_d_scale(b, ib);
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

// 4-row-tiled IQ4_XS: shared-mem float LUT + float4 activation reuse across 4 rows + uint32 weight loads.
__global__ void k_matvec_iq4_xs_wpr_r4(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = (float)c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= rows) return;
    int num_blocks = cols / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 136;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < rows) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < rows) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < rows) ? (r2 + row_bytes) : r0;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        size_t boff = (size_t)bi * 136;
        size_t qoff = boff + 8 + ib * 16;
        float dl0 = qwen4_iq4_xs_d_scale(r0 + boff, ib);
        float dl1 = qwen4_iq4_xs_d_scale(r1 + boff, ib);
        float dl2 = qwen4_iq4_xs_d_scale(r2 + boff, ib);
        float dl3 = qwen4_iq4_xs_d_scale(r3 + boff, ib);
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(r0 + qoff);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(r1 + qoff);
        const uint32_t* q2 = reinterpret_cast<const uint32_t*>(r2 + qoff);
        const uint32_t* q3 = reinterpret_cast<const uint32_t*>(r3 + qoff);
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + ib * 32);
        float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float4 xlo = __ldg(&xf4[g]);
            float4 xhi = __ldg(&xf4[g + 4]);
            uint32_t v0 = __ldg(&q0[g]);
            uint32_t v1 = __ldg(&q1[g]);
            uint32_t v2 = __ldg(&q2[g]);
            uint32_t v3 = __ldg(&q3[g]);
            bs0 += s_lut[v0 & 0x0Fu] * xlo.x + s_lut[(v0 >> 4) & 0x0Fu] * xhi.x
                 + s_lut[(v0 >> 8) & 0x0Fu] * xlo.y + s_lut[(v0 >> 12) & 0x0Fu] * xhi.y
                 + s_lut[(v0 >> 16) & 0x0Fu] * xlo.z + s_lut[(v0 >> 20) & 0x0Fu] * xhi.z
                 + s_lut[(v0 >> 24) & 0x0Fu] * xlo.w + s_lut[(v0 >> 28) & 0x0Fu] * xhi.w;
            bs1 += s_lut[v1 & 0x0Fu] * xlo.x + s_lut[(v1 >> 4) & 0x0Fu] * xhi.x
                 + s_lut[(v1 >> 8) & 0x0Fu] * xlo.y + s_lut[(v1 >> 12) & 0x0Fu] * xhi.y
                 + s_lut[(v1 >> 16) & 0x0Fu] * xlo.z + s_lut[(v1 >> 20) & 0x0Fu] * xhi.z
                 + s_lut[(v1 >> 24) & 0x0Fu] * xlo.w + s_lut[(v1 >> 28) & 0x0Fu] * xhi.w;
            bs2 += s_lut[v2 & 0x0Fu] * xlo.x + s_lut[(v2 >> 4) & 0x0Fu] * xhi.x
                 + s_lut[(v2 >> 8) & 0x0Fu] * xlo.y + s_lut[(v2 >> 12) & 0x0Fu] * xhi.y
                 + s_lut[(v2 >> 16) & 0x0Fu] * xlo.z + s_lut[(v2 >> 20) & 0x0Fu] * xhi.z
                 + s_lut[(v2 >> 24) & 0x0Fu] * xlo.w + s_lut[(v2 >> 28) & 0x0Fu] * xhi.w;
            bs3 += s_lut[v3 & 0x0Fu] * xlo.x + s_lut[(v3 >> 4) & 0x0Fu] * xhi.x
                 + s_lut[(v3 >> 8) & 0x0Fu] * xlo.y + s_lut[(v3 >> 12) & 0x0Fu] * xhi.y
                 + s_lut[(v3 >> 16) & 0x0Fu] * xlo.z + s_lut[(v3 >> 20) & 0x0Fu] * xhi.z
                 + s_lut[(v3 >> 24) & 0x0Fu] * xlo.w + s_lut[(v3 >> 28) & 0x0Fu] * xhi.w;
        }
        sum0 += dl0 * bs0;
        sum1 += dl1 * bs1;
        sum2 += dl2 * bs2;
        sum3 += dl3 * bs3;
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

__device__ __forceinline__ float airtier_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

// 4 rows per block, 1 warp per row, BF16 weights x FP32 activation.
// Vectorized path requires a 4-byte-aligned row and even cols; falls back to scalar uint16 loads.
__global__ void k_matvec_bf16_wpr(const uint16_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const uint16_t* row = w + (size_t)r * cols;
    float sum = 0.0f;
    if ((cols & 1) == 0 && (((uintptr_t)row & 3) == 0) && (((uintptr_t)x & 7) == 0)) {
        // Each lane owns one even/odd uint16 pair; 32 lanes cover 64 elems per pass.
        for (int c = 2 * lane; c + 1 < cols; c += 64) {
            uint32_t pair = *reinterpret_cast<const uint32_t*>(row + c);
            uint16_t lo = (uint16_t)(pair & 0xFFFFu);
            uint16_t hi = (uint16_t)(pair >> 16);
            float2 xv = *reinterpret_cast<const float2*>(x + c);
            sum += airtier_bf16_to_f32(lo) * xv.x + airtier_bf16_to_f32(hi) * xv.y;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            sum += airtier_bf16_to_f32(row[c]) * x[c];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Matvec against already-resident device weights with device-resident x/out (no host round-trip).
int airtier_cuda_matvec_dev_no_host(const void* d_w, int ty_code, void* d_x, void* d_out, int rows, int cols) {
    if (ty_code == GGML_BF16) {
        k_matvec_bf16_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint16_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else if (ty_code == GGML_IQ2_XXS) {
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
        if (rows >= 16 && (((uintptr_t)d_w & 3) == 0) && (((uintptr_t)d_x & 15) == 0)) {
            k_matvec_iq4_xs_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
        } else {
            k_matvec_iq4_xs_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
        }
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
            case GGML_Q8_0:
                if (rows < 16384 && cols >= 2048) {
                    k_matvec_q8_0_coal_r2<<<(rows + 7) / 8, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                } else {
                    k_matvec_q8_0_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                }
                break;
            case GGML_Q4_K: k_matvec_q4_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q5_K: k_matvec_q5_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q6_K: k_matvec_q6_k_wpr_r4<<<(rows + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q2_0: k_matvec_q2_0_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            default: return -1;
        }
    } else {
        switch (ty_code) {
            case GGML_F32:
                if (rows >= 64) {
                    k_matvec_f32_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                } else {
                    k_matvec_f32<<<rows, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                }
                break;
            case GGML_Q8_0:
                if (rows >= 64 && cols >= 2048) {
                    k_matvec_q8_0_coal<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                } else if (rows >= 64) {
                    k_matvec_q8_0_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                } else {
                    k_matvec_q8_0<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
                }
                break;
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

#include "kernels_gdp.cuh"

// ============================================================================
// Fused Hyper-Connections mixer for qwen4exp (grouped RMSNorm -> down_inject
// -> scale+SiLU -> up [specialized Q6_K cols=256] -> sigmoid+mean across hc).
// Cuts 2 sync roundtrips + 2x32 KiB H2D/D2H transfers per call to 1 roundtrip.
// ============================================================================

__global__ void k_qwen4_grouped_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const float* xc = x + (size_t)c * dim;
    const float* wc = w + (size_t)c * dim;
    float* oc = out + (size_t)c * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xc[i];
        ss += v * v;
    }
    float total = block_reduce_sum_warp(ss);
    __shared__ float s_inv;
    if (tid == 0) {
        s_inv = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) {
        oc[i] = xc[i] * inv * wc[i];
    }
}

__global__ void k_qwen4_scale_silu(
    float* __restrict__ lo,
    float* __restrict__ inj_out,
    int lr,
    int n_hc,
    float inv_hc
) {
    int tid = threadIdx.x;
    for (int i = tid; i < lr; i += blockDim.x) {
        float v = lo[i] * inv_hc;
        lo[i] = v / (1.0f + expf(-v));
    }
    if (inj_out != nullptr && tid < n_hc) {
        inj_out[tid] = lo[lr + tid] * inv_hc;
    }
}

// Specialized for cols == 256 (1 Q6_K super-block = 210 B/row).
// 128 threads/block = 16 groups of 8 lanes; 1 group per row, 1 lane per 32-elem sub-block.
__global__ void k_qwen4_hc_up_q6k_256(
    const uint8_t* __restrict__ w,
    const float* __restrict__ lo,
    float* __restrict__ gate,
    int rows
) {
    __shared__ float s_lo[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_lo[i] = lo[i];
    }
    __syncthreads();

    int gid = threadIdx.x >> 3;
    int sb = threadIdx.x & 7;
    int r = blockIdx.x * 16 + gid;
    if (r >= rows) return;

    const uint8_t* b = w + (size_t)r * 210;
    uint16_t raw_d = (uint16_t)b[208] | ((uint16_t)b[209] << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));

    int half_idx = sb >> 2;
    int q_idx = sb & 3;
    const uint8_t* ql = b + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
    const uint8_t* qh = b + 128 + half_idx * 32;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192 + half_idx * 8 + q_idx * 2);
    int ql_shift = (q_idx >= 2) ? 4 : 0;
    int qh_shift = q_idx * 2;
    const float* xp = s_lo + sb * 32;

    float a_lo = 0.0f, a_hi = 0.0f;
    #pragma unroll
    for (int l = 0; l < 16; ++l) {
        int q = ((int)(((ql[l] >> ql_shift) & 0x0Fu) | (((qh[l] >> qh_shift) & 3u) << 4))) - 32;
        a_lo += (float)q * xp[l];
    }
    #pragma unroll
    for (int l = 16; l < 32; ++l) {
        int q = ((int)(((ql[l] >> ql_shift) & 0x0Fu) | (((qh[l] >> qh_shift) & 3u) << 4))) - 32;
        a_hi += (float)q * xp[l];
    }
    // Single row per 8 lanes -> no cross-lane reduction needed; write directly to gate[r]!
    float val = d * ((float)sc[0] * a_lo + (float)sc[1] * a_hi);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
    if (sb == 0) {
        gate[r] = val;
    }
}

__global__ void k_qwen4_hc_gate_mean(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    int dim,
    int n_hc,
    float inv_hc
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (int c = 0; c < n_hc; ++c) {
        int idx = c * dim + i;
        float g = 1.0f / (1.0f + expf(-gate[idx]));
        acc += xn[idx] * g;
    }
    mixed[i] = acc * inv_hc;
}

int airtier_cuda_qwen4_hc_mix_dev(
    const void* d_norm_w,
    const void* d_down_w,
    int ty_down,
    const void* d_up_w,
    int ty_up,
    void* d_res_buf,
    void* d_work_buf,
    const float* h_res_hc,
    float* h_mixed,
    float* h_inj,
    int dim,
    int n_hc,
    int lr,
    int has_inj,
    float eps
) {
    int hc_dim = dim * n_hc;
    int rows_d = has_inj ? (lr + n_hc) : lr;
    float inv_hc = 1.0f / (float)n_hc;

    float* d_res = (float*)d_res_buf;
    float* d_xn = (float*)d_work_buf;
    float* d_gate = d_xn + hc_dim;
    float* d_lo = d_gate + hc_dim;
    float* d_out = d_lo + rows_d; // [mixed (dim) | inj (n_hc)]
    float* d_inj = has_inj ? (d_out + dim) : nullptr;

    bool copy_inj = has_inj && h_inj != nullptr;
    size_t in_bytes = (size_t)hc_dim * sizeof(float);
    size_t out_bytes = ((size_t)dim + (copy_inj ? (size_t)n_hc : 0)) * sizeof(float);
    ensure_stream_and_pinned(in_bytes, out_bytes);
    memcpy(g_h_x, h_res_hc, in_bytes);
    if (cudaMemcpyAsync(d_res, g_h_x, in_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
        return -1;
    }
    k_qwen4_grouped_rmsnorm<<<n_hc, 256, 0, g_stream>>>(d_res, (const float*)d_norm_w, d_xn, dim, eps);
    if (airtier_cuda_matvec_dev_no_host(d_down_w, ty_down, d_xn, d_lo, rows_d, hc_dim) != 0) {
        return -2;
    }
    k_qwen4_scale_silu<<<1, 256, 0, g_stream>>>(d_lo, d_inj, lr, n_hc, inv_hc);
    if (ty_up == 4 && lr == 256) {
        k_qwen4_hc_up_q6k_256<<<(hc_dim + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)d_up_w, d_lo, d_gate, hc_dim);
    } else if (airtier_cuda_matvec_dev_no_host(d_up_w, ty_up, d_lo, d_gate, hc_dim, lr) != 0) {
        return -3;
    }
    k_qwen4_hc_gate_mean<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_xn, d_gate, d_out, dim, n_hc, inv_hc);

    if (cudaMemcpyAsync(g_h_out, d_out, (size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) {
        return -4;
    }
    if (copy_inj) {
        if (cudaMemcpyAsync(g_h_out + dim, d_inj, (size_t)n_hc * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) {
            return -4;
        }
    }
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
        return -5;
    }
    memcpy(h_mixed, g_h_out, (size_t)dim * sizeof(float));
    if (copy_inj) {
        memcpy(h_inj, g_h_out + dim, (size_t)n_hc * sizeof(float));
    }
    return 0;
}

// ============================================================================
// Batched SwiGLU shared + VRAM-pinned routed experts for qwen4exp.
// Launches ALL pinned experts + shared expert in ONE H2D + ONE D2H sync!
// ============================================================================

__global__ void k_qwen4_swiglu_inplace(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        g[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

struct Qwen4MoePtrs {
    const uint8_t* p[16];
};

// Batched fused gate+up+SiLU for up to 16 VRAM-pinned IQ4_XS experts in ONE launch.
// Grid: ((exp_ffn+15)/16, n_gpu), Block: 128. Reuses float4 activations across 8 dot products!
__global__ void k_qwen4_iq4_xs_gu_swiglu_batch(
    Qwen4MoePtrs g_ptrs,
    Qwen4MoePtrs u_ptrs,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int exp_ffn,
    int dim
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = (float)c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    int j = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= exp_ffn) return;
    int num_blocks = dim / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 136;
    const uint8_t* wg = g_ptrs.p[j];
    const uint8_t* wu = u_ptrs.p[j];
    const uint8_t* g0 = wg + (size_t)r_base * row_bytes;
    const uint8_t* g1 = (r_base + 1 < exp_ffn) ? (g0 + row_bytes) : g0;
    const uint8_t* g2 = (r_base + 2 < exp_ffn) ? (g1 + row_bytes) : g0;
    const uint8_t* g3 = (r_base + 3 < exp_ffn) ? (g2 + row_bytes) : g0;
    const uint8_t* u0 = wu + (size_t)r_base * row_bytes;
    const uint8_t* u1 = (r_base + 1 < exp_ffn) ? (u0 + row_bytes) : u0;
    const uint8_t* u2 = (r_base + 2 < exp_ffn) ? (u1 + row_bytes) : u0;
    const uint8_t* u3 = (r_base + 3 < exp_ffn) ? (u2 + row_bytes) : u0;
    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
    for (int si = lane; si < total_subs; si += 32) {
        int bi = si >> 3;
        int ib = si & 7;
        size_t boff = (size_t)bi * 136;
        size_t qoff = boff + 8 + ib * 16;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + ib * 32);
        float4 xlo[4], xhi[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            xlo[g] = __ldg(&xf4[g]);
            xhi[g] = __ldg(&xf4[g + 4]);
        }
        #define IQ4_ACC4(BASE, SUM) do { \
            float dl = qwen4_iq4_xs_d_scale((BASE) + boff, ib); \
            const uint32_t* qp = reinterpret_cast<const uint32_t*>((BASE) + qoff); \
            float bs = 0.0f; \
            _Pragma("unroll") \
            for (int g = 0; g < 4; ++g) { \
                uint32_t v = __ldg(&qp[g]); \
                bs += s_lut[v & 0x0Fu] * xlo[g].x + s_lut[(v >> 4) & 0x0Fu] * xhi[g].x \
                    + s_lut[(v >> 8) & 0x0Fu] * xlo[g].y + s_lut[(v >> 12) & 0x0Fu] * xhi[g].y \
                    + s_lut[(v >> 16) & 0x0Fu] * xlo[g].z + s_lut[(v >> 20) & 0x0Fu] * xhi[g].z \
                    + s_lut[(v >> 24) & 0x0Fu] * xlo[g].w + s_lut[(v >> 28) & 0x0Fu] * xhi[g].w; \
            } \
            (SUM) += dl * bs; \
        } while (0)
        IQ4_ACC4(g0, sg0); IQ4_ACC4(g1, sg1); IQ4_ACC4(g2, sg2); IQ4_ACC4(g3, sg3);
        IQ4_ACC4(u0, su0); IQ4_ACC4(u1, su1); IQ4_ACC4(u2, su2); IQ4_ACC4(u3, su3);
        #undef IQ4_ACC4
    }
    sg0 = warp_reduce_sum(sg0); sg1 = warp_reduce_sum(sg1); sg2 = warp_reduce_sum(sg2); sg3 = warp_reduce_sum(sg3);
    su0 = warp_reduce_sum(su0); su1 = warp_reduce_sum(su1); su2 = warp_reduce_sum(su2); su3 = warp_reduce_sum(su3);
    if (lane == 0) {
        float* dst = inter + (size_t)j * exp_ffn + r_base;
        dst[0] = (sg0 / (1.0f + expf(-sg0))) * su0;
        if (r_base + 1 < exp_ffn) dst[1] = (sg1 / (1.0f + expf(-sg1))) * su1;
        if (r_base + 2 < exp_ffn) dst[2] = (sg2 / (1.0f + expf(-sg2))) * su2;
        if (r_base + 3 < exp_ffn) dst[3] = (sg3 / (1.0f + expf(-sg3))) * su3;
    }
}

// Batched Q4_K down projection for up to 16 VRAM-pinned experts in ONE launch.
// Grid: ((dim+15)/16, n_gpu), Block: 128.
__global__ void k_qwen4_q4_k_dn_batch(
    Qwen4MoePtrs d_ptrs,
    const float* __restrict__ inter,
    float* __restrict__ outs,
    int dim,
    int exp_ffn
) {
    int j = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (blockIdx.x * 4 + warp) * 4;
    if (r_base >= dim) return;
    const uint8_t* w = d_ptrs.p[j];
    const float* x = inter + (size_t)j * exp_ffn;
    float* out = outs + (size_t)j * dim;
    int num_blocks = exp_ffn / 256;
    int total_subs = num_blocks * 8;
    size_t row_bytes = (size_t)num_blocks * 144;
    const uint8_t* r0 = w + (size_t)r_base * row_bytes;
    const uint8_t* r1 = (r_base + 1 < dim) ? (r0 + row_bytes) : r0;
    const uint8_t* r2 = (r_base + 2 < dim) ? (r1 + row_bytes) : r0;
    const uint8_t* r3 = (r_base + 3 < dim) ? (r2 + row_bytes) : r0;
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
    sum0 = warp_reduce_sum(sum0); sum1 = warp_reduce_sum(sum1); sum2 = warp_reduce_sum(sum2); sum3 = warp_reduce_sum(sum3);
    if (lane == 0) {
        out[r_base] = sum0;
        if (r_base + 1 < dim) out[r_base + 1] = sum1;
        if (r_base + 2 < dim) out[r_base + 2] = sum2;
        if (r_base + 3 < dim) out[r_base + 3] = sum3;
    }
}

int airtier_cuda_qwen4_moe_pinned_launch(
    const void* d_sg, int ty_sg,
    const void* d_su, int ty_su,
    const void* d_sd, int ty_sd,
    int sh_ffn,
    const void* const* d_g_ptrs,
    const void* const* d_u_ptrs,
    const void* const* d_d_ptrs,
    int ty_g, int ty_u, int ty_d,
    int n_gpu,
    int dim,
    int exp_ffn,
    void* d_x_buf,
    void* d_work_buf,
    const float* h_cur,
    int copy_sh,
    int copy_gpu
) {
    if (n_gpu > 16) return -1;
    float* d_x = (float*)d_x_buf;
    int max_ffn = sh_ffn > exp_ffn ? sh_ffn : exp_ffn;
    // Layout of d_work_buf: [g (max_ffn) | u (max_ffn) | sh_out (dim) | gpu_outs (n_gpu * dim) | inter (n_gpu * exp_ffn)]
    float* d_g = (float*)d_work_buf;
    float* d_u = d_g + max_ffn;
    float* d_sh_out = d_u + max_ffn;
    float* d_gpu_outs = d_sh_out + (sh_ffn > 0 ? dim : 0);
    float* d_inter = d_gpu_outs + (size_t)n_gpu * dim;

    size_t in_bytes = (size_t)dim * sizeof(float);
    size_t out_floats = (copy_sh ? (size_t)dim : 0) + (copy_gpu ? (size_t)n_gpu * dim : 0);
    ensure_stream_and_pinned(in_bytes, out_floats * sizeof(float));
    memcpy(g_h_x, h_cur, in_bytes);
    if (cudaMemcpyAsync(d_x, g_h_x, in_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
        return -1;
    }

    if (sh_ffn > 0 && d_sg != nullptr && d_su != nullptr && d_sd != nullptr) {
        if (airtier_cuda_matvec_dev_no_host(d_sg, ty_sg, d_x, d_g, sh_ffn, dim) != 0) return -2;
        if (airtier_cuda_matvec_dev_no_host(d_su, ty_su, d_x, d_u, sh_ffn, dim) != 0) return -2;
        k_qwen4_swiglu_inplace<<<(sh_ffn + 255) / 256, 256, 0, g_stream>>>(d_g, d_u, sh_ffn);
        if (airtier_cuda_matvec_dev_no_host(d_sd, ty_sd, d_g, d_sh_out, dim, sh_ffn) != 0) return -2;
    }

    if (n_gpu > 0 && ty_g == GGML_IQ4_XS && ty_u == GGML_IQ4_XS && ty_d == GGML_Q4_K
        && (dim % 256) == 0 && (exp_ffn % 256) == 0) {
        Qwen4MoePtrs gp = {}, up = {}, dp = {};
        for (int j = 0; j < n_gpu; ++j) {
            gp.p[j] = (const uint8_t*)d_g_ptrs[j];
            up.p[j] = (const uint8_t*)d_u_ptrs[j];
            dp.p[j] = (const uint8_t*)d_d_ptrs[j];
        }
        dim3 grid_gu((exp_ffn + 15) / 16, n_gpu);
        k_qwen4_iq4_xs_gu_swiglu_batch<<<grid_gu, 128, 0, g_stream>>>(gp, up, d_x, d_inter, exp_ffn, dim);
        dim3 grid_dn((dim + 15) / 16, n_gpu);
        k_qwen4_q4_k_dn_batch<<<grid_dn, 128, 0, g_stream>>>(dp, d_inter, d_gpu_outs, dim, exp_ffn);
        if (cudaGetLastError() != cudaSuccess) return -3;
    } else {
        for (int j = 0; j < n_gpu; ++j) {
            if (airtier_cuda_matvec_dev_no_host(d_g_ptrs[j], ty_g, d_x, d_g, exp_ffn, dim) != 0) return -3;
            if (airtier_cuda_matvec_dev_no_host(d_u_ptrs[j], ty_u, d_x, d_u, exp_ffn, dim) != 0) return -3;
            k_qwen4_swiglu_inplace<<<(exp_ffn + 255) / 256, 256, 0, g_stream>>>(d_g, d_u, exp_ffn);
            if (airtier_cuda_matvec_dev_no_host(d_d_ptrs[j], ty_d, d_g, d_gpu_outs + (size_t)j * dim, dim, exp_ffn) != 0) return -3;
        }
    }

    if (copy_sh) {
        if (cudaMemcpyAsync(g_h_out, d_sh_out, (size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) {
            return -4;
        }
    }
    if (copy_gpu) {
        float* dst = g_h_out + (copy_sh ? (size_t)dim : 0);
        if (cudaMemcpyAsync(dst, d_gpu_outs, (size_t)n_gpu * dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) {
            return -4;
        }
    }
    // Kick WDDM on Windows so the command buffer flushes to the GPU immediately
    // instead of waiting until cudaStreamSynchronize() after CPU MoE completes.
    (void)cudaStreamQuery(g_stream);
    return 0;
}

int airtier_cuda_qwen4_moe_pinned_sync(
    int n_gpu,
    int dim,
    float* h_sh_out,
    float* h_gpu_outs
) {
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
        return -5;
    }
    bool copy_sh = h_sh_out != nullptr;
    bool copy_gpu = n_gpu > 0 && h_gpu_outs != nullptr;
    if (copy_sh) {
        memcpy(h_sh_out, g_h_out, (size_t)dim * sizeof(float));
    }
    if (copy_gpu) {
        memcpy(h_gpu_outs, g_h_out + (copy_sh ? (size_t)dim : 0), (size_t)n_gpu * dim * sizeof(float));
    }
    return 0;
}

int airtier_cuda_qwen4_moe_pinned_dev(
    const void* d_sg, int ty_sg,
    const void* d_su, int ty_su,
    const void* d_sd, int ty_sd,
    int sh_ffn,
    const void* const* d_g_ptrs,
    const void* const* d_u_ptrs,
    const void* const* d_d_ptrs,
    int ty_g, int ty_u, int ty_d,
    int n_gpu,
    int dim,
    int exp_ffn,
    void* d_x_buf,
    void* d_work_buf,
    const float* h_cur,
    float* h_sh_out,
    float* h_gpu_outs
) {
    int copy_sh = (sh_ffn > 0 && h_sh_out != nullptr) ? 1 : 0;
    int copy_gpu = (n_gpu > 0 && h_gpu_outs != nullptr) ? 1 : 0;
    int rc = airtier_cuda_qwen4_moe_pinned_launch(
        d_sg, ty_sg, d_su, ty_su, d_sd, ty_sd, sh_ffn,
        d_g_ptrs, d_u_ptrs, d_d_ptrs, ty_g, ty_u, ty_d,
        n_gpu, dim, exp_ffn, d_x_buf, d_work_buf, h_cur, copy_sh, copy_gpu
    );
    if (rc != 0) return rc;
    return airtier_cuda_qwen4_moe_pinned_sync(
        n_gpu, dim, copy_sh ? h_sh_out : nullptr, copy_gpu ? h_gpu_outs : nullptr
    );
}

// ============================================================================
// Fused Gated-DeltaNet (GDN) step for qwen4exp (keeps ssm/conv states in VRAM).
// Matches qwen4exp.rs::run_gdn (kh = h % n_k, sigmoid output gate).
// ============================================================================

__global__ void k_qwen4_gdn_conv1d_silu(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_conv,
    int conv_ch,
    int conv_k
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_ch) return;
    int hist = conv_k - 1;
    const float* w = conv_w + (size_t)c * conv_k;
    float acc = 0.0f;
    for (int t = 0; t < hist; ++t) {
        acc += w[t] * conv_state[(size_t)t * conv_ch + c];
    }
    float cur = qkv[c];
    acc += w[hist] * cur;
    qkv_conv[c] = acc / (1.0f + expf(-acc));
    for (int t = 0; t + 1 < hist; ++t) {
        conv_state[(size_t)t * conv_ch + c] = conv_state[(size_t)(t + 1) * conv_ch + c];
    }
    if (hist > 0) {
        conv_state[(size_t)(hist - 1) * conv_ch + c] = cur;
    }
}

// Grid: (n_v), Block: (256) = 2 threads per column `vi` (each owns 64 state floats in registers).
// Cuts `ssm_state` DRAM traffic in HALF: 1 read + 1 write instead of 2 reads + 2 writes!
// Supports head_k == head_v == 128.
__global__ void k_qwen4_gdn_step(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state,
    float* __restrict__ y_norm,
    int n_k,
    int n_v,
    int head_k,
    float eps
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int vi = tid & 127;
    int half = tid >> 7;
    if (h >= n_v) return;

    int key_dim = head_k * n_k;
    int kh = h % n_k;
    const float* q_all = qkv_conv;
    const float* k_all = qkv_conv + key_dim;
    const float* v_all = qkv_conv + 2 * key_dim;

    float qv = (half == 0) ? q_all[(size_t)kh * head_k + vi] : 0.0f;
    float kv = (half == 0) ? k_all[(size_t)kh * head_k + vi] : 0.0f;
    float vv = v_all[(size_t)h * head_k + vi];

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_sk[2][128];
    __shared__ float s_yv[2][128];
    __shared__ float s_k_inv;
    __shared__ float s_q_inv;
    __shared__ float s_rms_inv;

    float k_ss = block_reduce_sum_warp(kv * kv);
    if (tid == 0) {
        s_k_inv = 1.0f / fmaxf(sqrtf(k_ss), eps);
    }
    __syncthreads();
    float q_ss = block_reduce_sum_warp(qv * qv);
    if (tid == 0) {
        float q_scale = rsqrtf((float)head_k);
        s_q_inv = q_scale / fmaxf(sqrtf(q_ss), eps);
    }
    __syncthreads();

    if (half == 0) {
        s_k[vi] = kv * s_k_inv;
        s_q[vi] = qv * s_q_inv;
    }
    __syncthreads();

    float beta = 1.0f / (1.0f + expf(-ba[h]));
    float alpha = ba[n_v + h] + ssm_dt[h];
    float sp = fmaxf(alpha, -20.0f);
    sp = (sp > 20.0f) ? sp : log1pf(expf(sp));
    float g = expf(ssm_a[h] * sp);

    float* st = ssm_state + (size_t)h * head_k * head_k;
    int k_start = half * 64;
    float reg[64];
    float sk_part = 0.0f;
    #pragma unroll 4
    for (int ki = 0; ki < 64; ++ki) {
        float v = st[(size_t)(k_start + ki) * head_k + vi];
        reg[ki] = v;
        sk_part += v * s_k[k_start + ki];
    }
    s_sk[half][vi] = sk_part;
    __syncthreads();

    // Factor scalar `g` out of the dot product: sum((st*g)*k) == sum(st*k) * g.
    float sk = beta * (vv - (s_sk[0][vi] + s_sk[1][vi]) * g);
    float y_part = 0.0f;
    #pragma unroll 4
    for (int ki = 0; ki < 64; ++ki) {
        float sv = reg[ki] * g + s_k[k_start + ki] * sk;
        st[(size_t)(k_start + ki) * head_k + vi] = sv;
        y_part += sv * s_q[k_start + ki];
    }
    s_yv[half][vi] = y_part;
    __syncthreads();

    float yv = (half == 0) ? (s_yv[0][vi] + s_yv[1][vi]) : 0.0f;
    float y_ss = block_reduce_sum_warp(yv * yv);
    if (tid == 0) {
        s_rms_inv = rsqrtf(y_ss / (float)head_k + eps);
    }
    __syncthreads();
    if (half == 0) {
        float zv = z[(size_t)h * head_k + vi];
        float sig_z = 1.0f / (1.0f + expf(-zv));
        y_norm[(size_t)h * head_k + vi] = yv * s_rms_inv * ssm_norm[vi] * sig_z;
    }
}

int airtier_cuda_qwen4_gdn_step_dev(
    const void* d_qkvz_w, int ty_qkvz,
    const void* d_ba_w, int ty_ba,
    const void* d_out_w, int ty_out,
    const void* d_conv_w,
    const void* d_ssm_a,
    const void* d_ssm_dt,
    const void* d_ssm_norm,
    void* d_ssm_state,
    void* d_conv_state,
    void* d_x_buf,
    void* d_work_buf,
    const float* h_cur,
    float* h_out,
    int dim, int n_k, int n_v, int head_k, int conv_k, float eps
) {
    if (head_k != 128) return -1;
    int key_dim = head_k * n_k;
    int value_dim = head_k * n_v;
    int conv_ch = key_dim * 2 + value_dim;
    int qkvz_rows = conv_ch + value_dim;

    float* d_x = (float*)d_x_buf;
    // Layout of d_work_buf: [qkvz (conv_ch+value_dim) | ba (2*n_v) | qkv_conv (conv_ch) | y_norm (value_dim) | out (dim)]
    float* d_qkvz = (float*)d_work_buf;
    float* d_ba = d_qkvz + qkvz_rows;
    float* d_qkv_conv = d_ba + 2 * n_v;
    float* d_y_norm = d_qkv_conv + conv_ch;
    float* d_out = d_y_norm + value_dim;

    size_t bytes = (size_t)dim * sizeof(float);
    ensure_stream_and_pinned(bytes, bytes);
    memcpy(g_h_x, h_cur, bytes);
    if (cudaMemcpyAsync(d_x, g_h_x, bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
        return -1;
    }
    if (airtier_cuda_matvec_dev_no_host(d_qkvz_w, ty_qkvz, d_x, d_qkvz, qkvz_rows, dim) != 0) return -2;
    if (airtier_cuda_matvec_dev_no_host(d_ba_w, ty_ba, d_x, d_ba, 2 * n_v, dim) != 0) return -2;
    k_qwen4_gdn_conv1d_silu<<<(conv_ch + 255) / 256, 256, 0, g_stream>>>(
        d_qkvz, (const float*)d_conv_w, (float*)d_conv_state, d_qkv_conv, conv_ch, conv_k);
    k_qwen4_gdn_step<<<n_v, 256, 0, g_stream>>>(
        d_qkv_conv, d_qkvz + conv_ch, d_ba,
        (const float*)d_ssm_a, (const float*)d_ssm_dt, (const float*)d_ssm_norm,
        (float*)d_ssm_state, d_y_norm, n_k, n_v, head_k, eps);
    if (airtier_cuda_matvec_dev_no_host(d_out_w, ty_out, d_y_norm, d_out, dim, value_dim) != 0) return -3;
    if (cudaMemcpyAsync(g_h_out, d_out, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) {
        return -4;
    }
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
        return -5;
    }
    memcpy(h_out, g_h_out, bytes);
    return 0;
}

// Device-side Hyper-Connections residual combine: res_hc[c] += 2*sigmoid(inj[c]) * sub.
__global__ void k_qwen4_hc_combine(
    float* __restrict__ res_hc,
    const float* __restrict__ sub,
    const float* __restrict__ inj,
    int dim,
    int n_hc
) {
    int c = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim || c >= n_hc) return;
    float w = 2.0f / (1.0f + expf(-inj[c]));
    res_hc[(size_t)c * dim + i] += sub[i] * w;
}

static int qwen4_load_res_in(
    float* d_res,
    const float* h_res_in,
    const float* h_prev_sub,
    const float* h_prev_inj,
    float* d_tmp_sub,
    float* d_tmp_inj,
    int dim,
    int n_hc
) {
    if (d_res == nullptr) return -1;
    int hc_dim = dim * n_hc;
    if (h_res_in != nullptr) {
        size_t in_bytes = (size_t)hc_dim * sizeof(float);
        memcpy(g_h_x, h_res_in, in_bytes);
        if (cudaMemcpyAsync(d_res, g_h_x, in_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
            return -1;
        }
    } else if (h_prev_sub != nullptr && h_prev_inj != nullptr) {
        size_t sb = (size_t)dim * sizeof(float);
        size_t ib = (size_t)n_hc * sizeof(float);
        memcpy(g_h_x, h_prev_sub, sb);
        memcpy(g_h_x + dim, h_prev_inj, ib);
        if (cudaMemcpyAsync(d_tmp_sub, g_h_x, sb, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
        if (cudaMemcpyAsync(d_tmp_inj, g_h_x + dim, ib, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
        dim3 grid((dim + 255) / 256, n_hc);
        k_qwen4_hc_combine<<<grid, 256, 0, g_stream>>>(d_res, d_tmp_sub, d_tmp_inj, dim, n_hc);
    }
    return 0;
}

int airtier_cuda_qwen4_get_res(const void* d_res, float* h_res_out, int hc_dim) {
    if (d_res == nullptr || h_res_out == nullptr) return -1;
    size_t bytes = (size_t)hc_dim * sizeof(float);
    ensure_stream_and_pinned(0, bytes);
    if (cudaMemcpyAsync(g_h_out, d_res, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -2;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -3;
    memcpy(h_res_out, g_h_out, bytes);
    return 0;
}

int airtier_cuda_graph_exec_destroy(void* exec) {
    if (exec == nullptr) return 0;
    return cudaGraphExecDestroy((cudaGraphExec_t)exec) == cudaSuccess ? 0 : -1;
}

static int qwen4_recurrent_core_launch(
    const void* hc_a_norm, const void* hc_a_down, int ty_a_down, const void* hc_a_up, int ty_a_up,
    const void* g_qkvz_w, int ty_qkvz,
    const void* g_ba_w, int ty_ba,
    const void* g_out_w, int ty_out,
    const void* g_conv_w, const void* g_ssm_a, const void* g_ssm_dt, const void* g_ssm_norm,
    void* d_ssm_state, void* d_conv_state,
    const void* hc_f_norm, const void* hc_f_down, int ty_f_down, const void* hc_f_up, int ty_f_up,
    const void* gate_w, int ty_gate, int n_exp,
    float* d_res, float* d_xn, float* d_gate, float* d_lo, float* d_mixed,
    float* d_inj_a, float* d_inj_f, float* d_qkvz, float* d_ba,
    float* d_qkv_conv, float* d_y_norm, float* d_sub, float* d_logits,
    int dim, int n_hc, int lr, int n_k, int n_v, int head_k, int conv_k, float eps
) {
    int hc_dim = dim * n_hc;
    int rows_d = lr + n_hc;
    float inv_hc = 1.0f / (float)n_hc;
    int key_dim = head_k * n_k;
    int value_dim = head_k * n_v;
    int conv_ch = key_dim * 2 + value_dim;
    int qkvz_rows = conv_ch + value_dim;

    // Stage 1: HC-attn mix -> d_mixed (cur), d_inj_a.
    k_qwen4_grouped_rmsnorm<<<n_hc, 256, 0, g_stream>>>(d_res, (const float*)hc_a_norm, d_xn, dim, eps);
    if (airtier_cuda_matvec_dev_no_host(hc_a_down, ty_a_down, d_xn, d_lo, rows_d, hc_dim) != 0) return -2;
    k_qwen4_scale_silu<<<1, 256, 0, g_stream>>>(d_lo, d_inj_a, lr, n_hc, inv_hc);
    if (ty_a_up == 4 && lr == 256) {
        k_qwen4_hc_up_q6k_256<<<(hc_dim + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)hc_a_up, d_lo, d_gate, hc_dim);
    } else if (airtier_cuda_matvec_dev_no_host(hc_a_up, ty_a_up, d_lo, d_gate, hc_dim, lr) != 0) {
        return -3;
    }
    k_qwen4_hc_gate_mean<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_xn, d_gate, d_mixed, dim, n_hc, inv_hc);

    // Stage 2: GDN step on d_mixed -> d_sub.
    if (airtier_cuda_matvec_dev_no_host(g_qkvz_w, ty_qkvz, d_mixed, d_qkvz, qkvz_rows, dim) != 0) return -2;
    if (airtier_cuda_matvec_dev_no_host(g_ba_w, ty_ba, d_mixed, d_ba, 2 * n_v, dim) != 0) return -2;
    k_qwen4_gdn_conv1d_silu<<<(conv_ch + 255) / 256, 256, 0, g_stream>>>(
        d_qkvz, (const float*)g_conv_w, (float*)d_conv_state, d_qkv_conv, conv_ch, conv_k);
    k_qwen4_gdn_step<<<n_v, 256, 0, g_stream>>>(
        d_qkv_conv, d_qkvz + conv_ch, d_ba,
        (const float*)g_ssm_a, (const float*)g_ssm_dt, (const float*)g_ssm_norm,
        (float*)d_ssm_state, d_y_norm, n_k, n_v, head_k, eps);
    if (airtier_cuda_matvec_dev_no_host(g_out_w, ty_out, d_y_norm, d_sub, dim, value_dim) != 0) return -3;

    // Stage 3: device hc_combine into d_res.
    {
        dim3 grid((dim + 255) / 256, n_hc);
        k_qwen4_hc_combine<<<grid, 256, 0, g_stream>>>(d_res, d_sub, d_inj_a, dim, n_hc);
    }

    // Stage 4: HC-ffn mix -> d_mixed (cur_moe), d_inj_f.
    k_qwen4_grouped_rmsnorm<<<n_hc, 256, 0, g_stream>>>(d_res, (const float*)hc_f_norm, d_xn, dim, eps);
    if (airtier_cuda_matvec_dev_no_host(hc_f_down, ty_f_down, d_xn, d_lo, rows_d, hc_dim) != 0) return -2;
    k_qwen4_scale_silu<<<1, 256, 0, g_stream>>>(d_lo, d_inj_f, lr, n_hc, inv_hc);
    if (ty_f_up == 4 && lr == 256) {
        k_qwen4_hc_up_q6k_256<<<(hc_dim + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)hc_f_up, d_lo, d_gate, hc_dim);
    } else if (airtier_cuda_matvec_dev_no_host(hc_f_up, ty_f_up, d_lo, d_gate, hc_dim, lr) != 0) {
        return -3;
    }
    k_qwen4_hc_gate_mean<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_xn, d_gate, d_mixed, dim, n_hc, inv_hc);

    // Stage 5: MoE router logits from d_mixed (cur_moe).
    if (airtier_cuda_matvec_dev_no_host(gate_w, ty_gate, d_mixed, d_logits, n_exp, dim) != 0) return -2;
    return 0;
}

// Fused single-sync recurrent layer:
//   HC-attn mix -> GDN step -> device hc_combine -> HC-ffn mix.
// Keeps `res_hc` on device between stages; if h_res_in==nullptr reuses persistent `d_res_buf`
// (applying optional h_prev_sub/h_prev_inj combine first), and if h_res_out==nullptr skips D2H!
// When `io_graph_exec != nullptr`, captures the pure-device core once into a CUDA Graph.
int airtier_cuda_qwen4_recurrent_layer_graph_dev(
    const void* hc_a_norm, const void* hc_a_down, int ty_a_down, const void* hc_a_up, int ty_a_up,
    const void* g_qkvz_w, int ty_qkvz,
    const void* g_ba_w, int ty_ba,
    const void* g_out_w, int ty_out,
    const void* g_conv_w, const void* g_ssm_a, const void* g_ssm_dt, const void* g_ssm_norm,
    void* d_ssm_state, void* d_conv_state,
    const void* hc_f_norm, const void* hc_f_down, int ty_f_down, const void* hc_f_up, int ty_f_up,
    const void* gate_w, int ty_gate, int n_exp,
    void* d_work_buf,
    const float* h_res_in, float* h_res_out, float* h_cur_out, float* h_inj_out,
    float* h_logits_out,
    int dim, int n_hc, int lr, int n_k, int n_v, int head_k, int conv_k, float eps,
    const float* h_prev_sub, const float* h_prev_inj, void* d_res_buf,
    void** io_graph_exec
) {
    if (head_k != 128) return -1;
    int hc_dim = dim * n_hc;
    int rows_d = lr + n_hc;
    int key_dim = head_k * n_k;
    int value_dim = head_k * n_v;
    int conv_ch = key_dim * 2 + value_dim;
    int qkvz_rows = conv_ch + value_dim;

    float* d_xn = ((float*)d_work_buf) + hc_dim;
    float* d_gate = d_xn + hc_dim;
    float* d_lo = d_gate + hc_dim;
    float* d_mixed = d_lo + rows_d;
    float* d_inj_a = d_mixed + dim;
    float* d_inj_f = d_inj_a + n_hc;
    float* d_qkvz = d_inj_f + n_hc;
    float* d_ba = d_qkvz + qkvz_rows;
    float* d_qkv_conv = d_ba + 2 * n_v;
    float* d_y_norm = d_qkv_conv + conv_ch;
    float* d_sub = d_y_norm + value_dim;
    float* d_logits = d_sub + dim;

    bool copy_res_out = (h_res_out != nullptr);
    size_t in_bytes = (h_res_in != nullptr) ? (size_t)hc_dim * sizeof(float)
                    : (h_prev_sub != nullptr ? (size_t)(dim + n_hc) * sizeof(float) : 0);
    size_t out_bytes = ((copy_res_out ? (size_t)hc_dim : 0) + dim + n_hc + n_exp) * sizeof(float);
    ensure_stream_and_pinned(in_bytes, out_bytes);
    float* d_res = (float*)d_res_buf;
    if (qwen4_load_res_in(d_res, h_res_in, h_prev_sub, h_prev_inj, d_sub, d_inj_a, dim, n_hc) != 0) {
        return -1;
    }

    bool graph_done = false;
    if (io_graph_exec != nullptr && *io_graph_exec != nullptr) {
        if (cudaGraphLaunch((cudaGraphExec_t)(*io_graph_exec), g_stream) == cudaSuccess) {
            graph_done = true;
        }
    } else if (io_graph_exec != nullptr) {
        if (cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            int lrc = qwen4_recurrent_core_launch(
                hc_a_norm, hc_a_down, ty_a_down, hc_a_up, ty_a_up,
                g_qkvz_w, ty_qkvz, g_ba_w, ty_ba, g_out_w, ty_out,
                g_conv_w, g_ssm_a, g_ssm_dt, g_ssm_norm, d_ssm_state, d_conv_state,
                hc_f_norm, hc_f_down, ty_f_down, hc_f_up, ty_f_up,
                gate_w, ty_gate, n_exp,
                d_res, d_xn, d_gate, d_lo, d_mixed, d_inj_a, d_inj_f,
                d_qkvz, d_ba, d_qkv_conv, d_y_norm, d_sub, d_logits,
                dim, n_hc, lr, n_k, n_v, head_k, conv_k, eps
            );
            cudaGraph_t graph = nullptr;
            if (cudaStreamEndCapture(g_stream, &graph) == cudaSuccess && lrc == 0 && graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                    *io_graph_exec = (void*)exec;
                    if (cudaGraphLaunch(exec, g_stream) == cudaSuccess) {
                        graph_done = true;
                    }
                }
                cudaGraphDestroy(graph);
            } else {
                if (graph != nullptr) cudaGraphDestroy(graph);
                if (lrc != 0) return lrc;
            }
        }
    }

    if (!graph_done) {
        int lrc = qwen4_recurrent_core_launch(
            hc_a_norm, hc_a_down, ty_a_down, hc_a_up, ty_a_up,
            g_qkvz_w, ty_qkvz, g_ba_w, ty_ba, g_out_w, ty_out,
            g_conv_w, g_ssm_a, g_ssm_dt, g_ssm_norm, d_ssm_state, d_conv_state,
            hc_f_norm, hc_f_down, ty_f_down, hc_f_up, ty_f_up,
            gate_w, ty_gate, n_exp,
            d_res, d_xn, d_gate, d_lo, d_mixed, d_inj_a, d_inj_f,
            d_qkvz, d_ba, d_qkv_conv, d_y_norm, d_sub, d_logits,
            dim, n_hc, lr, n_k, n_v, head_k, conv_k, eps
        );
        if (lrc != 0) return lrc;
    }

    size_t roff = 0;
    if (copy_res_out) {
        if (cudaMemcpyAsync(g_h_out + roff, d_res, (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -4;
        roff += hc_dim;
    }
    if (cudaMemcpyAsync(g_h_out + roff, d_mixed, (size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -4;
    if (cudaMemcpyAsync(g_h_out + roff + dim, d_inj_f, (size_t)n_hc * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -4;
    if (cudaMemcpyAsync(g_h_out + roff + dim + n_hc, d_logits, (size_t)n_exp * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -4;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
        return -5;
    }
    if (copy_res_out) {
        memcpy(h_res_out, g_h_out, (size_t)hc_dim * sizeof(float));
    }
    memcpy(h_cur_out, g_h_out + roff, (size_t)dim * sizeof(float));
    memcpy(h_inj_out, g_h_out + roff + dim, (size_t)n_hc * sizeof(float));
    memcpy(h_logits_out, g_h_out + roff + dim + n_hc, (size_t)n_exp * sizeof(float));
    return 0;
}

int airtier_cuda_qwen4_recurrent_layer_dev(
    const void* hc_a_norm, const void* hc_a_down, int ty_a_down, const void* hc_a_up, int ty_a_up,
    const void* g_qkvz_w, int ty_qkvz,
    const void* g_ba_w, int ty_ba,
    const void* g_out_w, int ty_out,
    const void* g_conv_w, const void* g_ssm_a, const void* g_ssm_dt, const void* g_ssm_norm,
    void* d_ssm_state, void* d_conv_state,
    const void* hc_f_norm, const void* hc_f_down, int ty_f_down, const void* hc_f_up, int ty_f_up,
    const void* gate_w, int ty_gate, int n_exp,
    void* d_work_buf,
    const float* h_res_in, float* h_res_out, float* h_cur_out, float* h_inj_out,
    float* h_logits_out,
    int dim, int n_hc, int lr, int n_k, int n_v, int head_k, int conv_k, float eps,
    const float* h_prev_sub, const float* h_prev_inj, void* d_res_buf
) {
    return airtier_cuda_qwen4_recurrent_layer_graph_dev(
        hc_a_norm, hc_a_down, ty_a_down, hc_a_up, ty_a_up,
        g_qkvz_w, ty_qkvz, g_ba_w, ty_ba, g_out_w, ty_out,
        g_conv_w, g_ssm_a, g_ssm_dt, g_ssm_norm, d_ssm_state, d_conv_state,
        hc_f_norm, hc_f_down, ty_f_down, hc_f_up, ty_f_up,
        gate_w, ty_gate, n_exp, d_work_buf,
        h_res_in, h_res_out, h_cur_out, h_inj_out, h_logits_out,
        dim, n_hc, lr, n_k, n_v, head_k, conv_k, eps,
        h_prev_sub, h_prev_inj, d_res_buf, nullptr
    );
}

// ============================================================================
// Fused full-attention layer for qwen4exp (single sync per layer).
// HC-attn mix -> QKV projections -> per-head RMSNorm + partial NeoX RoPE ->
// GPU decode attention over [history | current] -> gated output -> attn output
// projection -> device hc_combine -> HC-ffn mix -> MoE router logits.
// ============================================================================

__device__ __forceinline__ float warp_reduce_max_dev(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// One warp per head: RMSNorm over head_dim, then partial NeoX RoPE over first rope_dim.
__global__ void k_qwen4_qk_norm_rope(
    const float* __restrict__ q_full,
    float* __restrict__ q_out,
    float* __restrict__ k_inout,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    int pos,
    float theta,
    float eps
) {
    int idx = blockIdx.x;
    bool is_q = idx < n_heads;
    int h = is_q ? idx : idx - n_heads;
    if (!is_q && h >= n_kv_heads) return;
    int lane = threadIdx.x & 31;
    const float* src = is_q ? (q_full + (size_t)h * 2 * head_dim)
                            : (k_inout + (size_t)h * head_dim);
    float* dst = is_q ? (q_out + (size_t)h * head_dim)
                      : (k_inout + (size_t)h * head_dim);
    const float* w = is_q ? q_norm_w : k_norm_w;
    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = src[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    // Broadcast the lane-0 total to the whole warp: every lane writes dst elements,
    // so each lane must use the full-head sum (shfl_down leaves partial sums in lanes > 0).
    ss = __shfl_sync(0xffffffff, ss, 0);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    for (int i = lane; i < head_dim; i += 32) {
        dst[i] = src[i] * inv * w[i];
    }
    __syncwarp();
    if (rope_dim > 0) {
        int half = rope_dim >> 1;
        for (int i = lane; i < half; i += 32) {
            float freq = powf(theta, -(2.0f * (float)i) / (float)rope_dim);
            float angle = (float)pos * freq;
            float s = sinf(angle);
            float c = cosf(angle);
            float x0 = dst[i];
            float x1 = dst[i + half];
            dst[i] = x0 * c - x1 * s;
            dst[i + half] = x0 * s + x1 * c;
        }
        __syncwarp();
    }
}

// Decode attention for one query token over n_cells = pos+1 cached+current K/V.
// Grid = n_heads blocks, blockDim = 256 (or >= head_dim). Dynamic shared:
// [head_dim q floats | n_cells scores | 8 warp-reduction slots].
__global__ void k_qwen4_attn_decode(
    const float* __restrict__ q_norm,
    const float* __restrict__ q_full,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    float* __restrict__ attn_out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int n_cells
) {
    extern __shared__ float smem[];
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = nthreads >> 5;
    float* sq = smem;
    float* ss = sq + head_dim;
    float* red = ss + n_cells;

    for (int i = tid; i < head_dim; i += nthreads) {
        sq[i] = q_norm[(size_t)h * head_dim + i];
    }
    __syncthreads();

    int repeat = n_heads / n_kv_heads;
    int kvh = h / repeat;
    int kv_dim = n_kv_heads * head_dim;
    float scale = rsqrtf((float)head_dim);
    for (int t = warp; t < n_cells; t += nwarps) {
        const float* kt = k_all + (size_t)t * kv_dim + (size_t)kvh * head_dim;
        float dot = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            dot += sq[i] * kt[i];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) ss[t] = dot * scale;
    }
    __syncthreads();

    float lmax = -INFINITY;
    for (int t = tid; t < n_cells; t += nthreads) {
        lmax = fmaxf(lmax, ss[t]);
    }
    lmax = warp_reduce_max_dev(lmax);
    if (lane == 0) red[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? red[lane] : -INFINITY;
        v = warp_reduce_max_dev(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float mx = red[0];

    float lsum = 0.0f;
    for (int t = tid; t < n_cells; t += nthreads) {
        float e = expf(ss[t] - mx);
        ss[t] = e;
        lsum += e;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) red[0] = 1.0f / v;
    }
    __syncthreads();
    float inv_sum = red[0];
    for (int t = tid; t < n_cells; t += nthreads) {
        ss[t] *= inv_sum;
    }
    __syncthreads();

    // Each thread owns output dims i = tid, tid+nthreads, ...
    for (int i = tid; i < head_dim; i += nthreads) {
        float acc = 0.0f;
        for (int t = 0; t < n_cells; ++t) {
            acc += ss[t] * v_all[(size_t)t * kv_dim + (size_t)kvh * head_dim + i];
        }
        float gate = q_full[(size_t)(2 * h + 1) * head_dim + i];
        attn_out[(size_t)h * head_dim + i] = acc / (1.0f + expf(-gate));
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_qwen4_attn_decode_f16(
    const float* __restrict__ q_norm,
    const float* __restrict__ q_full,
    const __half* __restrict__ k_all,
    const __half* __restrict__ v_all,
    float* __restrict__ attn_out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int n_cells
) {
    extern __shared__ float smem[];
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = nthreads >> 5;
    float* sq = smem;
    float* ss = sq + head_dim;
    float* red = ss + n_cells;

    for (int i = tid; i < head_dim; i += nthreads) {
        sq[i] = q_norm[(size_t)h * head_dim + i];
    }
    __syncthreads();

    int repeat = n_heads / n_kv_heads;
    int kvh = h / repeat;
    int kv_dim = n_kv_heads * head_dim;
    float scale = rsqrtf((float)head_dim);
    for (int t = warp; t < n_cells; t += nwarps) {
        const __half* kt = k_all + (size_t)t * kv_dim + (size_t)kvh * head_dim;
        float dot = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            dot += sq[i] * __half2float(kt[i]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) ss[t] = dot * scale;
    }
    __syncthreads();

    float lmax = -INFINITY;
    for (int t = tid; t < n_cells; t += nthreads) {
        lmax = fmaxf(lmax, ss[t]);
    }
    lmax = warp_reduce_max_dev(lmax);
    if (lane == 0) red[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? red[lane] : -INFINITY;
        v = warp_reduce_max_dev(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float mx = red[0];

    float lsum = 0.0f;
    for (int t = tid; t < n_cells; t += nthreads) {
        float e = expf(ss[t] - mx);
        ss[t] = e;
        lsum += e;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) red[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) red[0] = 1.0f / v;
    }
    __syncthreads();
    float inv_sum = red[0];
    for (int t = tid; t < n_cells; t += nthreads) {
        ss[t] *= inv_sum;
    }
    __syncthreads();

    for (int i = tid; i < head_dim; i += nthreads) {
        float acc = 0.0f;
        for (int t = 0; t < n_cells; ++t) {
            acc += ss[t] * __half2float(v_all[(size_t)t * kv_dim + (size_t)kvh * head_dim + i]);
        }
        float gate = q_full[(size_t)(2 * h + 1) * head_dim + i];
        attn_out[(size_t)h * head_dim + i] = acc / (1.0f + expf(-gate));
    }
}

// When `d_kv_cache_buf != nullptr && io_kv_cached_len != nullptr`, reuses the persistent
// per-layer device KV buffer (stored in FP16 to halve VRAM and bandwidth) so sequential
// decode skips the O(pos) H2D history upload and appends only the 1 new (k, v) token on GPU.
int airtier_cuda_qwen4_full_attn_layer_delta_dev(
    const void* hc_a_norm, const void* hc_a_down, int ty_a_down, const void* hc_a_up, int ty_a_up,
    const void* q_w, int ty_q, const void* k_w, int ty_k, const void* v_w, int ty_v,
    const void* o_w, int ty_o, const void* idxk_w, int ty_idxk, int compute_idxk,
    const void* q_norm_w, const void* k_norm_w,
    const void* hc_f_norm, const void* hc_f_down, int ty_f_down, const void* hc_f_up, int ty_f_up,
    const void* gate_w, int ty_gate, int n_exp,
    void* d_work_buf, int work_floats,
    const float* h_res_in, const float* h_khist, const float* h_vhist, int n_prev,
    float* h_res_out, float* h_cur_out, float* h_inj_out, float* h_logits_out,
    float* h_k_out, float* h_v_out, float* h_idxk_out,
    int dim, int n_hc, int lr, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, int pos, float rope_theta, float eps, int kv_hist_cap, int idx_dim,
    const float* h_prev_sub, const float* h_prev_inj, void* d_res_buf,
    void* d_kv_cache_buf, int* io_kv_cached_len
) {
    if (head_dim > 512 || n_prev < 0 || pos != n_prev) return -1;
    int n_cells = n_prev + 1;
    if (n_cells > kv_hist_cap) return -1;
    int hc_dim = dim * n_hc;
    int rows_d = lr + n_hc;
    float inv_hc = 1.0f / (float)n_hc;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    bool use_delta_kv = (d_kv_cache_buf != nullptr && io_kv_cached_len != nullptr);
    int need = 3 * hc_dim + rows_d + dim + 2 * n_hc + 4 * q_dim + 2 * kv_dim
             + idx_dim + dim + n_exp + (use_delta_kv ? 0 : 2 * kv_hist_cap * kv_dim);
    if (work_floats < need) return -1;

    float* d_xn = ((float*)d_work_buf) + hc_dim;
    float* d_gate = d_xn + hc_dim;
    float* d_lo = d_gate + hc_dim;
    float* d_mixed = d_lo + rows_d;
    float* d_inj_a = d_mixed + dim;
    float* d_inj_f = d_inj_a + n_hc;
    float* d_q_full = d_inj_f + n_hc;
    float* d_q = d_q_full + 2 * q_dim;
    float* d_k = d_q + q_dim;
    float* d_v = d_k + kv_dim;
    float* d_idxk = d_v + kv_dim;
    float* d_attn_out = d_idxk + idx_dim;
    float* d_sub = d_attn_out + q_dim;
    float* d_logits = d_sub + dim;
    float* d_k_all = use_delta_kv ? nullptr : (d_logits + n_exp);
    float* d_v_all = use_delta_kv ? nullptr : (d_k_all + (size_t)kv_hist_cap * kv_dim);
    __half* d_k_all_h = use_delta_kv ? (__half*)d_kv_cache_buf : nullptr;
    __half* d_v_all_h = use_delta_kv ? (d_k_all_h + (size_t)kv_hist_cap * kv_dim) : nullptr;

    bool copy_res_out = (h_res_out != nullptr);
    size_t res_floats = (h_res_in != nullptr) ? (size_t)hc_dim
                      : (h_prev_sub != nullptr ? (size_t)(dim + n_hc) : 0);
    bool need_hist_h2d = (n_prev > 0) && !(use_delta_kv && *io_kv_cached_len == n_prev);
    size_t hist_elems = need_hist_h2d ? ((size_t)n_prev * kv_dim) : 0;
    size_t hist_bytes = hist_elems * (use_delta_kv ? sizeof(__half) : sizeof(float));
    size_t out_floats = (copy_res_out ? (size_t)hc_dim : 0) + dim + n_hc + n_exp + 2 * kv_dim
                      + (compute_idxk ? idx_dim : 0);
    ensure_stream_and_pinned(res_floats * sizeof(float) + 2 * hist_bytes, out_floats * sizeof(float));
    float* d_res = (float*)d_res_buf;
    if (qwen4_load_res_in(d_res, h_res_in, h_prev_sub, h_prev_inj, d_sub, d_inj_a, dim, n_hc) != 0) return -1;
    if (need_hist_h2d) {
        if (use_delta_kv) {
            __half* hk = (__half*)((float*)g_h_x + res_floats);
            __half* hv = hk + hist_elems;
            for (size_t i = 0; i < hist_elems; ++i) {
                hk[i] = __float2half_rn(h_khist[i]);
                hv[i] = __float2half_rn(h_vhist[i]);
            }
            if (cudaMemcpyAsync(d_k_all_h, hk, hist_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
            if (cudaMemcpyAsync(d_v_all_h, hv, hist_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
        } else {
            size_t hoff = res_floats;
            memcpy((float*)g_h_x + hoff, h_khist, hist_bytes);
            memcpy((float*)g_h_x + hoff + hist_elems, h_vhist, hist_bytes);
            if (cudaMemcpyAsync(d_k_all, (const float*)g_h_x + hoff, hist_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
            if (cudaMemcpyAsync(d_v_all, (const float*)g_h_x + hoff + hist_elems, hist_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
        }
    }

    // Stage 1: HC-attn mix -> d_mixed, d_inj_a.
    k_qwen4_grouped_rmsnorm<<<n_hc, 256, 0, g_stream>>>(d_res, (const float*)hc_a_norm, d_xn, dim, eps);
    if (airtier_cuda_matvec_dev_no_host(hc_a_down, ty_a_down, d_xn, d_lo, rows_d, hc_dim) != 0) return -2;
    k_qwen4_scale_silu<<<1, 256, 0, g_stream>>>(d_lo, d_inj_a, lr, n_hc, inv_hc);
    if (ty_a_up == 4 && lr == 256) {
        k_qwen4_hc_up_q6k_256<<<(hc_dim + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)hc_a_up, d_lo, d_gate, hc_dim);
    } else if (airtier_cuda_matvec_dev_no_host(hc_a_up, ty_a_up, d_lo, d_gate, hc_dim, lr) != 0) {
        return -3;
    }
    k_qwen4_hc_gate_mean<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_xn, d_gate, d_mixed, dim, n_hc, inv_hc);

    // Stage 2: QKV + indexer key projections.
    if (airtier_cuda_matvec_dev_no_host(q_w, ty_q, d_mixed, d_q_full, 2 * q_dim, dim) != 0) return -2;
    if (airtier_cuda_matvec_dev_no_host(k_w, ty_k, d_mixed, d_k, kv_dim, dim) != 0) return -2;
    if (airtier_cuda_matvec_dev_no_host(v_w, ty_v, d_mixed, d_v, kv_dim, dim) != 0) return -2;
    if (compute_idxk) {
        if (airtier_cuda_matvec_dev_no_host(idxk_w, ty_idxk, d_mixed, d_idxk, idx_dim, dim) != 0) return -2;
    }

    // Stage 3: per-head RMSNorm + partial NeoX RoPE for q and k.
    {
        int grid = n_heads + n_kv_heads;
        k_qwen4_qk_norm_rope<<<grid, 32, 0, g_stream>>>(
            d_q_full, d_q, d_k, (const float*)q_norm_w, (const float*)k_norm_w,
            n_heads, n_kv_heads, head_dim, rope_dim, pos, rope_theta, eps);
    }

    // Append current K/V to the attention working buffers.
    if (use_delta_kv) {
        int blk = (kv_dim + 255) / 256;
        k_f32_to_f16<<<blk, 256, 0, g_stream>>>(d_k, d_k_all_h + (size_t)n_prev * kv_dim, kv_dim);
        k_f32_to_f16<<<blk, 256, 0, g_stream>>>(d_v, d_v_all_h + (size_t)n_prev * kv_dim, kv_dim);
    } else {
        if (cudaMemcpyAsync(d_k_all + (size_t)n_prev * kv_dim, d_k, (size_t)kv_dim * sizeof(float), cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess) return -4;
        if (cudaMemcpyAsync(d_v_all + (size_t)n_prev * kv_dim, d_v, (size_t)kv_dim * sizeof(float), cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess) return -4;
    }

    // Stage 4: decode attention with sigmoid output gate.
    {
        int nwarps = 8;
        int threads = 256;
        size_t smem = (size_t)(head_dim + n_cells + nwarps) * sizeof(float);
        if (use_delta_kv) {
            k_qwen4_attn_decode_f16<<<n_heads, threads, smem, g_stream>>>(
                d_q, d_q_full, d_k_all_h, d_v_all_h, d_attn_out,
                n_heads, n_kv_heads, head_dim, n_cells);
        } else {
            k_qwen4_attn_decode<<<n_heads, threads, smem, g_stream>>>(
                d_q, d_q_full, d_k_all, d_v_all, d_attn_out,
                n_heads, n_kv_heads, head_dim, n_cells);
        }
    }

    // Stage 5: output projection -> hc_combine -> HC-ffn mix -> router logits.
    if (airtier_cuda_matvec_dev_no_host(o_w, ty_o, d_attn_out, d_sub, dim, q_dim) != 0) return -3;
    {
        dim3 grid((dim + 255) / 256, n_hc);
        k_qwen4_hc_combine<<<grid, 256, 0, g_stream>>>(d_res, d_sub, d_inj_a, dim, n_hc);
    }
    k_qwen4_grouped_rmsnorm<<<n_hc, 256, 0, g_stream>>>(d_res, (const float*)hc_f_norm, d_xn, dim, eps);
    if (airtier_cuda_matvec_dev_no_host(hc_f_down, ty_f_down, d_xn, d_lo, rows_d, hc_dim) != 0) return -2;
    k_qwen4_scale_silu<<<1, 256, 0, g_stream>>>(d_lo, d_inj_f, lr, n_hc, inv_hc);
    if (ty_f_up == 4 && lr == 256) {
        k_qwen4_hc_up_q6k_256<<<(hc_dim + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)hc_f_up, d_lo, d_gate, hc_dim);
    } else if (airtier_cuda_matvec_dev_no_host(hc_f_up, ty_f_up, d_lo, d_gate, hc_dim, lr) != 0) {
        return -3;
    }
    k_qwen4_hc_gate_mean<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_xn, d_gate, d_mixed, dim, n_hc, inv_hc);
    if (airtier_cuda_matvec_dev_no_host(gate_w, ty_gate, d_mixed, d_logits, n_exp, dim) != 0) return -2;

    // D2H staged through pinned buffer.
    size_t off = 0;
    if (copy_res_out) {
        if (cudaMemcpyAsync(g_h_out + off, d_res, (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
        off += hc_dim;
    }
    if (cudaMemcpyAsync(g_h_out + off, d_mixed, (size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    off += dim;
    if (cudaMemcpyAsync(g_h_out + off, d_inj_f, (size_t)n_hc * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    off += n_hc;
    if (cudaMemcpyAsync(g_h_out + off, d_logits, (size_t)n_exp * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    off += n_exp;
    if (cudaMemcpyAsync(g_h_out + off, d_k, (size_t)kv_dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    off += kv_dim;
    if (cudaMemcpyAsync(g_h_out + off, d_v, (size_t)kv_dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    off += kv_dim;
    if (compute_idxk) {
        if (cudaMemcpyAsync(g_h_out + off, d_idxk, (size_t)idx_dim * sizeof(float), cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
        off += idx_dim;
    }
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -6;

    off = 0;
    if (copy_res_out) {
        memcpy(h_res_out, g_h_out + off, (size_t)hc_dim * sizeof(float)); off += hc_dim;
    }
    memcpy(h_cur_out, g_h_out + off, (size_t)dim * sizeof(float)); off += dim;
    memcpy(h_inj_out, g_h_out + off, (size_t)n_hc * sizeof(float)); off += n_hc;
    memcpy(h_logits_out, g_h_out + off, (size_t)n_exp * sizeof(float)); off += n_exp;
    memcpy(h_k_out, g_h_out + off, (size_t)kv_dim * sizeof(float)); off += kv_dim;
    memcpy(h_v_out, g_h_out + off, (size_t)kv_dim * sizeof(float)); off += kv_dim;
    if (compute_idxk) {
        memcpy(h_idxk_out, g_h_out + off, (size_t)idx_dim * sizeof(float));
    }
    if (use_delta_kv) {
        *io_kv_cached_len = n_cells;
    }
    return 0;
}

int airtier_cuda_qwen4_full_attn_layer_dev(
    const void* hc_a_norm, const void* hc_a_down, int ty_a_down, const void* hc_a_up, int ty_a_up,
    const void* q_w, int ty_q, const void* k_w, int ty_k, const void* v_w, int ty_v,
    const void* o_w, int ty_o, const void* idxk_w, int ty_idxk, int compute_idxk,
    const void* q_norm_w, const void* k_norm_w,
    const void* hc_f_norm, const void* hc_f_down, int ty_f_down, const void* hc_f_up, int ty_f_up,
    const void* gate_w, int ty_gate, int n_exp,
    void* d_work_buf, int work_floats,
    const float* h_res_in, const float* h_khist, const float* h_vhist, int n_prev,
    float* h_res_out, float* h_cur_out, float* h_inj_out, float* h_logits_out,
    float* h_k_out, float* h_v_out, float* h_idxk_out,
    int dim, int n_hc, int lr, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, int pos, float rope_theta, float eps, int kv_hist_cap, int idx_dim,
    const float* h_prev_sub, const float* h_prev_inj, void* d_res_buf
) {
    return airtier_cuda_qwen4_full_attn_layer_delta_dev(
        hc_a_norm, hc_a_down, ty_a_down, hc_a_up, ty_a_up,
        q_w, ty_q, k_w, ty_k, v_w, ty_v, o_w, ty_o,
        idxk_w, ty_idxk, compute_idxk, q_norm_w, k_norm_w,
        hc_f_norm, hc_f_down, ty_f_down, hc_f_up, ty_f_up,
        gate_w, ty_gate, n_exp, d_work_buf, work_floats,
        h_res_in, h_khist, h_vhist, n_prev,
        h_res_out, h_cur_out, h_inj_out, h_logits_out,
        h_k_out, h_v_out, h_idxk_out,
        dim, n_hc, lr, n_heads, n_kv_heads, head_dim,
        rope_dim, pos, rope_theta, eps, kv_hist_cap, idx_dim,
        h_prev_sub, h_prev_inj, d_res_buf,
        nullptr, nullptr
    );
}

// ============================================================================
// Fused final HC head mix + LM head matvec for qwen4exp (single sync).
// grouped_rmsnorm -> hc_head_down -> scale+SiLU -> hc_head_up -> gate mean ->
// LM head projection -> logits.
// ============================================================================

int airtier_cuda_qwen4_final_logits_dev(
    const void* hc_norm, const void* hc_down, int ty_down,
    const void* hc_up, int ty_up,
    const void* lm_head, int ty_lm,
    void* d_work_buf, int work_floats,
    const float* h_res_hc, float* h_logits,
    int dim, int n_hc, int lr, int vocab, float eps,
    const float* h_prev_sub, const float* h_prev_inj, void* d_res_buf
) {
    int hc_dim = dim * n_hc;
    float inv_hc = 1.0f / (float)n_hc;
    int need = 3 * hc_dim + lr + dim + vocab;
    if (work_floats < need) return -1;

    float* d_xn = ((float*)d_work_buf) + hc_dim;
    float* d_gate = d_xn + hc_dim;
    float* d_lo = d_gate + hc_dim;
    float* d_mixed = d_lo + lr;
    float* d_logits = d_mixed + dim;

    size_t in_bytes = (h_res_hc != nullptr) ? (size_t)hc_dim * sizeof(float)
                    : (h_prev_sub != nullptr ? (size_t)(dim + n_hc) * sizeof(float) : 0);
    size_t out_bytes = (size_t)vocab * sizeof(float);
    ensure_stream_and_pinned(in_bytes, out_bytes);
    float* d_res = (float*)d_res_buf;
    if (qwen4_load_res_in(d_res, h_res_hc, h_prev_sub, h_prev_inj, d_mixed, d_lo, dim, n_hc) != 0) return -1;

    k_qwen4_grouped_rmsnorm<<<n_hc, 256, 0, g_stream>>>(d_res, (const float*)hc_norm, d_xn, dim, eps);
    if (airtier_cuda_matvec_dev_no_host(hc_down, ty_down, d_xn, d_lo, lr, hc_dim) != 0) return -2;
    k_qwen4_scale_silu<<<1, 256, 0, g_stream>>>(d_lo, nullptr, lr, n_hc, inv_hc);
    if (ty_up == 4 && lr == 256) {
        k_qwen4_hc_up_q6k_256<<<(hc_dim + 15) / 16, 128, 0, g_stream>>>((const uint8_t*)hc_up, d_lo, d_gate, hc_dim);
    } else if (airtier_cuda_matvec_dev_no_host(hc_up, ty_up, d_lo, d_gate, hc_dim, lr) != 0) {
        return -3;
    }
    k_qwen4_hc_gate_mean<<<(dim + 255) / 256, 256, 0, g_stream>>>(d_xn, d_gate, d_mixed, dim, n_hc, inv_hc);
    if (airtier_cuda_matvec_dev_no_host(lm_head, ty_lm, d_mixed, d_logits, vocab, dim) != 0) return -4;

    if (cudaMemcpyAsync(g_h_out, d_logits, out_bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -6;
    memcpy(h_logits, g_h_out, out_bytes);
    return 0;
}

} // extern "C"
