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
    if (rows >= 3072) {
        k_matvec_f32_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_f32<<<rows, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q8_0_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 3072) {
        k_matvec_q8_0_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q8_0<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q4_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 1024) {
        k_matvec_q4_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q4_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q5_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 1024) {
        k_matvec_q5_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q5_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q6_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 1024) {
        k_matvec_q6_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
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

typedef enum { GGML_F32=0, GGML_Q8_0=1, GGML_Q4_K=2, GGML_Q5_K=3, GGML_Q6_K=4, GGML_Q2_0=5 } GgmlTypeTy;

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
__global__ void k_matvec_q2_0(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 10;
    const uint8_t* row = w + (size_t)r * row_bytes;

    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int bi = tid; bi < num_blocks; bi += blockDim.x) {
        const uint8_t* b = row + (size_t)bi * 10;
        const uint8_t* qs = b;
        uint16_t raw_d = (uint16_t)b[8] | ((uint16_t)b[9] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const float* xb = x + (size_t)bi * 32;
        for (int l = 0; l < 32; l += 4) {
            uint8_t qb = qs[l / 4];
            int q0 = (int)(qb & 0x03);
            int q1 = (int)((qb >> 2) & 0x03);
            int q2 = (int)((qb >> 4) & 0x03);
            int q3 = (int)((qb >> 6) & 0x03);
            sum += d * (float)q0 * xb[l];
            sum += d * (float)q1 * xb[l + 1];
            sum += d * (float)q2 * xb[l + 2];
            sum += d * (float)q3 * xb[l + 3];
        }
    }
    float total = block_reduce_sum_warp(sum);
    if (tid == 0) out[r] = total;
}

__global__ void k_matvec_q2_0_wpr(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 10;
    const uint8_t* row = w + (size_t)r * row_bytes;

    float sum = 0.0f;
    for (int bi = lane; bi < num_blocks; bi += 32) {
        const uint8_t* b = row + (size_t)bi * 10;
        const uint8_t* qs = b;
        uint16_t raw_d = (uint16_t)b[8] | ((uint16_t)b[9] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        const float* xb = x + (size_t)bi * 32;
        for (int l = 0; l < 32; l += 4) {
            uint8_t qb = qs[l / 4];
            int q0 = (int)(qb & 0x03);
            int q1 = (int)((qb >> 2) & 0x03);
            int q2 = (int)((qb >> 4) & 0x03);
            int q3 = (int)((qb >> 6) & 0x03);
            sum += d * (float)q0 * xb[l];
            sum += d * (float)q1 * xb[l + 1];
            sum += d * (float)q2 * xb[l + 2];
            sum += d * (float)q3 * xb[l + 3];
        }
    }
    sum = block_reduce_sum_warp(sum);
    if (lane == 0) out[r] = sum;
}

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
    if (rows >= 1024 && (ty_code == GGML_Q4_K || ty_code == GGML_Q5_K || ty_code == GGML_Q6_K)) {
        switch (ty_code) {
            case GGML_Q4_K: k_matvec_q4_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q5_K: k_matvec_q5_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q6_K: k_matvec_q6_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            default: return -1;
        }
    } else if (rows >= 3072) {
        switch (ty_code) {
            case GGML_F32:  k_matvec_f32_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const float*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q8_0: k_matvec_q8_0_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q4_K: k_matvec_q4_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q5_K: k_matvec_q5_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
            case GGML_Q6_K: k_matvec_q6_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols); break;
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

} // extern "C"
