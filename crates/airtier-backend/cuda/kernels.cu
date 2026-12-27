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

// Sub-block parallel warp-per-row Q4_K: 8 sub-blocks per 256-elem super-block so ALL 32 lanes
// stay busy even for cols=3072 (12 * 8 = 96 sub-blocks vs 12 previously = 3x-8x higher utilization).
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
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        uint16_t raw_dm = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        uint8_t sc, m;
        get_scale_min_k4_dev(sb, b + 4, &sc, &m);
        float dl = d * (float)sc;
        float ml = dmin * (float)m;
        const uint8_t* qs = b + 16 + (sb >> 1) * 32;
        int shift = (sb & 1) ? 4 : 0;
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xf4[g];
            int l = g * 4;
            sum += (dl * (float)((qs[l + 0] >> shift) & 0x0F) - ml) * xv.x
                 + (dl * (float)((qs[l + 1] >> shift) & 0x0F) - ml) * xv.y
                 + (dl * (float)((qs[l + 2] >> shift) & 0x0F) - ml) * xv.z
                 + (dl * (float)((qs[l + 3] >> shift) & 0x0F) - ml) * xv.w;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) out[r] = sum;
}

// Sub-block parallel warp-per-row Q5_K: 8 sub-blocks per super-block -> 100% warp occupancy.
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
        uint16_t raw_d = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        uint16_t raw_dm = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&raw_d));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&raw_dm));
        uint8_t sc, m;
        get_scale_min_k4_dev(sb, b + 4, &sc, &m);
        float dl = d * (float)sc;
        float ml = dmin * (float)m;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48 + (sb >> 1) * 32;
        int shift = (sb & 1) ? 4 : 0;
        uint8_t ubit = (uint8_t)(1u << sb);
        const float4* xf4 = reinterpret_cast<const float4*>(x + (size_t)bi * 256 + sb * 32);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xf4[g];
            int l = g * 4;
            float q0 = (float)(((qs[l + 0] >> shift) & 0x0F) + ((qh[l + 0] & ubit) ? 16 : 0));
            float q1 = (float)(((qs[l + 1] >> shift) & 0x0F) + ((qh[l + 1] & ubit) ? 16 : 0));
            float q2 = (float)(((qs[l + 2] >> shift) & 0x0F) + ((qh[l + 2] & ubit) ? 16 : 0));
            float q3 = (float)(((qs[l + 3] >> shift) & 0x0F) + ((qh[l + 3] & ubit) ? 16 : 0));
            sum += (dl * q0 - ml) * xv.x
                 + (dl * q1 - ml) * xv.y
                 + (dl * q2 - ml) * xv.z
                 + (dl * q3 - ml) * xv.w;
        }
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
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 xv = xf4[g];
            int l = g * 4;
            float scv = (float)sc[l >> 4];
            float dsc = d * scv;
            int q0 = ((int)(((ql[l + 0] >> ql_shift) & 0x0F) | (((qh[l + 0] >> qh_shift) & 3) << 4))) - 32;
            int q1 = ((int)(((ql[l + 1] >> ql_shift) & 0x0F) | (((qh[l + 1] >> qh_shift) & 3) << 4))) - 32;
            int q2 = ((int)(((ql[l + 2] >> ql_shift) & 0x0F) | (((qh[l + 2] >> qh_shift) & 3) << 4))) - 32;
            int q3 = ((int)(((ql[l + 3] >> ql_shift) & 0x0F) | (((qh[l + 3] >> qh_shift) & 3) << 4))) - 32;
            sum += dsc * ((float)q0 * xv.x + (float)q1 * xv.y + (float)q2 * xv.z + (float)q3 * xv.w);
        }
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
    if (rows >= 3072) {
        k_matvec_q4_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q4_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q5_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 3072) {
        k_matvec_q5_k_wpr<<<(rows + 3) / 4, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    } else {
        k_matvec_q5_k<<<rows, 128, 0, g_stream>>>((const uint8_t*)d_w, (const float*)d_x, (float*)d_out, rows, cols);
    }
    return maybe_finish_stream(d_out, h_out, ob);
}

int airtier_cuda_matvec_q6_k_dev(const void* d_w, void* d_x, void* d_out, const float* h_x, float* h_out, int rows, int cols) {
    size_t xb = (size_t)cols * sizeof(float), ob = (size_t)rows * sizeof(float);
    if (!g_async_mode) { run_stream_roundtrip(d_x, d_out, h_x, h_out, xb, ob); }
    if (rows >= 3072) {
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

} // extern "C"
