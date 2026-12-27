#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

extern "C" {

__global__ void k_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)n + eps);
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
    __shared__ float smem[256];
    int tid = threadIdx.x;
    const float* row = w + (size_t)r * cols;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        sum += row[c] * x[c];
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[r] = smem[0];
}

__global__ void k_matvec_q8_0(const uint8_t* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int num_blocks = cols / 32;
    size_t row_bytes = (size_t)num_blocks * 34;
    const uint8_t* row = w + (size_t)r * row_bytes;

    __shared__ float smem[256];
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
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[r] = smem[0];
}

int airtier_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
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

int airtier_cuda_matvec_f32(const float* h_w, const float* h_x, float* h_out, int rows, int cols) {
    float *d_w = nullptr, *d_x = nullptr, *d_out = nullptr;
    size_t wb = (size_t)rows * cols * sizeof(float);
    size_t xb = (size_t)cols * sizeof(float);
    size_t ob = (size_t)rows * sizeof(float);
    if (cudaMalloc(&d_w, wb) != cudaSuccess) return -1;
    if (cudaMalloc(&d_x, xb) != cudaSuccess) { cudaFree(d_w); return -1; }
    if (cudaMalloc(&d_out, ob) != cudaSuccess) { cudaFree(d_w); cudaFree(d_x); return -1; }
    cudaMemcpy(d_w, h_w, wb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, xb, cudaMemcpyHostToDevice);
    k_matvec_f32<<<rows, 256>>>(d_w, d_x, d_out, rows, cols);
    cudaMemcpy(h_out, d_out, ob, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int airtier_cuda_matvec_q8_0(const uint8_t* h_w, size_t w_bytes, const float* h_x, float* h_out, int rows, int cols) {
    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    size_t xb = (size_t)cols * sizeof(float);
    size_t ob = (size_t)rows * sizeof(float);
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&d_x, xb) != cudaSuccess) { cudaFree(d_w); return -1; }
    if (cudaMalloc(&d_out, ob) != cudaSuccess) { cudaFree(d_w); cudaFree(d_x); return -1; }
    cudaMemcpy(d_w, h_w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, xb, cudaMemcpyHostToDevice);
    k_matvec_q8_0<<<rows, 256>>>(d_w, d_x, d_out, rows, cols);
    cudaMemcpy(h_out, d_out, ob, cudaMemcpyDeviceToHost);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // extern "C"
