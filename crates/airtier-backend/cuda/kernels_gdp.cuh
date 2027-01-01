// Gated DeltaProduct (Mamba2) single-token and batched CUDA kernels.
// Included by kernels.cu (shares g_stream / pinned staging buffers / matvec helpers).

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

