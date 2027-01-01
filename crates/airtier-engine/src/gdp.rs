use crate::{profile_nemo, silu, EngineError, EngineSnapshot, NemoLayerF32, NemochonkConfig};
use airtier_backend::ComputeBackend;
use airtier_format::{GgmlType, GgufFile};

/// Real Gated DeltaProduct (rank-3) SSM step for `NemoChonk` hybrid sequence layers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_ssm_forward<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    nemo_cfg: &NemochonkConfig,
    layer: usize,
    x_norm: &[f32],
    x_out: &mut [f32],
    ssm_state: &mut [f32],
    conv_state: &mut [f32],
    lf: &NemoLayerF32,
    rms_norm_eps: f32,
) -> Result<(), EngineError> {
    let dim = nemo_cfg.dim;
    let n_heads = nemo_cfg.ssm_time_step_rank.max(1);
    let k_dim = nemo_cfg.ssm_state_size.max(128);
    let inner_dim = nemo_cfg.ssm_inner_size;
    let v_dim = (inner_dim / n_heads).max(1);
    let conv_k = nemo_cfg.ssm_conv_kernel.max(1);

    let q_len = gguf
        .tensors
        .get(&format!("blk.{layer}.attn_q.weight"))
        .map(|t| t.dims[1] as usize)
        .unwrap_or(n_heads * k_dim);
    let k_len = gguf
        .tensors
        .get(&format!("blk.{layer}.attn_k.weight"))
        .map(|t| t.dims[1] as usize)
        .unwrap_or(q_len);
    let v_len = gguf
        .tensors
        .get(&format!("blk.{layer}.attn_v.weight"))
        .map(|t| t.dims[1] as usize)
        .unwrap_or(inner_dim);
    let conv_ch = q_len + k_len + v_len;
    let order = (k_len / (n_heads * k_dim)).max(1);
    let beta_len = n_heads * order;

    // Fast path: fused CUDA GDP step keeps conv_state & ssm_state permanently in VRAM,
    // eliminating 2 host<->device syncs, 10k-channel CPU conv1d, and 24-head Rayon barrier.
    {
        let fetch = |suffix: &str| -> Option<(&[u8], GgmlType)> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn)?;
            let raw = gguf.tensor_bytes(&tn)?;
            Some((raw, info.ggml_type))
        };
        if let (
            Some(qw), Some(kw), Some(vw), Some(aw), Some(bw), Some(gw), Some(ow),
        ) = (
            fetch("attn_q.weight"),
            fetch("attn_k.weight"),
            fetch("attn_v.weight"),
            fetch("ssm_alpha.weight"),
            fetch("ssm_beta.weight"),
            fetch("attn_gate.weight"),
            fetch("attn_output.weight"),
        ) {
            let t_gpu = if profile_nemo() && layer == 0 {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Some(Ok(())) = backend.try_gdp_step(
                qw, kw, vw, aw, bw, gw, ow,
                &lf.ssm_conv_w, &lf.ssm_a, &lf.ssm_dt, &lf.ssm_norm,
                ssm_state, conv_state, x_norm, x_out,
                n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_norm_eps,
            ) {
                if let Some(t) = t_gpu {
                    eprintln!("  [gdp L00 GPU-fused] total={:.2}ms", t.elapsed().as_secs_f64() * 1000.0);
                }
                return Ok(());
            }
        }
    }

    // CPU fallback: ensure host slices reflect any dirty device state before computing on them.
    let _ = backend.sync_gdp_state_to_host(ssm_state, conv_state);
    let mut qkv = vec![0.0f32; conv_ch];
    let mut alpha_raw = vec![0.0f32; n_heads];
    let mut beta_raw = vec![0.0f32; beta_len];
    let mut gate = vec![0.0f32; inner_dim];
    let t_gdp = std::time::Instant::now();
    // Batch ALL 6 projections sharing `x_norm` into ONE H2D + ONE D2H + ONE stream sync!
    {
        let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            Ok((raw, info.ggml_type))
        };
        let (qb, qt) = fetch("attn_q.weight")?;
        let (kb, kt) = fetch("attn_k.weight")?;
        let (vb, vt) = fetch("attn_v.weight")?;
        let (ab, at) = fetch("ssm_alpha.weight")?;
        let (bb, bt) = fetch("ssm_beta.weight")?;
        let (gb, gt) = fetch("attn_gate.weight")?;
        let (q_slice, kv_slice) = qkv.split_at_mut(q_len);
        let (k_slice, v_slice) = kv_slice.split_at_mut(k_len);
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 6] = [
            (qb, qt, q_len, q_slice),
            (kb, kt, k_len, k_slice),
            (vb, vt, v_len, v_slice),
            (ab, at, n_heads, &mut alpha_raw),
            (bb, bt, beta_len, &mut beta_raw),
            (gb, gt, inner_dim, &mut gate),
        ];
        backend
            .matvec_batch_same_x(x_norm, &mut ops)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
    }
    let t_conv = std::time::Instant::now();

    // Causal depthwise conv1d + SiLU over concatenated [q, k, v] (uses cached F32 weights).
    let mut qkv_conv = vec![0.0f32; conv_ch];
    let conv_w = &lf.ssm_conv_w;
    let hist_len = conv_k.saturating_sub(1);
    if hist_len > 0 && conv_state.len() == hist_len * conv_ch {
        for c in 0..conv_ch {
            let w_off = c * conv_k;
            let mut acc = 0.0f32;
            for t in 0..hist_len {
                acc += conv_w[w_off + t] * conv_state[t * conv_ch + c];
            }
            acc += conv_w[w_off + hist_len] * qkv[c];
            qkv_conv[c] = silu(acc);
        }
        // Shift history buffer left by 1 step and append raw qkv.
        for t in 0..hist_len - 1 {
            conv_state.copy_within((t + 1) * conv_ch..(t + 2) * conv_ch, t * conv_ch);
        }
        conv_state[(hist_len - 1) * conv_ch..].copy_from_slice(&qkv);
    } else {
        for c in 0..conv_ch {
            qkv_conv[c] = silu(qkv[c]);
        }
    }

    let ssm_a = &lf.ssm_a;
    let ssm_dt = &lf.ssm_dt;

    let q_all = &qkv_conv[0..q_len];
    let k_all = &qkv_conv[q_len..q_len + k_len];
    let v_all = &qkv_conv[q_len + k_len..conv_ch];
    let q_scale = 1.0f32 / (k_dim as f32).sqrt();

    let mut y = vec![0.0f32; inner_dim];
    let t_state = std::time::Instant::now();
    {
        use rayon::prelude::*;
        let head_state_len = k_dim * v_dim;
        y.par_chunks_mut(v_dim)
            .zip(ssm_state.par_chunks_mut(head_state_len))
            .enumerate()
            .for_each(|(h, (yh, state))| {
                // Decay gate g_h = exp(A_h * softplus(alpha_h + dt_bias_h))
                let sp = (alpha_raw[h] + ssm_dt[h]).max(-20.0);
                let softplus = if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() };
                let g = (ssm_a[h] * softplus).exp().clamp(0.0, 1.0);

                // Rank-`order` Gated DeltaProduct Householder updates (householder-major layout).
                // Stack buffer (zero heap alloc/head!) + fuse `state *= g` into `j == 0` pass
                // to eliminate a full read+write sweep over ~49 MiB of SSM state per token!
                let mut sk_stack = [0.0f32; 256];
                let mut sk_heap: Vec<f32> = Vec::new();
                let sk: &mut [f32] = if v_dim <= 256 {
                    &mut sk_stack[..v_dim]
                } else {
                    sk_heap.resize(v_dim, 0.0);
                    &mut sk_heap[..v_dim]
                };
                let mut decayed = false;
                for j in 0..order {
                    let k_off = (j * n_heads + h) * k_dim;
                    let v_off = (j * n_heads + h) * v_dim;
                    if k_off + k_dim > k_all.len() || v_off + v_dim > v_all.len() {
                        continue;
                    }
                    let kj = &k_all[k_off..k_off + k_dim];
                    let vj = &v_all[v_off..v_off + v_dim];
                    let k_norm = kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                    let inv_k = 1.0 / k_norm;
                    let beta = 1.0 / (1.0 + (-beta_raw[j * n_heads + h]).exp());

                    // sk = S^T k_hat (contiguous over v_dim!), fusing `*sv *= g` on the first pass.
                    sk.fill(0.0);
                    if !decayed {
                        decayed = true;
                        for ki in 0..k_dim {
                            let k_val = kj[ki] * inv_k;
                            let s_row = &mut state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim {
                                let sv = s_row[vi] * g;
                                s_row[vi] = sv;
                                sk[vi] += sv * k_val;
                            }
                        }
                    } else {
                        for ki in 0..k_dim {
                            let k_val = kj[ki] * inv_k;
                            let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim {
                                sk[vi] += s_row[vi] * k_val;
                            }
                        }
                    }
                    for vi in 0..v_dim {
                        sk[vi] = beta * (vj[vi] - sk[vi]);
                    }
                    // S += k_hat * (beta * (v - S^T k_hat))^T (contiguous over v_dim!)
                    for ki in 0..k_dim {
                        let k_val = kj[ki] * inv_k;
                        let s_row = &mut state[ki * v_dim..(ki + 1) * v_dim];
                        for vi in 0..v_dim {
                            s_row[vi] += k_val * sk[vi];
                        }
                    }
                }
                if !decayed {
                    for sv in state.iter_mut() {
                        *sv *= g;
                    }
                }

                // Readout y_h = S^T q_hat (contiguous over v_dim!)
                let q_off = h * k_dim;
                if q_off + k_dim <= q_all.len() {
                    let qh = &q_all[q_off..q_off + k_dim];
                    let q_norm = qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                    let qs = q_scale / q_norm;
                    yh.fill(0.0);
                    for ki in 0..k_dim {
                        let q_val = qh[ki] * qs;
                        let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                        for vi in 0..v_dim {
                            yh[vi] += s_row[vi] * q_val;
                        }
                    }
                }
            });
    }
    // CPU fallback mutated host state; push it back into any device-resident copy.
    let _ = backend.sync_gdp_state_from_host(ssm_state, conv_state);

    let t_out = std::time::Instant::now();
    // RMSNormGated(norm_before_gate=False, group_size = inner_dim / n_heads = 64, eps = 1e-6).
    let ssm_norm = &lf.ssm_norm;
    for i in 0..inner_dim {
        y[i] *= silu(gate[i]);
    }
    let mut y_norm = vec![0.0f32; inner_dim];
    let group_size = (inner_dim / n_heads).max(1);
    for g in 0..n_heads {
        let s = g * group_size;
        let e = (s + group_size).min(inner_dim);
        backend.rmsnorm(&y[s..e], &ssm_norm[s..e], rms_norm_eps, &mut y_norm[s..e])?;
    }
    let out_name = format!("blk.{layer}.attn_output.weight");
    let oi = gguf
        .tensors
        .get(&out_name)
        .ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let ob = gguf
        .tensor_bytes(&out_name)
        .ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let res = backend
        .matvec(ob, oi.ggml_type, dim, inner_dim, &y_norm, x_out)
        .map_err(|e| EngineError::Backend(e.to_string()));
    if profile_nemo() && layer == 0 {
        eprintln!(
            "  [gdp L00] qkv={:.2}ms conv+ab={:.2}ms state={:.2}ms gate+out={:.2}ms",
            (t_conv - t_gdp).as_secs_f64() * 1000.0,
            (t_state - t_conv).as_secs_f64() * 1000.0,
            (t_out - t_state).as_secs_f64() * 1000.0,
            t_out.elapsed().as_secs_f64() * 1000.0,
        );
    }
    res
}

/// Batched Gated DeltaProduct SSM: reads all 6 projection weights + `attn_output` ONCE for `nb` tokens,
/// runs the fast causal conv1d + Householder state update sequentially, and optionally snapshots
/// per-token state for zero-replay speculative rollback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_ssm_forward_batch<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    nemo_cfg: &NemochonkConfig,
    layer: usize,
    x_norms: &[Vec<f32>],
    x_outs: &mut [Vec<f32>],
    ssm_state: &mut [f32],
    conv_state: &mut [f32],
    lf: &NemoLayerF32,
    rms_norm_eps: f32,
    mut step_snaps: Option<&mut [EngineSnapshot]>,
) -> Result<(), EngineError> {
    let nb = x_norms.len();
    let dim = nemo_cfg.dim;
    let n_heads = nemo_cfg.ssm_time_step_rank.max(1);
    let k_dim = nemo_cfg.ssm_state_size.max(128);
    let inner_dim = nemo_cfg.ssm_inner_size;
    let v_dim = (inner_dim / n_heads).max(1);
    let conv_k = nemo_cfg.ssm_conv_kernel.max(1);
    let q_len = gguf.tensors.get(&format!("blk.{layer}.attn_q.weight")).map(|t| t.dims[1] as usize).unwrap_or(n_heads * k_dim);
    let k_len = gguf.tensors.get(&format!("blk.{layer}.attn_k.weight")).map(|t| t.dims[1] as usize).unwrap_or(q_len);
    let v_len = gguf.tensors.get(&format!("blk.{layer}.attn_v.weight")).map(|t| t.dims[1] as usize).unwrap_or(inner_dim);
    let conv_ch = q_len + k_len + v_len;
    let order = (k_len / (n_heads * k_dim)).max(1);
    let beta_len = n_heads * order;

    // Fast path: run the entire batched GDP step on GPU with device-resident state.
    // When `step_snaps` is provided (speculative verify), async D2H copies capture each token's
    // post-step `ssm_state` / `conv_state` into the host snapshot buffers with zero extra VRAM.
    if nb >= 1 && nb <= 16 {
        let fetch = |suffix: &str| -> Option<(&[u8], GgmlType)> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn)?;
            let raw = gguf.tensor_bytes(&tn)?;
            Some((raw, info.ggml_type))
        };
        if let (Some(qw), Some(kw), Some(vw), Some(aw), Some(bw), Some(gw), Some(ow)) = (
            fetch("attn_q.weight"),
            fetch("attn_k.weight"),
            fetch("attn_v.weight"),
            fetch("ssm_alpha.weight"),
            fetch("ssm_beta.weight"),
            fetch("attn_gate.weight"),
            fetch("attn_output.weight"),
        ) {
            let mut xs_flat = Vec::with_capacity(nb * dim);
            for xv in x_norms {
                xs_flat.extend_from_slice(xv);
            }
            let mut outs_flat = vec![0.0f32; nb * dim];
            let gpu_res = if let Some(snaps) = step_snaps.as_deref_mut() {
                for snap in snaps.iter_mut().take(nb) {
                    if snap.ssm_states[layer].len() != ssm_state.len() {
                        snap.ssm_states[layer].resize(ssm_state.len(), 0.0);
                    }
                    if snap.conv_states[layer].len() != conv_state.len() {
                        snap.conv_states[layer].resize(conv_state.len(), 0.0);
                    }
                }
                let mut ssm_slices: Vec<&mut [f32]> = Vec::with_capacity(nb);
                let mut conv_slices: Vec<&mut [f32]> = Vec::with_capacity(nb);
                for snap in snaps.iter_mut().take(nb) {
                    ssm_slices.push(snap.ssm_states[layer].as_mut_slice());
                    conv_slices.push(snap.conv_states[layer].as_mut_slice());
                }
                backend.try_gdp_batch_with_snaps(
                    qw, kw, vw, aw, bw, gw, ow,
                    &lf.ssm_conv_w, &lf.ssm_a, &lf.ssm_dt, &lf.ssm_norm,
                    ssm_state, conv_state, &xs_flat, &mut outs_flat,
                    nb, n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_norm_eps,
                    &mut ssm_slices, &mut conv_slices,
                )
            } else {
                backend.try_gdp_batch(
                    qw, kw, vw, aw, bw, gw, ow,
                    &lf.ssm_conv_w, &lf.ssm_a, &lf.ssm_dt, &lf.ssm_norm,
                    ssm_state, conv_state, &xs_flat, &mut outs_flat,
                    nb, n_heads, k_dim, v_dim, q_len, k_len, v_len, conv_k, order, rms_norm_eps,
                )
            };
            if let Some(Ok(())) = gpu_res {
                for b in 0..nb {
                    x_outs[b].copy_from_slice(&outs_flat[b * dim..(b + 1) * dim]);
                }
                return Ok(());
            }
        }
    }

    // Host fallback: ensure host slices reflect any dirty device state before computing on them.
    let _ = backend.sync_gdp_state_to_host(ssm_state, conv_state);

    let mut q_flat = vec![0.0f32; nb * q_len];
    let mut k_flat = vec![0.0f32; nb * k_len];
    let mut v_flat = vec![0.0f32; nb * v_len];
    let mut alpha_flat = vec![0.0f32; nb * n_heads];
    let mut beta_flat = vec![0.0f32; nb * beta_len];
    let mut gate_flat = vec![0.0f32; nb * inner_dim];
    {
        let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
            let tn = format!("blk.{layer}.{suffix}");
            let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
            Ok((raw, info.ggml_type))
        };
        let (qb, qt) = fetch("attn_q.weight")?;
        let (kb, kt) = fetch("attn_k.weight")?;
        let (vb, vt) = fetch("attn_v.weight")?;
        let (ab, at) = fetch("ssm_alpha.weight")?;
        let (bb, bt) = fetch("ssm_beta.weight")?;
        let (gb, gt) = fetch("attn_gate.weight")?;
        let xs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 6] = [
            (qb, qt, q_len, &mut q_flat),
            (kb, kt, k_len, &mut k_flat),
            (vb, vt, v_len, &mut v_flat),
            (ab, at, n_heads, &mut alpha_flat),
            (bb, bt, beta_len, &mut beta_flat),
            (gb, gt, inner_dim, &mut gate_flat),
        ];
        backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }

    let conv_w = &lf.ssm_conv_w;
    let ssm_a = &lf.ssm_a;
    let ssm_dt = &lf.ssm_dt;
    let ssm_norm = &lf.ssm_norm;
    let hist_len = conv_k.saturating_sub(1);
    let q_scale = 1.0f32 / (k_dim as f32).sqrt();
    let group_size = (inner_dim / n_heads).max(1);
    let mut y_norms: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; inner_dim]).collect();

    for b in 0..nb {
        let mut qkv = vec![0.0f32; conv_ch];
        qkv[..q_len].copy_from_slice(&q_flat[b * q_len..(b + 1) * q_len]);
        qkv[q_len..q_len + k_len].copy_from_slice(&k_flat[b * k_len..(b + 1) * k_len]);
        qkv[q_len + k_len..].copy_from_slice(&v_flat[b * v_len..(b + 1) * v_len]);
        let alpha_raw = &alpha_flat[b * n_heads..(b + 1) * n_heads];
        let beta_raw = &beta_flat[b * beta_len..(b + 1) * beta_len];
        let gate = &gate_flat[b * inner_dim..(b + 1) * inner_dim];

        let mut qkv_conv = vec![0.0f32; conv_ch];
        if hist_len > 0 && conv_state.len() == hist_len * conv_ch {
            for c in 0..conv_ch {
                let w_off = c * conv_k;
                let mut acc = 0.0f32;
                for t in 0..hist_len {
                    acc += conv_w[w_off + t] * conv_state[t * conv_ch + c];
                }
                acc += conv_w[w_off + hist_len] * qkv[c];
                qkv_conv[c] = silu(acc);
            }
            for t in 0..hist_len - 1 {
                conv_state.copy_within((t + 1) * conv_ch..(t + 2) * conv_ch, t * conv_ch);
            }
            conv_state[(hist_len - 1) * conv_ch..].copy_from_slice(&qkv);
        } else {
            for c in 0..conv_ch {
                qkv_conv[c] = silu(qkv[c]);
            }
        }

        let q_all = &qkv_conv[0..q_len];
        let k_all = &qkv_conv[q_len..q_len + k_len];
        let v_all = &qkv_conv[q_len + k_len..conv_ch];
        let mut y = vec![0.0f32; inner_dim];
        {
            use rayon::prelude::*;
            let head_state_len = k_dim * v_dim;
            y.par_chunks_mut(v_dim)
                .zip(ssm_state.par_chunks_mut(head_state_len))
                .enumerate()
                .for_each(|(h, (yh, state))| {
                    let sp = (alpha_raw[h] + ssm_dt[h]).max(-20.0);
                    let softplus = if sp > 20.0 { sp } else { (1.0 + sp.exp()).ln() };
                    let g = (ssm_a[h] * softplus).exp().clamp(0.0, 1.0);
                    for sv in state.iter_mut() { *sv *= g; }
                    let mut sk = vec![0.0f32; v_dim];
                    for j in 0..order {
                        let k_off = (j * n_heads + h) * k_dim;
                        let v_off = (j * n_heads + h) * v_dim;
                        if k_off + k_dim > k_all.len() || v_off + v_dim > v_all.len() { continue; }
                        let kj = &k_all[k_off..k_off + k_dim];
                        let vj = &v_all[v_off..v_off + v_dim];
                        let k_norm = kj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                        let inv_k = 1.0 / k_norm;
                        let beta = 1.0 / (1.0 + (-beta_raw[j * n_heads + h]).exp());
                        sk.fill(0.0);
                        for ki in 0..k_dim {
                            let kv = kj[ki] * inv_k;
                            let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim { sk[vi] += s_row[vi] * kv; }
                        }
                        for vi in 0..v_dim { sk[vi] = beta * (vj[vi] - sk[vi]); }
                        for ki in 0..k_dim {
                            let kv = kj[ki] * inv_k;
                            let s_row = &mut state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim { s_row[vi] += kv * sk[vi]; }
                        }
                    }
                    let q_off = h * k_dim;
                    if q_off + k_dim <= q_all.len() {
                        let qh = &q_all[q_off..q_off + k_dim];
                        let q_norm = qh.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
                        let qs = q_scale / q_norm;
                        yh.fill(0.0);
                        for ki in 0..k_dim {
                            let qv = qh[ki] * qs;
                            let s_row = &state[ki * v_dim..(ki + 1) * v_dim];
                            for vi in 0..v_dim { yh[vi] += s_row[vi] * qv; }
                        }
                    }
                });
        }
        if let Some(snaps) = step_snaps.as_deref_mut() {
            if snaps[b].ssm_states[layer].len() == ssm_state.len() {
                snaps[b].ssm_states[layer].copy_from_slice(ssm_state);
            } else {
                snaps[b].ssm_states[layer] = ssm_state.to_vec();
            }
            if snaps[b].conv_states[layer].len() == conv_state.len() {
                snaps[b].conv_states[layer].copy_from_slice(conv_state);
            } else {
                snaps[b].conv_states[layer] = conv_state.to_vec();
            }
        }
        for i in 0..inner_dim { y[i] *= silu(gate[i]); }
        for g in 0..n_heads {
            let s = g * group_size;
            let e = (s + group_size).min(inner_dim);
            backend.rmsnorm(&y[s..e], &ssm_norm[s..e], rms_norm_eps, &mut y_norms[b][s..e])?;
        }
    }

    let out_name = format!("blk.{layer}.attn_output.weight");
    let oi = gguf.tensors.get(&out_name).ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let ob = gguf.tensor_bytes(&out_name).ok_or_else(|| EngineError::MissingTensor(out_name.clone()))?;
    let mut out_flat = vec![0.0f32; nb * dim];
    {
        let ys: Vec<&[f32]> = y_norms.iter().map(|v| v.as_slice()).collect();
        let mut ops = [(ob, oi.ggml_type, dim, out_flat.as_mut_slice())];
        backend.matvec_batch_same_xs(&ys, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }
    for b in 0..nb {
        x_outs[b].copy_from_slice(&out_flat[b * dim..(b + 1) * dim]);
    }
    // Host fallback mutated ssm_state/conv_state; push updated state to any device copy.
    let _ = backend.sync_gdp_state_from_host(ssm_state, conv_state);
    Ok(())
}

