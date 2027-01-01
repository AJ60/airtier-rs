use crate::{EngineError, ModelConfig};
use airtier_backend::ComputeBackend;
use airtier_format::{GgmlType, GgufFile};
use airtier_kv::PagedKvCache;

pub(crate) const MQA_HEADS: usize = 16;
pub(crate) const MQA_HEAD_DIM: usize = 256;

#[inline]
fn attn_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot256_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= MQA_HEAD_DIM {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                acc1,
            );
            i += 16;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let mut s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy256_avx2(dst: &mut [f32], w: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let vw = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 8 <= MQA_HEAD_DIM {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, s, d));
            i += 8;
        }
    }
}

#[inline]
fn dot256_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..MQA_HEAD_DIM {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn axpy256_scalar(dst: &mut [f32], w: f32, src: &[f32]) {
    for i in 0..MQA_HEAD_DIM {
        dst[i] += w * src[i];
    }
}

/// Exact full NoPE MQA attention for one query over `seq_len` cached K/V positions in RAM.
///
/// Each cached K/V vector is decoded ONCE (the old path decoded K and V once per head = 16x
/// redundant work), positions are parallelized across CPU threads, and the 256-wide dot / axpy
/// loops use AVX2+FMA when available. Cost is linear in `seq_len` instead of 16x linear.
pub(crate) fn mqa_attention_impl(
    kv_cache: &PagedKvCache,
    block_table: &[usize],
    kv_layer: usize,
    q: &[f32],
    seq_len: usize,
    attn_out: &mut [f32],
) -> Result<(), EngineError> {
    use rayon::prelude::*;
    attn_out.fill(0.0);
    if seq_len == 0 {
        return Ok(());
    }
    let scale = 1.0f32 / (MQA_HEAD_DIM as f32).sqrt();
    let bs = kv_cache.block_size().max(1);
    // Optional Quest page-sparse attention at long context (>2048 toks): selects sink pages
    // plus top-k middle pages using pre-FWHT min/max bounds (no-op when AIRTIER_KV_QUEST!=1).
    let selected_positions: Option<Vec<usize>> = if seq_len > 2048 && block_table.len() > 132 {
        let mut q_mean = [0.0f32; MQA_HEAD_DIM];
        let inv_h = 1.0f32 / MQA_HEADS as f32;
        for h in 0..MQA_HEADS {
            let qh = &q[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
            for i in 0..MQA_HEAD_DIM {
                q_mean[i] += qh[i] * inv_h;
            }
        }
        let mut sel_blocks = Vec::new();
        kv_cache.select_top_k_pages(block_table, kv_layer, &q_mean, 2, 4, 128, &mut sel_blocks);
        if sel_blocks.len() < block_table.len() {
            let mut pos_list = Vec::with_capacity(sel_blocks.len() * bs);
            for bi in sel_blocks {
                let p0 = bi * bs;
                let p1 = (p0 + bs).min(seq_len);
                pos_list.extend(p0..p1);
            }
            Some(pos_list)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(positions) = selected_positions {
        let n_sel = positions.len();
        let avx2 = attn_has_avx2_fma();
        let mut scores = vec![0.0f32; MQA_HEADS * n_sel];
        let mut k_buf = vec![0.0f32; MQA_HEAD_DIM];
        for (i, &t) in positions.iter().enumerate() {
            kv_cache.read_k(block_table, kv_layer, t, &mut k_buf)?;
            for h in 0..MQA_HEADS {
                let qh = &q[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                let dot = if avx2 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        unsafe { dot256_avx2(qh, &k_buf) }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        dot256_scalar(qh, &k_buf)
                    }
                } else {
                    dot256_scalar(qh, &k_buf)
                };
                scores[h * n_sel + i] = dot * scale;
            }
        }
        for h in 0..MQA_HEADS {
            let row = &mut scores[h * n_sel..(h + 1) * n_sel];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - m).exp();
                sum += *v;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        let mut v_buf = vec![0.0f32; MQA_HEAD_DIM];
        for (i, &t) in positions.iter().enumerate() {
            let mut any = false;
            for h in 0..MQA_HEADS {
                if scores[h * n_sel + i] > 1e-7 {
                    any = true;
                    break;
                }
            }
            if !any {
                continue;
            }
            kv_cache.read_v(block_table, kv_layer, t, &mut v_buf)?;
            for h in 0..MQA_HEADS {
                let w = scores[h * n_sel + i];
                if w > 1e-7 {
                    let oh = &mut attn_out[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            unsafe { axpy256_avx2(oh, w, &v_buf) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            axpy256_scalar(oh, w, &v_buf);
                        }
                    } else {
                        axpy256_scalar(oh, w, &v_buf);
                    }
                }
            }
        }
        return Ok(());
    }

    let threads = rayon::current_num_threads().max(1);
    let chunk = ((seq_len + threads * 2 - 1) / (threads * 2)).max(256);
    let n_chunks = (seq_len + chunk - 1) / chunk;

    // Pass 1: decode each K once and score all 16 heads for a chunk of positions.
    let score_parts: Vec<Vec<f32>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| -> Result<Vec<f32>, EngineError> {
            let t0 = c * chunk;
            let t1 = (t0 + chunk).min(seq_len);
            let len = t1 - t0;
            let mut local = vec![0.0f32; MQA_HEADS * len];
            let mut k_buf = vec![0.0f32; MQA_HEAD_DIM];
            let avx2 = attn_has_avx2_fma();
            for (i, t) in (t0..t1).enumerate() {
                kv_cache.read_k(block_table, kv_layer, t, &mut k_buf)?;
                for h in 0..MQA_HEADS {
                    let qh = &q[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                    let dot = if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            unsafe { dot256_avx2(qh, &k_buf) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            dot256_scalar(qh, &k_buf)
                        }
                    } else {
                        dot256_scalar(qh, &k_buf)
                    };
                    local[h * len + i] = dot * scale;
                }
            }
            Ok(local)
        })
        .collect::<Result<Vec<_>, EngineError>>()?;

    let mut scores: Vec<Vec<f32>> = vec![vec![0.0f32; seq_len]; MQA_HEADS];
    for (c, local) in score_parts.iter().enumerate() {
        let t0 = c * chunk;
        let t1 = (t0 + chunk).min(seq_len);
        let len = t1 - t0;
        for h in 0..MQA_HEADS {
            scores[h][t0..t1].copy_from_slice(&local[h * len..(h + 1) * len]);
        }
    }
    scores.par_iter_mut().for_each(|s| {
        let mut m = f32::NEG_INFINITY;
        for &v in s.iter() {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0.0f32;
        for v in s.iter_mut() {
            let e = (*v - m).exp();
            *v = e;
            sum += e;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in s.iter_mut() {
                *v *= inv;
            }
        }
    });

    // Pass 2: decode each V once and accumulate into all 16 heads (chunked reduction).
    let acc_parts: Vec<Vec<f32>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| -> Result<Vec<f32>, EngineError> {
            let t0 = c * chunk;
            let t1 = (t0 + chunk).min(seq_len);
            let mut acc = vec![0.0f32; MQA_HEADS * MQA_HEAD_DIM];
            let mut v_buf = vec![0.0f32; MQA_HEAD_DIM];
            let avx2 = attn_has_avx2_fma();
            for t in t0..t1 {
                let mut any = false;
                for h in 0..MQA_HEADS {
                    if scores[h][t] > 1e-7 {
                        any = true;
                        break;
                    }
                }
                if !any {
                    continue;
                }
                kv_cache.read_v(block_table, kv_layer, t, &mut v_buf)?;
                for h in 0..MQA_HEADS {
                    let w = scores[h][t];
                    if w > 1e-7 {
                        let oh = &mut acc[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                        if avx2 {
                            #[cfg(target_arch = "x86_64")]
                            {
                                unsafe { axpy256_avx2(oh, w, &v_buf) }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                axpy256_scalar(oh, w, &v_buf);
                            }
                        } else {
                            axpy256_scalar(oh, w, &v_buf);
                        }
                    }
                }
            }
            Ok(acc)
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    for acc in &acc_parts {
        for i in 0..attn_out.len() {
            attn_out[i] += acc[i];
        }
    }
    Ok(())
}

/// Real MQA attention (`16 Q heads : 1 KV head`, `head_dim = 256`) using the paged RAM KV cache.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nemo_mqa_attention<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    config: &ModelConfig,
    kv_cache: &mut PagedKvCache,
    layer: usize,
    kv_layer: usize,
    block_table: &mut Vec<usize>,
    pos: usize,
    x_norm: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let dim = config.dim;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let q_dim = n_heads * head_dim; // 4096
    let kv_dim = head_dim; // 256 (1 KV head)

    let proj = |suffix: &str, rows: usize, cols: usize, inp: &[f32], dst: &mut [f32]| -> Result<(), EngineError> {
        let tn = format!("blk.{layer}.{suffix}");
        let info = gguf
            .tensors
            .get(&tn)
            .ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        let raw = gguf
            .tensor_bytes(&tn)
            .ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        backend
            .matvec(raw, info.ggml_type, rows, cols, inp, dst)
            .map_err(|e| EngineError::Backend(e.to_string()))
    };

    let mut q = vec![0.0f32; q_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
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
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 3] = [
            (qb, qt, q_dim, &mut q),
            (kb, kt, kv_dim, &mut k),
            (vb, vt, kv_dim, &mut v),
        ];
        backend
            .matvec_batch_same_x(x_norm, &mut ops)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
    }

    // NoPE: position information only enters NemoChonk through the GDP mixers.
    kv_cache.write_kv(block_table, kv_layer, pos, &k, &v)?;

    let seq_len = pos + 1;
    let mut attn_out = vec![0.0f32; q_dim];
    mqa_attention_impl(kv_cache, block_table, kv_layer, &q, seq_len, &mut attn_out)?;

    proj("attn_output.weight", dim, q_dim, &attn_out, out)
}


/// Batched NoPE MQA attention reading Q/K/V/O weights ONCE across `nb` tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nemo_mqa_attention_batch<B: ComputeBackend>(
    backend: &B,
    gguf: &GgufFile,
    config: &ModelConfig,
    kv_cache: &mut PagedKvCache,
    layer: usize,
    kv_layer: usize,
    block_table: &mut Vec<usize>,
    start_pos: usize,
    x_norms: &[Vec<f32>],
    outs: &mut [Vec<f32>],
) -> Result<(), EngineError> {
    let nb = x_norms.len();
    let dim = config.dim;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = head_dim;
    let fetch = |suffix: &str| -> Result<(&[u8], GgmlType), EngineError> {
        let tn = format!("blk.{layer}.{suffix}");
        let info = gguf.tensors.get(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        let raw = gguf.tensor_bytes(&tn).ok_or_else(|| EngineError::MissingTensor(tn.clone()))?;
        Ok((raw, info.ggml_type))
    };
    let (qb, qt) = fetch("attn_q.weight")?;
    let (kb, kt) = fetch("attn_k.weight")?;
    let (vb, vt) = fetch("attn_v.weight")?;
    let mut q_flat = vec![0.0f32; nb * q_dim];
    let mut k_flat = vec![0.0f32; nb * kv_dim];
    let mut v_flat = vec![0.0f32; nb * kv_dim];
    {
        let xs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
        let mut ops: [(&[u8], GgmlType, usize, &mut [f32]); 3] = [
            (qb, qt, q_dim, &mut q_flat),
            (kb, kt, kv_dim, &mut k_flat),
            (vb, vt, kv_dim, &mut v_flat),
        ];
        backend.matvec_batch_same_xs(&xs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }

    let mut attn_outs: Vec<Vec<f32>> = (0..nb).map(|_| vec![0.0f32; q_dim]).collect();
    for b in 0..nb {
        let pos = start_pos + b;
        kv_cache.write_kv(
            block_table,
            kv_layer,
            pos,
            &k_flat[b * kv_dim..(b + 1) * kv_dim],
            &v_flat[b * kv_dim..(b + 1) * kv_dim],
        )?;
    }
    let total_len = start_pos + nb;
    if total_len <= 1024 {
        // Fast path: dequantize K/V history ONCE for the whole batch (instead of nb times)
        // and run tight single-thread AVX2 with zero Rayon barrier overhead.
        let mut k_all = vec![0.0f32; total_len * kv_dim];
        let mut v_all = vec![0.0f32; total_len * kv_dim];
        for t in 0..total_len {
            kv_cache.read_k(block_table, kv_layer, t, &mut k_all[t * kv_dim..(t + 1) * kv_dim])?;
            kv_cache.read_v(block_table, kv_layer, t, &mut v_all[t * kv_dim..(t + 1) * kv_dim])?;
        }
        let scale = 1.0f32 / (MQA_HEAD_DIM as f32).sqrt();
        let avx2 = attn_has_avx2_fma();
        let mut scores = vec![0.0f32; MQA_HEADS * total_len];
        for b in 0..nb {
            let seq_len = start_pos + b + 1;
            let q = &q_flat[b * q_dim..(b + 1) * q_dim];
            for t in 0..seq_len {
                let k_vec = &k_all[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..MQA_HEADS {
                    let qh = &q[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                    let dot = if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            unsafe { dot256_avx2(qh, k_vec) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            dot256_scalar(qh, k_vec)
                        }
                    } else {
                        dot256_scalar(qh, k_vec)
                    };
                    scores[h * total_len + t] = dot * scale;
                }
            }
            for h in 0..MQA_HEADS {
                let row = &mut scores[h * total_len..h * total_len + seq_len];
                let mut m = f32::NEG_INFINITY;
                for &s in row.iter() {
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in row.iter_mut() {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for s in row.iter_mut() {
                    *s *= inv;
                }
            }
            let out_b = &mut attn_outs[b];
            out_b.fill(0.0);
            for t in 0..seq_len {
                let v_vec = &v_all[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..MQA_HEADS {
                    let w = scores[h * total_len + t];
                    if w > 1e-7 {
                        let oh = &mut out_b[h * MQA_HEAD_DIM..(h + 1) * MQA_HEAD_DIM];
                        if avx2 {
                            #[cfg(target_arch = "x86_64")]
                            {
                                unsafe { axpy256_avx2(oh, w, v_vec) }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                axpy256_scalar(oh, w, v_vec);
                            }
                        } else {
                            axpy256_scalar(oh, w, v_vec);
                        }
                    }
                }
            }
        }
    } else {
        for b in 0..nb {
            let pos = start_pos + b;
            let q = &q_flat[b * q_dim..(b + 1) * q_dim];
            mqa_attention_impl(
                kv_cache,
                block_table,
                kv_layer,
                q,
                pos + 1,
                &mut attn_outs[b],
            )?;
        }
    }
    let (ob, ot) = fetch("attn_output.weight")?;
    let mut out_flat = vec![0.0f32; nb * dim];
    {
        let a_refs: Vec<&[f32]> = attn_outs.iter().map(|v| v.as_slice()).collect();
        let mut ops = [(ob, ot, dim, out_flat.as_mut_slice())];
        backend.matvec_batch_same_xs(&a_refs, &mut ops).map_err(|e| EngineError::Backend(e.to_string()))?;
    }
    for b in 0..nb {
        outs[b].copy_from_slice(&out_flat[b * dim..(b + 1) * dim]);
    }
    Ok(())
}

