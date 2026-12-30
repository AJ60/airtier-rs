"""Fused linear-cross-entropy that never materialises ``[N, vocab]`` logits.

Qwen3.8's lm_head is 248320 × 5120 (2.54GB bf16). A naive ``hidden @ W.T`` at
seq 2048 is another ~2GB of fp32 logits. This walks the vocabulary in chunks,
keeps a running log-sum-exp, and recomputes the same chunks in backward to get
``d_hidden``. ``W`` may live on CPU.
"""

import torch


def _compute_device(hidden):
    """Matmuls follow ``hidden`` unless it is on CPU and CUDA is available."""
    if hidden.is_cuda or not torch.cuda.is_available():
        return hidden.device
    return torch.device("cuda")


class _ChunkedCE(torch.autograd.Function):
    """Tensor-only front door; all configuration travels through ``apply``.

    Nothing is stored on the class, so concurrent or interleaved calls with different weights,
    chunk sizes, ignore indices or reductions cannot clobber each other's settings.
    """

    @staticmethod
    def forward(ctx, hidden, labels, weight, chunk_size, ignore_index, reduction):
        if weight.dim() != 2:
            raise ValueError(
                f"weight must be 2D [vocab, hidden], got shape {tuple(weight.shape)}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"unsupported reduction {reduction!r}")

        compute_device = _compute_device(hidden)
        h = hidden.to(compute_device)
        n, hidden_dim = h.shape
        vocab, weight_dim = weight.shape
        if vocab <= 0:
            raise ValueError("weight must have a non-empty vocabulary dimension")
        if weight_dim != hidden_dim:
            raise ValueError(
                f"weight hidden dimension {weight_dim} != hidden dimension {hidden_dim}")
        chunk_size = int(chunk_size)
        if chunk_size < 1:
            chunk_size = vocab
        ignore_index = int(ignore_index)

        labels = labels.reshape(-1).to(device=compute_device)
        if labels.numel() != n:
            raise ValueError(f"labels has {labels.numel()} elements, hidden has {n} rows")

        valid = labels != ignore_index
        if valid.any():
            invalid = valid & ((labels < 0) | (labels >= vocab))
            if invalid.any():
                bad = labels[invalid][:5].tolist()
                raise ValueError(
                    f"labels contains out-of-range token ids {bad} for vocab size {vocab}")

        logz = torch.full((n,), float("-inf"), device=compute_device, dtype=torch.float32)
        target_logit = torch.zeros(n, device=compute_device, dtype=torch.float32)

        with torch.no_grad():
            for start in range(0, vocab, chunk_size):
                end = min(start + chunk_size, vocab)
                w = weight[start:end].to(device=compute_device, dtype=h.dtype)
                logits = (h @ w.t()).float()
                logz = torch.logaddexp(logz, logits.logsumexp(dim=-1))
                in_chunk = valid & (labels >= start) & (labels < end)
                if in_chunk.any():
                    rows = in_chunk.nonzero(as_tuple=False).squeeze(-1)
                    target_logit[rows] = logits[rows, labels[rows] - start]

        n_valid = max(int(valid.sum().item()), 1)
        per_token = torch.where(valid, logz - target_logit, torch.zeros_like(logz))
        if reduction == "sum":
            loss = per_token.sum()
        elif reduction == "none":
            loss = per_token
        else:
            loss = per_token.sum() / n_valid

        # Keep tensors needed by backward on a device we control; labels were already moved to
        # compute_device, so pin them to hidden's device when saving to match autograd's lifetime.
        ctx.save_for_backward(hidden, labels.to(hidden.device), logz.to(hidden.device),
                              valid.to(hidden.device))
        ctx.weight = weight
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.n_valid = n_valid
        ctx.reduction = reduction
        ctx.compute_device = compute_device
        return loss if loss.device == hidden.device else loss.to(hidden.device)

    @staticmethod
    def backward(ctx, grad_loss):
        hidden, labels, logz, valid = ctx.saved_tensors
        weight = ctx.weight
        compute_device = ctx.compute_device
        h = hidden.to(compute_device)
        labels = labels.to(compute_device)
        valid = valid.to(compute_device)
        logz = logz.to(compute_device)
        vocab = weight.shape[0]
        chunk_size = ctx.chunk_size

        scale = grad_loss.to(device=compute_device, dtype=torch.float32)
        if ctx.reduction == "mean":
            scale = scale / max(ctx.n_valid, 1)
        elif ctx.reduction == "none":
            scale = scale.reshape(-1)

        d_hidden = torch.zeros(h.shape, device=compute_device, dtype=torch.float32)

        for start in range(0, vocab, chunk_size):
            end = min(start + chunk_size, vocab)
            w = weight[start:end].to(device=compute_device, dtype=h.dtype)
            logits = (h @ w.t()).float()
            probs = torch.exp(logits - logz.unsqueeze(-1))
            in_chunk = valid & (labels >= start) & (labels < end)
            if in_chunk.any():
                rows = in_chunk.nonzero(as_tuple=False).squeeze(-1)
                probs[rows, labels[rows] - start] -= 1.0
            probs = probs.masked_fill(~valid.unsqueeze(-1), 0.0)
            if ctx.reduction == "none":
                d_hidden += (probs * scale.unsqueeze(-1)) @ w.float()
            else:
                d_hidden += (probs @ w.float()) * scale

        d_hidden = d_hidden.to(dtype=hidden.dtype, device=hidden.device)
        # Grads for: hidden, labels, weight, chunk_size, ignore_index, reduction.
        return d_hidden, None, None, None, None, None


def chunked_linear_cross_entropy(
    hidden,
    weight,
    labels,
    chunk_size=4096,
    ignore_index=-100,
    reduction="mean",
):
    """Cross-entropy of ``hidden @ weight.T`` vs ``labels``, chunked over vocab.

    ``hidden`` is ``[N, H]`` or ``[B, S, H]`` and may live on CPU. ``weight`` is
    ``[V, H]`` and may live on CPU. ``labels`` matches hidden's token layout.
    """
    if not torch.is_tensor(hidden) or not torch.is_tensor(weight) or not torch.is_tensor(labels):
        raise TypeError("hidden, weight and labels must be tensors")
    if hidden.dim() == 3:
        hidden = hidden.reshape(-1, hidden.shape[-1])
    elif hidden.dim() != 2:
        raise ValueError(f"hidden must be 2D or 3D, got shape {tuple(hidden.shape)}")
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D [vocab, hidden], got shape {tuple(weight.shape)}")
    if hidden.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"hidden dimension {hidden.shape[-1]} != weight hidden dimension {weight.shape[1]}")
    labels = labels.reshape(-1)
    if labels.numel() != hidden.shape[0]:
        raise ValueError(f"labels has {labels.numel()} elements, hidden has {hidden.shape[0]} rows")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction {reduction!r}")
    return _ChunkedCE.apply(hidden, labels, weight, int(chunk_size), int(ignore_index), reduction)
