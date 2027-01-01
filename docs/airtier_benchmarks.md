# airtier-rs Benchmarks

Hardware: AMD Ryzen 7 5800H (8C/16T), 31.3 GiB DDR4 (~32.0 GB/s), NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB, `sm_86`, driver `621.47`, `nvcc` 13.4).

## NemoChonk-Nano-95B-A7B-Preview (`UD-IQ2_XXS`, 24.92 GiB)

Always run with CUDA + CPU (`--backend cuda`).

| Configuration | Prefill | Decode | Notes |
|---|---|---|---|
| Standard (`--speculative none`, 64 tok) | 6 tok in 1.74s (**3.4 tok/s**) | **12.65 tok/s** (80.2 ms/tok) | 144 pinned experts, 19.7% hits, `gpu_busy=59.3%`, `cpu_busy=41.8%` |
| `--speculative ngram --draft-k 4` (64 tok) | 6 tok in 1.75s (**3.4 tok/s**) | **12.68 tok/s** (78.9 ms/tok) | 24/28 accepted (**85.7%**), 145 pinned, 23.9% hits, `gpu_busy=61.7%` |
| Standard (128 tok) | 6 tok in 1.98s (3.0 tok/s) | **12.57 tok/s** (79.7 ms/tok) | 142 pinned, 21.2% hits |
| 19-tok prefill (`AIRTIER_BATCH_MAX=16`) | 19 tok in 2.35s (**8.1 tok/s**) | **12.40–12.54 tok/s** (32 tok) | Warm `nb=3`: **182.1 ms** (`60.7 ms/tok`, `gdp=33.4`, `moe=126.3`) |
| 19-tok prefill (default `nb=8`) | 19 tok in 2.54s (**7.5 tok/s**) | **12.15 tok/s** (32 tok) | Warm `nb=8`: **436–441 ms** (`54.5–55.2 ms/tok`, `gdp=71`, `moe=298–307`) |
| CPU-only fallback (16 tok) | 6 tok in 2.48s (2.4 tok/s) | **2.21 tok/s** | Reference fallback only |

## Small & Dense Local Models (`--temp 0`)

| Model | Backend | Prefill | Decode |
|---|---|---|---|
| `SmolLM2-135M-Instruct-Q8_0.gguf` | CUDA (107 MiB resident) | 19.5 tok/s | **40.98 tok/s** |
| `SmolLM2-135M-Instruct-Q8_0.gguf` | CPU | 82.5 tok/s | **78.43 tok/s** |
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | CUDA (557 MiB resident) | 5.5 tok/s | **46.49 tok/s** |
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | CPU | 13.0 tok/s | **13.35 tok/s** |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (`qwen35`) | CUDA+CPU (3036 MiB resident) | 0.5 tok/s | **2.34 tok/s** |

## Verification Gates
- `cargo test --workspace` — CPU unit & integration suite
- `cargo test --release -p airtier-backend --features cuda --test cuda_parity` — **20 passed, 1 ignored** (includes `gdp_sync_tests` + `gdp_batch_parity`)
- `cargo test --release -p airtier-backend --lib iq_quants` — **3 passed** (includes distinct multi-block 2row/4row Q8_K parity)
