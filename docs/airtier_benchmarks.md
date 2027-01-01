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
| 19-tok prefill (default `nb=8`) | 19 tok in 2.51s (**7.6 tok/s**) | **11.83–12.15 tok/s** (32 tok) | Warm `nb=8`: **424.2 ms** (`53.0 ms/tok`, `gdp=66.7`, `moe=294.6`) |
| 57-tok prefill (code prompt, `ngram k=4/k=6`) | 57 tok in 4.17s (**13.7 tok/s**) | **7.13–7.24 tok/s** (64 tok) | `k=4`: 45.0% accept; `k=6`: 17.9% accept |
| `--mtp --draft-k 2` (`AIRTIER_MTP_CPU=0`) | 6 tok in 1.77s (3.4 tok/s) | **7.15 tok/s** (8.95s) | +7.7% via GPU async D2H GDP snapshots; 91 pinned (18.8% hits) |
| `--mtp --draft-k 2` (`AIRTIER_MTP_CPU=1`) | 6 tok in 1.78s (3.4 tok/s) | **7.80 tok/s** (8.21s) | **+17.5%** vs original 6.64 tok/s; **143 pinned (26.0% hits)** |
| `--chat` single-turn (64 tok, `rp=1.08`) | 26 tok in 2.94s (**8.8 tok/s**) | **7.22 tok/s** (42 tok, EOS) | Answers `"Paris is the capital of France."` |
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
