# `airtier-rs` Benchmark Report (2026-12-31)

**Hardware:**
- **CPU:** AMD Ryzen 7 5800H with Radeon Graphics (8C / 16T, Zen 3)
- **RAM:** 31.3 GiB (`25.7 GB/s` probed)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, `sm_86`)
- **CUDA:** Toolkit v13.4 (`nvcc`), driver `621.47`
- **Comparison engine:** `llama.cpp` CUDA build `b13159` (`fad91a8ee`)

---

## 1. End-to-End & 32K+ Context Comparison

| Model | Engine | Status | Prefill | Decode | 32K Context | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **NemoChonk-Nano-95B-A7B** (`UD-IQ2_XXS`, 24.90 GiB) | `airtier-rs` (CUDA + CPU MoE) | Works | **6.2 tok/s** (21 tok chat) | **8.90 tok/s** (raw) / **8.57 tok/s** (chat) | `bench-ctx`: **21.93 tok/s raw** / **43.87 tok/s spec** (136 MiB RAM KV) | `bench-ctx` uses synthetic routing + 174 hot VRAM experts + 4/4 n-gram spec |
| **NemoChonk-Nano-95B-A7B** (`UD-IQ2_XXS`, 24.90 GiB) | `llama.cpp` (`b13159` CUDA & WinGet Vulkan) | Unsupported | — | — | — | `unknown model architecture: 'nemochonk'` |
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.83 GiB, 56.38B incl. PLE) | `llama.cpp` (`b13159` CUDA, `ngl=99, ncmoe=40, t=16, q8_0 KV, fa=1`) | Works | **38.46 tok/s** (`pp64 @ 0`) / **60.71 tok/s** (`pp64 @ 32K`) | **17.71 tok/s** (`tg16 @ 0`) / **18.21 tok/s** (`tg16 @ 32K`) | Near-zero slowdown at 32K | Full HC/GDN/QSA/PLE implemented |
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.83 GiB) | `airtier-rs` | Config only | — | — | — | `Qwen4ExpConfig` parses cleanly; forward pass not yet implemented |

---

## 2. `airtier-rs` `bench-ctx` Scaling (NemoChonk-95B, 32K–256K)

| Context | RAM KV | VRAM Experts | Exp (ms) | Trk (ms) | Attn (ms) | Raw tok/s | Spec tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32K | 136.0 MiB | 174 hot | 45.1 | 12.2 | 4.51 | 21.93 | 43.87 |
| 64K | 272.0 MiB | 174 hot | 24.3 | 17.6 | 4.04 | 37.54 | 75.09 |
| 128K | 544.0 MiB | 174 hot | 25.5 | 16.0 | 4.13 | 36.13 | 72.26 |
| 256K | 1088.0 MiB | 174 hot | 25.0 | 12.2 | 4.32 | 39.33 | 78.66 |

---

## 3. Kernel Bandwidth Microbenchmarks

### CPU MoE (`IQ2_XS` + `IQ1_S`, 14.53 MiB DRAM-bound)
- **16T, 1-row `Q8_K` (`slices=5`):** `1.364 ms/layer` → **11.17 GB/s** (winner)
- Load-balanced `f32` (`slices=5`): `1.660 ms/layer` → `9.18 GB/s`
- Fused 1-barrier 16T `Q8_K`: `1.807 ms/layer` → `8.43 GB/s`
- Load-balanced 8-core (no SMT) `Q8_K`: `2.066 ms/layer` → `7.37 GB/s`
- Naive 10-expert: `2.237 ms/layer` → `6.81 GB/s`
- Fused 1-barrier 8-core (no SMT) `Q8_K`: `2.804 ms/layer` → `5.43 GB/s`

### GPU vs CPU Matrix Bandwidth (23.91 MiB)
- **GPU `Q4_K dp4a`:** `0.256 ms` → **97.82 GB/s**
- **GPU `Q2_0 dp4a r4`:** `0.342 ms` → **73.30 GB/s** (kept; `r2` regressed to `62.12 GB/s` and was reverted)
- **CPU `Q2_0 Q8_K AVX2`:** `1.499 ms` → **16.73 GB/s**
- **CPU `Q2_0 f32 LUT`:** `1.575 ms` → **15.91 GB/s**

### CUDA Register Audit (`sm_86`, `--ptxas-options=-v`)
- `k_matmul_q2_0_dp4a_t<7>`: **48 registers, 0 bytes stack, 0 spills**
- `k_matmul_q2_0_dp4a_t<8>`: **40 registers, 0 bytes stack, 0 spills**

### Verification
- `cargo test --workspace`: all unit tests pass.
- `cargo test -p airtier-backend --features cuda --test cuda_parity`: **14/14 passed**.
