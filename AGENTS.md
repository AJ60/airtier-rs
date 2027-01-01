# AGENTS.md

This repo contains **two independent implementations** with no bindings between them:
- **Python AirLLM** (upstream): package source in `air_llm/airllm/`, packaging in `air_llm/setup.py`.
- **Rust `airtier-rs`** (this fork, `origin` = `AJ60/airtier-rs`): Cargo workspace in `crates/`, binary name `airtier`.

## Rust (`airtier`)

```bash
cargo test --workspace                         # CPU-only unit tests, no GGUF/GPU/network needed
cargo build --release -p airtier-cli           # CPU build -> target/release/airtier.exe
cargo run --release -p airtier-cli -- --help   # binary is `airtier`, not `airtier-cli`
cargo build --release -p airtier-cli --features cuda
```
- Subcommands: `probe`, `plan`, `inspect`, `run`, `serve`, `connect`, `split`, `bench-moe`, `plan-gguf`, `bench-ctx`.
- `cuda` is an **opt-in Cargo feature** (`airtier-cli/cuda` -> `airtier-backend/cuda`). Runtime `--backend cuda` bails unless built with `--features cuda`.
- CUDA build uses `crates/airtier-backend/build.rs`, which invokes `nvcc` + `cudart` directly (not cudarc). Default arch is `sm_86`; override with `AIRTIER_CUDA_ARCH` (comma-separated fatbin supported). On Windows it locates `vcvars64.bat` via `AIRTIER_VCVARS64`, `vswhere`, or common Visual Studio install paths; `build.rs` tracks `cuda/kernels.cu`, `cuda/kernels_gdp.cuh`, `cuda/iq_tables.cuh`, `build.rs`, and the build env vars. Kernel edits in `cuda/kernels.cu` require matching `extern "C"` declarations in `src/cuda.rs` plus parity tests.
- `CudaBackend` uploads weights to persistent VRAM once (keyed by host slice pointer). Budget auto-sizes from free VRAM after context init (log line `CUDA auto budget`); override with `--vram-mb` or `AIRTIER_VRAM_MB`. Over budget/unsupported/unavailable falls back to CPU. `--vram-policy auto` (default) uses `hybrid` when the dense trunk fits, else `experts`; auto switches to `experts` only when trunk > 2× budget.
- Crate roles: `core` (types/planner), `format` (mmap GGUF/multipart + safetensors), `profile` (hardware probe/placement), `tier` (SLRU expert cache, `RamExpertPool`, `SsdPrefetchRing`, double-buffer placement), `kv` (paged contiguous-slab prefix KV cache), `backend` (quant kernels CPU AVX2/FMA + CUDA), `engine` (forward passes in `lib.rs` + extracted `gdp.rs`/`mqa.rs`/`moe.rs`, NemoChonk/Qwen35/Qwen4Exp engines, tiered `expert_store.rs`, SSD n-gram index, speculative, telemetry, grammar, tokenizer), `server` (axum OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`, ATEM/ChatML/MistralV15 chat formats), `cli`.
- `GgmlType` in `airtier-format` recognizes more layouts than `ComputeBackend::matvec` computes. Adding a quantization type requires at least format layout + CPU dispatch/tests; CUDA needs a kernel + FFI wiring. Embedding/norm loading supports an even smaller subset (F32/F16/Q8_0/Q4K/Q6K). IQ4XS/Q4K CPU expert matvecs pre-quantize activations to Q8_K (`iq_quants::quantize_row_q8_k_into`); `AIRTIER_ACT_Q8K` toggles the Q4_K activation path.
- `airtier probe` writes `%USERPROFILE%\.airtier\profile.json` (or `$HOME/.airtier/profile.json`); `plan` loads it if present, otherwise probes live.
- `bench-moe` and `bench-ctx` are model-specific benchmark harnesses (NemoChonk-95B-A7B) with hardcoded tensor/routing assumptions; no GGUF fixtures are included.

## Performance work (`airtier`)

Full handoff: `C:\Users\alojy\.gemini\antigravity\brain\baeafbfc-eae2-4540-9fc1-2dfe3b185a5e\handoff.md`. Goal: **15-20+ tok/s** real decode (CUDA trunk + CPU MoE, KV cache in System RAM). Current: **~11.0-11.1 tok/s** NemoChonk-95B-A7B decode (~100 ms/tok, 143-145 pinned experts, `gpu_busy` ~53%, `cpu_busy` ~49%); **~14.0-15.4 tok/s** Qwen4-35B-A3B short prompts (`~60-75 ms/tok` warm, 493 hot experts pinned, gdn ~22 ms / moe ~26-32 ms / lm ~4.5 ms); long prompts (>10 prefill toks) evict page cache for the 29.8 GiB model on 31.3 GiB RAM and drop to ~3.5 tok/s (moe cpu gu spikes 100-280 ms) - benchmark sequentially with short prompts; CPU-only fallback 2.2-3.2 tok/s. `docs/airtier_benchmarks.md` has the NemoChonk + small/dense tables (no Qwen4Exp table).

### Gates before any perf commit
- Rust: `cargo test --workspace`
- CUDA / `src/cuda.rs`: `cargo test --release -p airtier-backend --features cuda --test cuda_parity` (26 passed, 1 ignored `q2_0_gpu_bw_bench`; includes `gdp_*`, `qwen4_hc_mix_parity`, `qwen4_gdn_step_parity`, `qwen4_recurrent_layer_parity`, `qwen4_full_attn_layer_parity`, `qwen4_final_logits_parity`, `bf16_matvec_parity`)
- IQ AVX2: `cargo test --release -p airtier-backend --lib iq_quants` + `moe_bw_bench bench_all_iq_formats_dram -- --ignored --nocapture`
- Sanity: `airtier run <gguf> --prompt "The capital of France is" --max-tokens 16 --backend cuda` (coherent; always prefer CUDA+CPU).
- CI (`.github/workflows/ci.yml`) is CPU-only Linux (no CUDA build); `cargo fmt --check` / `clippy` are advisory, `cargo test --workspace --locked` is the hard gate.

### Bottlenecks / model notes
- NemoChonk (95B-A7B, `IQ2_XXS`): GPU serial trunk ~32 ms/tok; CPU MoE experts ~32 ms/tok; `gpu_moe` ~15 ms/tok. Warm `forward_tokens_batch`: `nb=8` ~424–441 ms (`53–55 ms/tok`), `nb=3` ~182 ms (`60.7 ms/tok`). Prefill uses larger batches (`AIRTIER_BATCH_MAX=16` best); `expert_store` / RAM tier is disabled by default when model ≤ 80% of total RAM (`AIRTIER_RAM_TIER=1` forces it; forced/blocking RAM tier regressed decode to 4.7–7 tok/s). Decode populates RAM tier only via non-blocking background SSD prefetch; prefill is peek-only.
- MTP speculative (`--mtp --draft-k 2`): ~7.2-7.8 tok/s, still slower than plain decode; `AIRTIER_MTP_CPU=1` skips draft VRAM warmup and keeps ~143 target experts pinned (vs ~91). `--speculative ngram` wins big on repetitive input (~+50-60%, ~100% accept). `qwen4exp` forward is implemented (`qwen4exp.*` GGUF metadata; HC/PLE/GDN/QSA/MoE); token 0 uploads the ~2.01 GiB trunk, then hot experts are pinned in spare VRAM if `remaining_vram >= expert_bytes + 256 MiB`. `Qwen4Exp` plan/cached-state and `qwen35` have their own profiling flags.
- Qwen4 fused CUDA layers (single D2H sync each, reusable pinned staging in `ensure_stream_and_pinned`): `airtier_cuda_qwen4_recurrent_layer_dev` (HC mix -> GDN step -> hc_combine -> HC-ffn -> router), `airtier_cuda_qwen4_full_attn_layer_dev` (HC mix -> QKV/indexer-k -> per-head RMSNorm+partial NeoX RoPE -> GPU decode attn with sigmoid gate -> O proj -> hc_combine -> HC-ffn -> router; gated to `pos < indexer_top_k` so the KV history is contiguous; pooled-indexer/long-pos falls back to CPU legacy), `airtier_cuda_qwen4_final_logits_dev` (final HC head mix + LM head). `hc_attn_down_inject`/`hc_ffn_down_inject` are combined `[lr+n_hc, hc_dim]` weights required by the fused path. Legacy CPU paths remain the fallback and the parity reference.

### Dead ends — do not retry
Packed IQ1S table; 4-row AVX2 IQ2_XXS (register spill); Q8_0 dp4a batch kernel (fails 0.5% parity tolerance); dynamic PCIe GPU spillover; Rayon <16 threads; `r4_t`→`wpr_t` for NB≥5; `PrefetchVirtualMemory` on RAM-resident models; `Q8_1 dp4a` on Q4_K/Q5_K/Q6_K (CPU AVX2 and the CUDA `AIRTIER_CUDA_DP4A` experiment - no speedup, removed; Q2_0 dp4a kernels stay); `experts`-only VRAM policy; per-expert fused single-barrier CPU MoE (leaves 6–8 of 16 SMT threads idle, +32% slower); round-robin layer-balanced VRAM pinning (cuts hit rate 21.2%→12.4%); duplicate RAM expert pool for models that fit in RAM.

### CUDA kernel pitfalls
- `warp_reduce_sum`/`warp_reduce_max` use `__shfl_down_sync`, so only lane 0 holds the total. Broadcast with `__shfl_sync(0xffffffff, v, 0)` before any lane other than 0 consumes the result (bug class fixed in `k_qwen4_qk_norm_rope`: every lane wrote with its own partial `inv`).
- Vectorized (uint32/float2) loads need explicit alignment checks on the row base; odd strides (odd cols) break 4-byte row alignment. BF16 matvec (`k_matvec_bf16_wpr`) falls back to scalar uint16 loads unless `cols` is even and the row is 4-byte aligned.
- A single bad kernel launch (e.g. misaligned address) poisons the CUDA context: every later call returns an error and the whole engine silently falls back to CPU (~3 tok/s, `pin=0`). Symptom: one `failed (rc=...)` line then all-CPU timings. Fix the kernel, don't touch the fallback logic.

### Knobs / profiling
`AIRTIER_PROFILE_NEMO=1` (NemoChonk gdp/moe ms), `AIRTIER_PROFILE_Q4=1` (Qwen4Exp PLE/HC/GDN/QSA/MoE/LM ms), `AIRTIER_Q35_PROF`, `AIRTIER_TELEMETRY=1` (`gpu_busy%`/`cpu_busy%`/`ms/tok` + phase ms; wire `gpu_trunk` is real GPU trunk only), `AIRTIER_BATCH_MAX=1..16` (default 8; 16 gives best prefill), `AIRTIER_PREFETCH=1` (**OFF** by default; gated off for RAM-resident models, only for NVMe-overflow), `AIRTIER_RAM_TIER=1|0` (force enable/disable heap RAM expert pool), `AIRTIER_MTP_CPU=1`, `AIRTIER_Q4_PIN=0` (disable hot-expert VRAM pinning), `AIRTIER_EXPERT_PIN_THRESHOLD` / `AIRTIER_EXPERT_SWAP_MARGIN` (NemoChonk pin/swap; swap margin default 2), `AIRTIER_SSD_SLOTS` / `AIRTIER_SSD_UNBUFFERED`, `AIRTIER_VRAM_MB`, `RAYON_NUM_THREADS=16` (SMT fastest on Ryzen 7 5800H). Heat cache auto-loads/saves at `%USERPROFILE%\.airtier\cache\<model>_<hash>.experts`; pinned-expert counts vary between runs and greedy output can diverge (not a correctness bug). PowerShell: use `;` before `$env:VAR=...`; single-quote regexes; `inspect <PATH>` is positional; `--dump-tensors` is a substring filter.

## Python (`airllm`)

- `air_llm/setup.py` is the authoritative dependency spec. Root `requirements.txt` is legacy Anima-training pins and conflicts with `setup.py`; don't infer current AirLLM deps from it.
- Importing from repo root can silently load a globally installed `airllm` instead of local `air_llm/airllm/`. Use `PYTHONPATH=air_llm` (PowerShell: `$env:PYTHONPATH="$PWD\air_llm"`) or install with `pip install -e air_llm`.
- Tests use `unittest` (no pytest config). Quick CPU smoke test from repo root:
  ```bash
  PYTHONPATH=air_llm python -m unittest air_llm.tests.test_default_device air_llm.tests.test_lora_data air_llm.tests.test_streamed_lora air_llm.tests.test_check_space
  ```
  CI (`.github/workflows/ci.yml`) runs a broader CPU subset with `PYTHONPATH=air_llm`; see the workflow for the full module list. Excluded from CI: `test_compression.py` hardcodes `.cuda()`, `test_streaming_gpu.py` is a standalone GPU benchmark requiring a model, and `test_automodel.py` has stale expected class mappings — do not add these to CI runs.
- Training examples are `air_llm/examples/train_qwen38_lora.py` / `train_qwen38_flash_next_lora.py` (they add `air_llm/` to `sys.path` themselves). Top-level `training/`, `rlhf/`, and `anima_100k/` are older upstream experiments, not the current streaming-LoRA path.
- Model dispatch lives in `air_llm/airllm/auto_model.py`; most families use `AirLLMBaseModel` streaming, while architecture-specific subclasses override splitting/forwarding. Layer splitting is in `utils.py::split_and_save_layers` (writes layer shards next to the checkpoint or under `layer_shards_saving_path`; requires large free disk unless `delete_original=True`).

## Release

- `.github/workflows/ci.yml` runs CPU-only CI for both Rust (`cargo test --workspace --locked`, with advisory `fmt`/`clippy`) and Python (unit test subset). `.github/workflows/release.yml` handles PyPI publishing: a GitHub Release tag must equal `version=` in `air_llm/setup.py` (leading `v` stripped) or the build fails.
- The workflow copies root `README.md` to `air_llm/README.md` at build time; that file is gitignored/generated, so edit the root README instead.
