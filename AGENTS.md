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
- CUDA build uses `crates/airtier-backend/build.rs`, which invokes `nvcc` + `cudart` directly (not cudarc). Default arch is `sm_86`; override with `AIRTIER_CUDA_ARCH`. On Windows it locates `vcvars64.bat` via `AIRTIER_VCVARS64`, `vswhere`, or common Visual Studio install paths; `build.rs` tracks `cuda/kernels.cu`, `cuda/iq_tables.cuh`, `build.rs`, and the build env vars. Kernel edits in `cuda/kernels.cu` require matching `extern "C"` declarations in `src/cuda.rs`.
- `CudaBackend` uploads weights to persistent VRAM once (keyed by host slice pointer) up to a fixed budget and silently falls back to CPU when over budget, unsupported, or unavailable. CLI `run`/`serve` hardcode a 3 GiB CUDA budget.
- Crate roles: `core` (types/planner), `format` (mmap GGUF/multipart + safetensors), `profile` (hardware probe/placement), `tier` (SLRU expert cache, double-buffer placement), `kv` (paged contiguous-slab prefix KV cache), `backend` (quant kernels CPU AVX2/FMA + CUDA), `engine` (forward pass, tokenizer, speculative, NemoChonk/Qwen35 engines, Qwen4Exp config), `server` (axum OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`, ATEM/ChatML/MistralV15 chat formats), `cli`.
- `GgmlType` in `airtier-format` recognizes more layouts than `ComputeBackend::matvec` computes. Adding a quantization type requires at least format layout + CPU dispatch/tests; CUDA needs a kernel + FFI wiring. Embedding/norm loading supports an even smaller subset (F32/F16/Q8_0/Q4K/Q6K).
- `airtier probe` writes `%USERPROFILE%\.airtier\profile.json` (or `$HOME/.airtier/profile.json`); `plan` loads it if present, otherwise probes live.
- `bench-moe` and `bench-ctx` are model-specific benchmark harnesses (NemoChonk-95B-A7B) with hardcoded tensor/routing assumptions; no GGUF fixtures are included.

## Performance work (`airtier` / NemoChonk-95B)

Full handoff: `C:\Users\alojy\.gemini\antigravity\brain\baeafbfc-eae2-4540-9fc1-2dfe3b185a5e\handoff.md`. Goal: **15–20+ tok/s** real decode (CUDA trunk + CPU MoE, KV cache in System RAM). Current: **12.65 tok/s** (64-tok standard), **12.68 tok/s** (64-tok `--speculative ngram`, 85.7% accept), **12.57 tok/s** (128-tok), **8.1 tok/s** 19-tok prefill (`AIRTIER_BATCH_MAX=16`), 144–145 pinned experts, CPU-only fallback 2.21 tok/s. (`docs/airtier_benchmarks.md` is stale — still shows ~8.90 tok/s / 174 hot experts.)

### Gates before any perf commit
- Rust: `cargo test --workspace`
- CUDA / `src/cuda.rs`: `cargo test --release -p airtier-backend --features cuda --test cuda_parity` (all 20 pass, 1 ignored; includes `gdp_sync_tests` + `gdp_batch_parity`)
- IQ AVX2: `cargo test --release -p airtier-backend --lib iq_quants` + `moe_bw_bench bench_all_iq_formats_dram -- --ignored --nocapture`
- Sanity: `airtier run <gguf> --prompt "The capital of France is" --max-tokens 16 --backend cuda` (coherent; always prefer CUDA+CPU).

### Bottlenecks (12.65 tok/s → target 66.7 ms/tok)
GPU serial trunk ~32 ms/tok (`gpu_trunk`, `gpu_busy` ~59–62%); CPU MoE experts ~32 ms/tok (`cpu_busy` ~40–42%); `gpu_moe` ~15 ms/tok. Warm `forward_tokens_batch`: `nb=8` is now **436–441 ms** (`54.5–55.2 ms/tok`, `gdp=71 ms`, `moe=298–307 ms`), `nb=3` is **182 ms** (`60.7 ms/tok`, `gdp=33 ms`, `moe=126 ms`). MTP speculative verify (`--mtp`, `5.59–6.64 tok/s`) is held back by `Q8_0` draft weights evicting routed experts (145→91 pinned) and `save_states=true` falling back to host CPU GDP. `qwen4exp` parses config only; forward pass unimplemented (needs reference impl — don't guess equations).

### Dead ends — do not retry
Packed IQ1S table; 4-row AVX2 IQ2_XXS (register spill); dynamic PCIe GPU spillover; Rayon <16 threads; `r4_t`→`wpr_t` for NB≥5; `PrefetchVirtualMemory` on RAM-resident models; `Q8_1 dp4a` on Q4_K/Q5_K/Q6_K; `experts`-only VRAM policy; per-expert fused single-barrier CPU MoE (leaves 6–8 of 16 SMT threads idle, +32% slower); round-robin layer-balanced VRAM pinning (cuts hit rate 21.2%→12.4%).

### Knobs / profiling
`AIRTIER_PROFILE_NEMO=1` (gdp/moe/nemo-batch ms), `AIRTIER_TELEMETRY=1` (`gpu_busy%`/`cpu_busy%`/`ms/tok`), `AIRTIER_BATCH_MAX=1..16` (default 8; 16 gives best 19-tok prefill), `AIRTIER_PREFETCH=1` (**OFF** for RAM-resident models, now gated in both `moe_forward` and `moe_forward_batch`), `RAYON_NUM_THREADS=16` (SMT fastest on Ryzen 7 5800H). PowerShell: use `;` before `$env:VAR=...`; single-quote regexes; `inspect <PATH>` is positional; `--dump-tensors` is a substring filter.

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
