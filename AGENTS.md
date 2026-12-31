# AGENTS.md

This repo contains **two independent implementations** with no bindings between them:
- **Python AirLLM** (upstream): package source in `air_llm/airllm/`, packaging in `air_llm/setup.py`.
- **Rust `airtier-rs`** (this fork, `origin` = `AJ60/airtier-rs`): Cargo workspace in `crates/`, binary name `airtier`.

## Rust (`airtier`)

```bash
cargo test --workspace                         # 32 CPU-only unit tests, no GGUF/GPU/network needed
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

## Python (`airllm`)

- `air_llm/setup.py` is the authoritative dependency spec. Root `requirements.txt` is legacy Anima-training pins and conflicts with `setup.py`; don't infer current AirLLM deps from it.
- Importing from repo root can silently load a globally installed `airllm` instead of local `air_llm/airllm/`. Use `PYTHONPATH=air_llm` (PowerShell: `$env:PYTHONPATH="$PWD\air_llm"`) or install with `pip install -e air_llm`.
- Tests use `unittest` (no pytest config). Verified CPU subset from repo root:
  ```bash
  PYTHONPATH=air_llm python -m unittest air_llm.tests.test_default_device air_llm.tests.test_lora_data air_llm.tests.test_streamed_lora air_llm.tests.test_check_space
  ```
  Tests are not run in CI. `test_compression.py` hardcodes `.cuda()`, `test_streaming_gpu.py` is a standalone GPU benchmark requiring a model, and `test_automodel.py` has stale expected class mappings.
- Training examples are `air_llm/examples/train_qwen38_lora.py` / `train_qwen38_flash_next_lora.py` (they add `air_llm/` to `sys.path` themselves). Top-level `training/`, `rlhf/`, and `anima_100k/` are older upstream experiments, not the current streaming-LoRA path.
- Model dispatch lives in `air_llm/airllm/auto_model.py`; most families use `AirLLMBaseModel` streaming, while architecture-specific subclasses override splitting/forwarding. Layer splitting is in `utils.py::split_and_save_layers` (writes layer shards next to the checkpoint or under `layer_shards_saving_path`; requires large free disk unless `delete_original=True`).

## Release

- `.github/workflows/ci.yml` runs CPU-only CI for both Rust (`cargo test --workspace --locked`, with advisory `fmt`/`clippy`) and Python (unit test subset). `.github/workflows/release.yml` handles PyPI publishing: a GitHub Release tag must equal `version=` in `air_llm/setup.py` (leading `v` stripped) or the build fails.
- The workflow copies root `README.md` to `air_llm/README.md` at build time; that file is gitignored/generated, so edit the root README instead.
