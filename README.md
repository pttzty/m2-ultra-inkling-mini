# m2-ultra-inkling-mini

A standalone, zero-framework **C++20 / Objective-C++ / Metal** inference engine engineered specifically for **`thinkingmachines/Inkling-2-Mini`** on Apple Silicon (tuned and benchmarked on an Apple M2 Ultra 60-core GPU, 64 GB unified memory, 800 GB/s memory bandwidth).

The engine executes the full 48-visit looped MoE architecture (24 physical layers: NVFP4 layers 0–19, MXFP8 layers 20–23, BF16 attention/unembed, MessageGate loop controllers, dynamic short convolutions, hybrid SWA + global attention) natively in Metal with **zero Python in the decode loop**, **~24 GB GPU footprint (0 swap)**, **native DFlash 2 & DSpark speculative decoding**, **exact Leviathan stochastic rejection sampling**, and a **0-ULP Hybrid Prefix Cache**.

---

## Performance Highlights (Apple M2 Ultra 60-Core, 64 GB)

All numbers below are from verified runs passing all 5 immutable numerical correctness gates (`eval/verify_and_bench.py`, native NVFP4/MXFP8/BF16 precision, **0 engine swapouts**, `GPU = 24.1–24.8 GB`, `RSS = 21.7 GB`).

### Greedy Decoding & Prefill (`benchmarks/v10_attn128b.json`)

| Scenario | `mlx-lm` Baseline (no MTP) | Online `oMLX` (Q4e + MTP) | **`m2-ultra-inkling-mini`** (no MTP) | **`m2-ultra-inkling-mini`** (DFlash 2) | Speedup vs `mlx-lm` |
|---|---:|---:|---:|---:|---:|
| **S1 (512 tok prompt)** — Decode | `23.70 tok/s` | `59.2 tok/s` | `68.80 tok/s` | **`142.37 tok/s`** (`acc=3.74`) | **6.01×** |
| **S1 (512 tok prompt)** — Prefill | — | — | **`1,239.7 tok/s`** (`413 ms`) | `1,237.3 tok/s` | — |
| **S2 (2K tok prompt)** — Decode | `23.53 tok/s` | `59.2 tok/s` | `68.68 tok/s` | **`146.15 tok/s`** (`acc=3.90`) | **6.21×** |
| **S2 (2K tok prompt)** — Prefill | — | `832.1 tok/s` | **`1,451.0 tok/s`** (`1,411 ms`) | `1,440.3 tok/s` (+74% vs `oMLX`) | — |
| **S3 (32K+2K Agentic Prefix)** — TTFT | `3,971 ms` | — | **`1,959.6 ms`** (`1,045.1 tok/s`) | `1,974.5 ms` (`1,037.2 tok/s`) | **2.03× faster TTFT** |
| **S3 (32K+2K Agentic Prefix)** — Decode | `21.79 tok/s` | — | `60.32 tok/s` | **`94.55 tok/s`** (`acc=2.43`) | **4.34×** |
| **S4 (32K Cold Prefill)** — PP / TTFT | `437.5 tok/s` / `74.9 s` (swapped) | — | **`1,219.7 tok/s` / `26.86 s`** (0 swap) | — | **2.79×** |

### Stochastic Sampling (`temp=0.7, top_p=0.95`, DFlash 2 + Lossless Leviathan Verification)

Measured across 3 seeds (`42, 123, 2026`) via `scripts/bench_sampling.py` (`benchmarks/v10_sampling_t07_p095.json`):

| Workload | No MTP (median) | **DFlash 2 (median / mean / peak)** | Mean Accepted Tokens |
|---|---:|---:|---:|
| **Code (`mtp_code`, 256 tok)** | `70.87 tok/s` | **`169.53` / `171.14` / `187.82 tok/s`** | `5.01` |
| **S1 (512 tok)** | `69.51 tok/s` | **`131.34` / `133.29` / `144.12 tok/s`** | `3.76` |
| **S2 (2K tok)** | `68.11 tok/s` | **`117.88` / `125.28` / `146.46 tok/s`** | `3.53` |
| **S3 (32K+2K Prefix)** | `60.04 tok/s` | **`106.95` / `107.98` / `120.41 tok/s`** | `3.41` |

---

## Key Architectural Optimizations

1. **Zero-Framework Metal Runtime & Residency Management (`src/engine.mm`)**
   - Direct `mmap` safetensors loading (`src/safetensors.hpp`) with load-time lossless bit/tile repacking (~2 s cold load).
   - `MTLResidencySet` buffer residency + `commandBufferWithUnretainedReferences` + early-commit Prelude CB pipelining eliminate per-step ARC and host-GPU bubbles.
   - Dual-metallib compilation (`MTLMathModeSafe` for prefill/reference-critical reductions, `MTLMathModeFast` for decode-only kernels).
2. **Apple8 Bandwidth-Optimal Decode & Multi-Token Verification (`src/kernels/core.metal`, `src/kernels/batch_mtp.metal`)**
   - Lossless load-time NVFP4 nibble packing and MXFP8 byte packing with zero-LUT FP16-subnormal bit-shift decoders.
   - 8-row cache-line tiled expert weights with **4-Queue LPT Indirect-Dispatch MoE** (`q4 → q3 → q2 → q1`) running on `MTLDispatchTypeConcurrent` encoders.
   - 128-bit `bf8` dense GEMVs (`attn_proj` ~800 GB/s, `lm_head` ~735 GB/s), 288-thread register-resident loop controller/norm megakernels, and 0-ULP branchless far-key decode FlashAttention.
3. **Zero-Extra-VRAM Prefill Megakernels (`src/kernels/prefill_moe.metal`, `src/kernels/core.metal`)**
   - `prefill_chunk = 2048` with trimmed-3 NVFP4/MXFP8 MoE Grouped GEMM, fused QKV/O-proj `simdgroup` kernels, GQA-3 shared-KV prefill FlashAttention, and unrolled 128-bit `uint4` K/V loads + longest-block-first dispatch on 32K global attention (`-30.5 ms` @ 32K, 0-ULP exact, 0 B extra VRAM).
4. **Native Metal Speculative Decoding (`src/kernels/dflash2.metal`, `src/kernels/dspark.metal`)**
   - Auto-detects **DFlash 2** (`<model_dir>-DFlash2/model.safetensors`, default) with fallback to built-in **DSpark** (`mtp.safetensors`).
   - Implements both greedy exact verification (100% bit-identical to autoregressive decoding) and exact **Leviathan speculative rejection sampling** (`temperature`, `top_p`).
5. **0-ULP Hybrid Prefix Cache**
   - Snapshots global KV caches, sliding-window ring buffers, dynamic short-conv states, and drafter KV states for instant multi-turn and agentic prompt reuse.

---

## Repository Layout

```text
├── Makefile                     # Builds build/libinkling_metal.dylib
├── requirements.txt             # Minimal Python dependencies
├── src/
│   ├── c_api.h                  # C ABI (zero-Python decode/speculative loop)
│   ├── safetensors.hpp          # Zero-copy mmap safetensors loader
│   ├── engine.mm                # Objective-C++ / Metal runtime & scheduler
│   └── kernels/
│       ├── core.metal           # Attention, RMSNorm, MessageGate, RoPE, LM head
│       ├── prefill_moe.metal    # Prefill MoE Grouped GEMM & dense GEMM megakernels
│       ├── batch_mtp.metal      # Multi-token verification & 4-queue LPT MoE
│       ├── dspark.metal         # Native Metal DSpark 3-layer MTP drafter
│       └── dflash2.metal        # Native Metal DFlash 2 block-diffusion drafter
├── engines/
│   ├── base.py                  # Common engine interface
│   ├── metal_engine.py          # Thin ctypes wrapper around libinkling_metal.dylib
│   └── mlx_baseline.py          # Reference mlx-lm wrapper
├── apps/
│   ├── cli.py                   # Streaming interactive & single-shot CLI
│   └── server.py                # OpenAI-compatible HTTP/SSE server
├── eval/
│   ├── CHECKSUM.txt             # SHA-256 lock for immutable 5-gate evaluator
│   ├── build_golden.py          # Golden reference generator (mlx-lm)
│   ├── verify_and_bench.py      # 5-gate correctness & S1–S4 benchmark harness
│   ├── prompts.json             # Locked evaluation prompts
│   └── golden/                  # Locked golden metadata JSONs
├── scripts/
│   └── bench_sampling.py        # Stochastic sampling benchmark (temp=0.7, top_p=0.95)
├── benchmarks/                  # Verified milestone benchmark JSONs (v0 → v10)
└── docs/
    ├── EXPERIMENTS.md           # Full optimization lab log (v0 → v10)
    └── v6_report.html           # Historical v6 interactive milestone report
```

---

## Quick Start

### 1. Prerequisites
- Apple Silicon Mac with macOS & Xcode Command Line Tools (`clang++`, Metal framework).
- Recommended: 64 GB unified memory (engine uses ~24.1–24.8 GB GPU memory at 32K context).
- Python 3.11+.

### 2. Build the Native Metal Library
```bash
make -j8
```
This builds `build/libinkling_metal.dylib` with zero external C++ dependencies.

### 3. Install Python Dependencies & Download Weights
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Main model (~20.2 GB, includes built-in DSpark mtp.safetensors)
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini

# Optional (recommended): DFlash 2 drafter (~1.0 GB) — auto-detected at <model_dir>-DFlash2
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2
```

### 4. Run the Interactive CLI
```bash
# Single-shot prompt
python apps/cli.py --prompt "Write a lock-free ring buffer in C++20." --max-tokens 512

# Interactive multi-turn chat (automatic Hybrid Prefix Cache reuse)
python apps/cli.py --effort low
```

### 5. Run the OpenAI-Compatible HTTP Server
```bash
python apps/server.py --host 127.0.0.1 --port 8080 --effort none
```
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain speculative decoding in 3 bullet points."}],
    "max_tokens": 256,
    "stream": false
  }'
```

---

## Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INKLING_DRAFTER` | auto (`dflash2` if present, else `dspark`) | Force `dflash2` or `dspark` drafter |
| `INKLING_DFLASH2_DIR` | `<model_dir>-DFlash2` | Custom path to DFlash 2 safetensors directory |
| `INKLING_MTP_K` | `7` (adaptive) | Override maximum speculative draft length |
| `INKLING_PF_CHUNK` | `2048` | Prefill chunk size (up to `2048`) |
| `INKLING_SHADER_DIR` | `src/kernels` | Custom directory containing `.metal` shader files |

---

## Verification & Benchmarking

The `eval/` suite is SHA-256 locked (`eval/CHECKSUM.txt`) across 5 correctness gates:
- **Gate 1**: Single-step hidden state & logit parity across looped visits (`cos ≥ 0.9999`).
- **Gate 2**: End-to-end greedy generation parity across 5 diverse prompts (code, math, JSON, reasoning, multilingual).
- **Gate 3**: Long-context parity (1K–32K) + 100% Needle-in-a-Haystack retrieval (`kl ≤ 1e-3`).
- **Gate 4**: 100% bit-exact greedy speculative decoding parity (`first_diff == -1`).
- **Gate 5**: 16K+2K and 32K+2K Hybrid Prefix Cache exactness (`vs_self kl == 0.0`).

Binary golden reference arrays (`eval/golden/*.npz`) are excluded from Git to keep the repository lightweight. To regenerate them locally (requires `mlx-lm` with Inkling-2-Mini support) and run the full suite:

```bash
# 1. Generate local golden reference .npz files (one-time)
python eval/build_golden.py --model-dir ./models/Inkling-2-Mini

# 2. Verify all 5 immutable gates + S1-S4 greedy benchmarks
python eval/verify_and_bench.py \
  --engine engines/metal_engine.py \
  --gates 1,2,3,4,5 \
  --bench S1,S2,S3,S4 \
  --require-mtp

# 3. Run stochastic sampling benchmark (temp=0.7, top_p=0.95)
python scripts/bench_sampling.py --temp 0.7 --top-p 0.95
```

For the complete engineering progression from `v0-baseline` (23.7 tok/s) through `v10-attn128b` (146–187 tok/s decode, 1,451 tok/s prefill), including negative Apple8 microarchitecture findings, see [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## License

MIT License — see [`LICENSE`](LICENSE).
