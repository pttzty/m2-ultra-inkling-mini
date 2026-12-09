<div align="center">

# m2-ultra-inkling-mini

**Standalone C++20 / Objective-C++ / Metal inference engine for `thinkingmachines/Inkling-2-Mini` on Apple Silicon**

[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-M2_Ultra_60--Core-000000?logo=apple&logoColor=white)](#performance)
[![Metal](https://img.shields.io/badge/Backend-Native_Metal_%2F_C%2B%2B20-38bdf8)](#architecture-highlights)
[![Gates](https://img.shields.io/badge/Verification-5%2F5_Immutable_Gates_PASS-10b981)](#verification--details)
[![Memory](https://img.shields.io/badge/Memory-24.1_GB_GPU_%C2%B7_0_Swap-a78bfa)](#performance)
[![License: MIT](https://img.shields.io/badge/License-MIT-fb923c)](LICENSE)

[**📊 Interactive Progress Dashboard (`v0 → v10`)**](https://pttzty.github.io/m2-ultra-inkling-mini/progress.html) &nbsp;·&nbsp;
[**🎬 37s Real-Time Speed Showdown**](https://pttzty.github.io/m2-ultra-inkling-mini/demo.html) &nbsp;·&nbsp;
[**📓 Optimization Log**](docs/EXPERIMENTS.md)

</div>

---

## Real-Time 3-Way Speed Showdown (37.4s · 1× Playback)

[![Watch 37s Real-Time 3-Way Speed Showdown](docs/assets/comparison_poster.png)](https://pttzty.github.io/m2-ultra-inkling-mini/demo.html)

> **Click image to play the 37.4s 1080p60 real-time (1×) comparison** ([Web Player](https://pttzty.github.io/m2-ultra-inkling-mini/demo.html) · [Direct MP4](docs/assets/inkling_3way_comparison.mp4)) — identical native weights (`NVFP4 + MXFP8 + BF16`), `BS = 1`, greedy `temp = 0`, 0 swap:
>
> | Engine | Decode Speed | Total Elapsed | TTFT | Relative |
> |---|---:|---:|---:|---:|
> | Official MLX (`mlx-lm` PR #2086, no MTP) | `25.0 tok/s` | `33.08 s` | `192 ms` | `1.00×` |
> | oMLX v0.8.6 (+DSpark MTP) | `79.8 tok/s` | `11.03 s` | `189 ms` | `3.20×` |
> | **Custom Metal Kernel (+DFlash 2)** | **`177.7 tok/s`** | **`4.96 s`** | **`141 ms`** | **`7.12×`** (`2.23×` vs oMLX) |

---

## Performance

Measured on **Apple M2 Ultra (60-core GPU, 800 GB/s, 64 GB unified memory)** at **BS = 1** with native target precision (**5/5 immutable gates PASS**, `GPU = 24.1–24.8 GB`, `RSS = 21.7 GB`, **0 engine swapout**). Full progression charts in the [**Interactive Progress Dashboard**](https://pttzty.github.io/m2-ultra-inkling-mini/progress.html).

### Greedy Benchmarks (`S1–S4` · [`benchmarks/v10_attn128b.json`](benchmarks/v10_attn128b.json))

| Scenario | Metric | `mlx-lm` | `oMLX` (Q4e+MTP) | Ours (No MTP) | **Ours (+DFlash 2)** | vs `mlx-lm` |
|---|---|---:|---:|---:|---:|---:|
| **S1** (`512 → 256`) | Decode / Prefill | `23.7` / `623.8` | `59.2` / — | `68.8` / **`1,239.7`** | **`142.4`** / `1,237.3 tok/s` | **6.01×** TG · **1.99×** PP |
| **S2** (`2K → 512`) | Decode / Prefill | `23.5` / `692.0` | `59.2` / `832.1` | `68.7` / **`1,451.0`** | **`146.2`** / `1,440.3 tok/s` | **6.21×** TG · **+74%** PP vs oMLX |
| **S3** (`32K+2K` Prefix) | Decode / TTFT | `21.8` / `3.97 s` | — | `60.3` / **`1.96 s`** | **`94.6 tok/s`** / `1.97 s` | **4.34×** TG · **2.03×** TTFT |
| **S4** (`32K` Cold) | Prefill / TTFT | `437.5` / `74.9 s` *(swap)* | — | **`1,219.7`** / **`26.86 s`** | *(0 swap)* | **2.79×** PP (`-48.0 s`) |

### Stochastic Sampling (`temp = 0.7, top_p = 0.95` · [`benchmarks/v10_sampling_t07_p095.json`](benchmarks/v10_sampling_t07_p095.json))

100% lossless **Leviathan speculative rejection sampling** across 3 seeds (`42, 123, 2026`):

| Workload | No MTP (median) | **DFlash 2 (median)** | Mean / Peak | Mean Accepted |
|---|---:|---:|---:|---:|
| **Code (`mtp_code`)** | `70.9 tok/s` | **`169.5 tok/s`** | `171.1` / **`187.8 tok/s`** | `5.01` |
| **S1 (`512`)** | `69.5 tok/s` | **`131.3 tok/s`** | `133.3` / `144.1 tok/s` | `3.76` |
| **S2 (`2K`)** | `68.1 tok/s` | **`117.9 tok/s`** | `125.3` / `146.5 tok/s` | `3.53` |
| **S3 (`32K+2K` Prefix)** | `60.0 tok/s` | **`107.0 tok/s`** | `108.0` / `120.4 tok/s` | `3.41` |

---

## Architecture Highlights

- **Zero-Python Decode Runtime** (`src/engine.mm`, `src/safetensors.hpp`): Direct `mmap` loading (~2 s), `MTLResidencySet` pinning, `commandBufferWithUnretainedReferences`, and Prelude early-commit CB pipelining.
- **Apple8 Bandwidth-Optimal Decode** (`src/kernels/core.metal`, `src/kernels/batch_mtp.metal`): Lossless load-time NVFP4/MXFP8 bit-packing with zero-LUT FP16-subnormal decoders, **4-Queue LPT Concurrent Indirect MoE**, 128-bit `bf8` GEMVs (~800 GB/s), and branchless far-key FlashAttention.
- **Zero-Extra-VRAM Prefill Megakernels** (`src/kernels/prefill_moe.metal`): `chunk = 2048`, `trim3` high-occupancy NVFP4/MXFP8 MoE Grouped GEMM (`15.8 TFLOP/s`), fused QKV/O-proj (`17.7 TFLOP/s`), GQA-3 SWA, and 0-ULP unrolled 128-bit `uint4` K/V loads on 32K global attention (`-30.5 ms`).
- **Native Metal Speculative Decoding** (`src/kernels/dflash2.metal`, `src/kernels/dspark.metal`): Auto-detects **DFlash 2** (`<model_dir>-DFlash2`) with fallback to built-in **DSpark** (`mtp.safetensors`); bit-exact greedy (`first_diff = -1`) and exact Leviathan stochastic verification.
- **0-ULP Hybrid Prefix Cache**: Snapshots global KV, SWA ring buffers, dynamic short-conv states, and drafter caches (`vs_self kl = 0.0` at 32K+2K).

---

## Quick Start

```bash
# 1. Build libinkling_metal.dylib (zero C++ dependencies)
make -j8

# 2. Install Python deps & download weights
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2   --local-dir ./models/Inkling-2-Mini-DFlash2  # optional, recommended

# 3. Interactive CLI (auto Prefix Cache + DFlash 2)
python apps/cli.py --prompt "Write a lock-free ring buffer in C++20." --max-tokens 512

# 4. OpenAI-compatible HTTP/SSE server
python apps/server.py --host 127.0.0.1 --port 8080 --effort none
```

---

## Verification & Details

<details>
<summary><strong>Immutable 5-Gate Evaluation Suite, Runtime Flags &amp; Repository Layout</strong></summary>

### Verification Commands
The `eval/` suite is SHA-256 locked (`eval/CHECKSUM.txt`): single-step parity (Gate 1), 5-prompt greedy parity (Gate 2), 1K–32K parity + 100% NIAH (Gate 3), 100% bit-exact MTP (Gate 4), and 16K/32K Hybrid Prefix Cache exactness (Gate 5).

```bash
# Generate local binary golden .npz arrays (one-time, requires mlx-lm)
python eval/build_golden.py --model-dir ./models/Inkling-2-Mini

# Run all 5 immutable gates + S1-S4 greedy benchmarks
python eval/verify_and_bench.py --engine engines/metal_engine.py --gates 1,2,3,4,5 --bench S1,S2,S3,S4 --require-mtp

# Run stochastic sampling benchmark (temp=0.7, top_p=0.95)
python scripts/bench_sampling.py --temp 0.7 --top-p 0.95
```

### Runtime Environment Variables
| Variable | Default | Description |
|---|---|---|
| `INKLING_DRAFTER` | auto (`dflash2` → `dspark`) | Force `dflash2` or `dspark` |
| `INKLING_DFLASH2_DIR` | `<model_dir>-DFlash2` | Custom DFlash 2 directory |
| `INKLING_MTP_K` | `7` (adaptive) | Override max speculative draft length |
| `INKLING_PF_CHUNK` | `2048` | Prefill chunk size (max `2048`) |
| `INKLING_SHADER_DIR` | `src/kernels` | Custom Metal shader directory |

### Repository Layout
```text
src/                 C ABI, mmap safetensors loader, Metal runtime (engine.mm)
src/kernels/         core.metal, prefill_moe.metal, batch_mtp.metal, dspark.metal, dflash2.metal
engines/             Python ctypes wrapper (metal_engine.py) & mlx-lm baseline
apps/                Streaming CLI (cli.py) & OpenAI HTTP/SSE server (server.py)
eval/                SHA-256 locked 5-gate correctness & benchmark suite
scripts/             Stochastic sampling benchmark (bench_sampling.py)
benchmarks/          Verified milestone benchmark JSONs (v0 → v10)
docs/                Progress Dashboard (progress.html), 37s Demo (demo.html), Lab Log (EXPERIMENTS.md)
```

</details>

---

**License:** [MIT](LICENSE)
