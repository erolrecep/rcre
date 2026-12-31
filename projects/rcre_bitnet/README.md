# RCRE `rcre-bitnet` — Native 1.58-bit Ternary LLM Engine

A zero-dependency **ISO C23** native **BitNet b1.58** inference and QAT training engine built on RCRE's dynamic HAL (`I2_S` SIMD dot-products + multiply-free `TL1` 16-row tiled LUT kernels), `RCRE_Arena` linear scratchpad, and `RCRE_ThreadPool`.

## Highlights

- **Exact 1.58-bit Ternary Math (`W1.58A8`)**: Ternary weights `{-1, 0, +1}` paired with per-token dynamic `int8` absmax activation quantization, **SubLN** (`attn_sub_norm`, `ffn_sub_norm`), and **Squared-ReLU GLU** (`ReLU(gate)^2 * up`).
- **Dual Zero-Dependency SIMD Backends**:
  - **`I2_S`**: 4-way interleaved 128-weight blocks (2.0 bpw + 1 trailing float scale) dispatched via ARM NEON `vdotq_s32` (`SDOT`) / x86 AVX2 `_mm256_maddubs_epi16`.
  - **`TL1` (Multiply-Free LUT)**: 16-row tiled nibble-packed pairs (`idx = (w0+1)*3 + (w1+1)`) using ARM NEON `vqtbl1q_u8` / x86 AVX2 `_mm_shuffle_epi8` / WASM `i8x16.swizzle` — **0 integer multiplications** in the inner loop and **bit-exact parity** with `I2_S`.
- **Dual Weight Loaders**:
  - Hugging Face SafeTensors directory (`config.json` + `model.safetensors`, unpacking 4-row `uint8` ternary weights directly into `TL1`).
  - GGUF v2/v3 (`I2_S` type 36, `TQ1_0` type 34, `TQ2_0` type 35) with automatic load-time `I2_S -> TL1` repacking.
- **Native STE QAT Trainer**: Straight-Through Estimator `BitLinear` training step (`rcre_bitnet_qat_step_f32`) for training tiny 1.58-bit models directly in pure C23.
- **Zero Heap Allocations in Decode**: Per-token `int8` activations and `TL1` lookup tables live in a pre-allocated `RCRE_Arena` rewound in `O(1)` per projection.

## Quick Start

From `apps/rcre/`:

```bash
# Build & run synthetic parity + GGUF + decode demo
make project_bitnet_demo

# Run demo + native STE QAT training smoke test
make project_bitnet_test

# Run 30-layer BitNet-b1.58-2B-4T projection benchmark
make project_bitnet_bench

# Run ASan + UBSan verification
make project_bitnet_san
```

Running against a local `microsoft/bitnet-b1.58-2B-4T` directory or GGUF file:

```bash
cd projects/rcre_bitnet
./rcre-bitnet --model-dir models/bitnet-b1.58-2B-4T --gpu --prompt "The capital of France is" --max-tokens 20 --verify-logits
./rcre-bitnet --model-dir models/bitnet-b1.58-2B-4T --cpu --prompt "The capital of France is" --max-tokens 20 --verify-logits
./rcre-bitnet --model-dir models/bitnet-b1.58-2B-4T --gpu --chat --prompt "Explain what 1.58-bit quantization is in two sentences." --max-tokens 64
./rcre-bitnet --model-dir models/bitnet-b1.58-2B-4T --bench-e2e
./rcre-bitnet --model-dir models/bitnet-b1.58-2B-4T --cli
./rcre-bitnet --gguf /path/to/model-i2_s.gguf --prompt "Hello BitNet" --max-tokens 32
```

## Head-to-Head End-to-End Benchmark (`microsoft/bitnet-b1.58-2B-4T`, Apple M5 Max)

Both backends run pure zero-dependency code (`F16` KV-cache, `Q8_0` tied `lm_head`, `BF16` embeddings, NeoX RoPE, Llama-3 128K BPE tokenizer) and produce **identical greedy completions** (`#1 id=12366 " Paris"`):

| Metric | CPU (`TL1` + `Q8_0` SDOT + `F16` KV) | Apple Metal GPU (Single-CB `I2` + `BM=4` + `F16` KV) | Speedup |
| :--- | :---: | :---: | :---: |
| **Model Load Time** | `918.2 ms` | **`877.7 ms`** | `1.05×` |
| **Ternary Body (2 bpw)** | `496.9 MB` | `496.9 MB` | — |
| **Q8_0 Tied LM Head** | `332.7 MB` | `332.7 MB` | — |
| **BF16 Embeddings** | `626.2 MB` | `626.2 MB` | — |
| **F16 KV-Cache (4096 ctx)** | `300.0 MB` | `300.0 MB` | — |
| **Prefill (64 tok)** | `114.3 tok/s` (`560.0 ms`) | **`588.0 tok/s` (`108.8 ms`)** | **`5.14×`** |
| **Decode (short ctx 6–25)** | `51.6 tok/s` | **`205.4 tok/s`** (`4.87 ms/tok`) | **`3.98×`** |
| **Decode (62-tok chat)** | `48.3 tok/s` | **`167.1 tok/s`** | **`3.46×`** |
| **Decode (ctx 64–191)** | `45.4 tok/s` (`22.05 ms/tok`) | **`132.8 tok/s`** (`7.53 ms/tok`) | **`2.93×`** |

- **Parity (`"The capital of France is"`):** CPU `#1 id=12366 " Paris" (18.5811)` vs GPU `#1 id=12366 " Paris" (18.5050)`, `max |logit diff| = 0.5001`, 5/5 identical Top-5 token set, word-for-word identical output: `"The capital of France is Paris. Paris is a city that is known for its rich history, culture, and architecture. It"`.
- **Upstream comparison:** Run `./bench_vs_upstream.sh` on any host with `cmake` installed.

## Measured Micro-Benchmarks (Apple M5 Max)

Recorded via `make bench_bitnet` (Clang, `-std=c2x -O3 -ffp-contract=off`, ARM NEON 128-bit, 6 P-core threadpool, tuned MT threshold keeping `K/V` single-threaded):

| Projection Shape | Per Layer | F32 HAL | I2_S Scalar | I2_S 1T (SDOT) | I2_S MT (6T) | TL1 1T (LUT) | TL1 MT (6T) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q / O (2560×2560)` | ×2 | 0.489 ms | 1.603 ms | 0.136 ms | 0.100 ms | 0.092 ms | **0.055 ms** |
| `K / V (640×2560)` | ×2 | 0.084 ms | 0.364 ms | 0.034 ms | 0.048 ms | **0.026 ms** | **0.026 ms** |
| `Gate / Up (6912×2560)` | ×2 | 1.394 ms | 4.007 ms | 0.366 ms | 0.221 ms | 0.233 ms | **0.080 ms** |
| `Down (2560×6912)` | ×1 | 1.164 ms | 4.030 ms | 0.366 ms | 0.138 ms | 0.245 ms | **0.098 ms** |
| **30-Layer Total** | — | **152.98 ms** | **479.33 ms** | **43.17 ms** | **26.33 ms** | **28.39 ms** | **12.59 ms** |
| **Est. Proj. Throughput** | — | **6.5 tok/s** | **2.1 tok/s** | **23.2 tok/s** | **38.0 tok/s** | **35.2 tok/s** | **79.4 tok/s** |

- **TL1-MT vs F32 HAL:** `12.15×` speedup
- **TL1-MT vs I2_S Scalar:** `38.06×` speedup
- **TL1-1T vs I2_S-1T:** `1.52×` speedup
- **TL1-MT vs I2_S-MT:** `2.09×` speedup
