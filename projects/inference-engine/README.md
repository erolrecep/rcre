# RCRE `inference-engine` (`rcre-infer`)

A zero-dependency **ISO C23 + Apple Metal** native inference engine and Chat Web UI for **`Qwen4-35B-A3B-Q4`** (55B total parameters: 35B sparse MoE + 20B storage-streamed PLE/Engram n-gram table), built on RCRE.

## Architecture Highlights

- **Zero-Copy Multi-Shard SafeTensors (`src/safetensors_loader.c`)**: Maps all 7 `.safetensors` shards (`3,263` tensors) directly into Apple Metal buffers via `newBufferWithBytesNoCopy`.
- **Zero-RAM NVMe Engram Streaming (`F_NOCACHE` `pread()`)**: The 128-shard **20B PLE/Engram** lookup table (**11.5 GB**) stays completely off RAM. Each token reads only ~1.15 KB directly from NVMe (~198 KB for an entire 177-token conversation), cutting physical memory from **30.7 GB → 18.9 GB** with **< 0.3% throughput impact**.
- **Single-CommandBuffer Zero-Sync Forward Pass (`src/qwen4_metal.m`, `src/qwen4_shaders.h`)**: Encodes all 40 layers (4-stream Hyper-Connections, Layer-1 PLE dilated `conv1d`, 30 Gated DeltaNet FP32-state layers, 10 QSA 16:2 GQA layers with partial RoPE `dim=64/256` & sigmoid gate, 256-expert top-8 MoE + shared expert, final HC mixer, and 248,320 LM head) in **one `MTLCommandBuffer`** per step.
- **Native ISO C23 Byte-Level BPE Tokenizer (`src/qwen4_tokenizer.c`)**: Parses Hugging Face `tokenizer.json` (248K vocab + 247K merges) and implements Qwen4's chat template with `reasoning_effort` (`off`, `low`, `high`). Verified **100% token parity** and **5/5 Top-5 next-token logit set parity** against official `affine_vlm`.
- **OpenAI-Compatible SSE HTTP Server & Chat Web UI (`src/server.c`, `web/index.html`)**: Dark glassmorphic Chat UI with live streaming `tok/s` telemetry, collapsible `<think>` reasoning traces, and an integrated **Benchmarks** tab.

## Quick Start

From `apps/rcre/`:

```bash
# Build native C23 + Metal binary
make infer-build

# Launch Chat Web UI + OpenAI SSE API at http://127.0.0.1:8088
make infer-serve

# Run a single CLI prompt
make infer-prompt INFER_PROMPT="Explain Gated DeltaNet in 3 bullets." INFER_EFFORT=off

# Run head-to-head benchmark vs LM Studio / ogroup-64 affine / Ollama
make infer-bench
```

Or run directly from `apps/rcre/projects/inference-engine/`:

```bash
make -j8
./rcre-infer --verify-logits "The capital of France is"
./rcre-infer --bench --max-tokens 128
./rcre-infer --serve 8088
```

## Head-to-Head Benchmark (`Qwen4-35B-A3B-Q4`, Apple M5 Max 128 GB)

Identical prompt, `temperature=0.0`, `max_tokens=128`, `stream=True`, 1 warmup + 2 timed runs:

| Engine | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Physical RAM | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **RCRE `inference-engine` (NVMe Engram)** | **85.3** *(94.8 uncontended)* | **533.3** | **92 ms** | **18.9 GB** | Pure C23 + Metal · 11.5 GB Engram streamed off NVMe |
| **RCRE `inference-engine` (Mmap Engram)** | **85.5** *(94.8 uncontended)* | **552.1** | **89 ms** | **19.0 GB** | Pure C23 + Metal · 11.5 GB Engram mmap'd |
| **LM Studio (group-64 affine Runtime)** | 82.2 | 342.6 | 140 ms | 30.7 GB | Resident group-64 affine 4-bit via `localhost:1234` |
| **ogroup-64 affine (group-64 affine Server)** | — | — | — | — | Installed `ogroup-64 affine.app` `affine_vlm` lacks `qwen4_moe` (HTTP 409) |
| **Ollama** | — | — | — | — | Not installed on host (uses GGUF, not group-64 affine-4bit SafeTensors) |
