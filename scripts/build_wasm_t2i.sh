#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v emcc >/dev/null 2>&1; then
  if [ -f "$HOME/.emsdk/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.emsdk/emsdk_env.sh" >/dev/null 2>&1
  else
    echo "Error: emcc not found. Install Emscripten (https://emscripten.org)." >&2
    exit 1
  fi
fi

emcc -std=c2x -D_GNU_SOURCE -O3 -msimd128 -ffp-contract=off \
  -Iinclude -Isrc/core -Isrc/gen -Isrc/hal \
  src/wasm/t2i_wasm.c \
  src/gen/text_dit.c src/gen/lifecycle.c src/gen/diffusion.c src/gen/ae.c \
  src/autograd/tensor_autograd.c src/autograd/scalar_autograd.c src/nn/loss.c src/nn/optim.c \
  src/core/arena.c src/core/tensor.c src/core/rng.c src/core/io.c src/core/str.c src/core/slice.c \
  src/core/zarr_zstd.c src/core/prof.c src/core/threadpool.c \
  src/transformer/llm.c src/transformer/gguf.c src/transformer/nn.c \
  src/hal/cpu_probe.c src/hal/hal_dispatch.c src/hal/kernels_scalar.c src/hal/kernels_wasm.c \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s INITIAL_MEMORY=96MB \
  -s MAXIMUM_MEMORY=256MB \
  -s MODULARIZE=1 \
  -s EXPORT_NAME=createRCRET2I \
  -s ENVIRONMENT=worker,web,node \
  -s EXPORTED_FUNCTIONS='["_t2i_init","_t2i_alloc_buf","_t2i_free_buf","_t2i_configure","_t2i_load_dit_rgq1","_t2i_load_vae_rgq1","_t2i_begin","_t2i_step","_t2i_get_rgba_ptr","_t2i_get_out_width","_t2i_get_out_height","_t2i_get_latent_rgba_ptr","_t2i_get_latent_width","_t2i_get_latent_height","_t2i_get_param_count","_t2i_is_wasm_simd"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8","HEAPU32"]' \
  -o web/wasm/rcre_t2i.js

ls -lh web/wasm/rcre_t2i.js web/wasm/rcre_t2i.wasm
