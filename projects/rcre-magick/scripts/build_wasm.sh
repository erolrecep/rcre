#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RCRE_DIR="$(cd "$PROJ_DIR/../.." && pwd)"
cd "$PROJ_DIR"

if ! command -v emcc >/dev/null 2>&1; then
  if [ -f "$HOME/.emsdk/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.emsdk/emsdk_env.sh" >/dev/null 2>&1
  else
    echo "Error: emcc not found. Install Emscripten (https://emscripten.org)." >&2
    exit 1
  fi
fi

mkdir -p web

emcc -std=c2x -D_GNU_SOURCE -DRCRE_NO_CODEC -O3 -msimd128 -ffp-contract=off \
  -Iinclude -I"$RCRE_DIR/include" -I"$RCRE_DIR/src/core" -I"$RCRE_DIR/src/hal" \
  src/rm_wasm.c \
  src/rm_image.c \
  src/rm_simd.c \
  src/rm_ops_color.c \
  src/rm_ops_filter.c \
  src/rm_ops_geom.c \
  src/rm_ops_palette.c \
  src/rm_pipeline.c \
  src/rm_qr.c \
  src/rm_caption.c \
  "$RCRE_DIR/src/core/arena.c" \
  "$RCRE_DIR/src/core/tensor.c" \
  "$RCRE_DIR/src/core/rng.c" \
  "$RCRE_DIR/src/core/slice.c" \
  "$RCRE_DIR/src/core/str.c" \
  "$RCRE_DIR/src/core/threadpool.c" \
  "$RCRE_DIR/src/cv/strip_pipeline.c" \
  "$RCRE_DIR/src/ml/e_means.c" \
  "$RCRE_DIR/src/hal/cpu_probe.c" \
  "$RCRE_DIR/src/hal/hal_dispatch.c" \
  "$RCRE_DIR/src/hal/kernels_scalar.c" \
  "$RCRE_DIR/src/hal/kernels_wasm.c" \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s INITIAL_MEMORY=32MB \
  -s MAXIMUM_MEMORY=256MB \
  -s MODULARIZE=1 \
  -s EXPORT_NAME=createRCREMagick \
  -s ENVIRONMENT=web,worker,node \
  -s EXPORTED_FUNCTIONS='["_rm_wasm_init","_rm_wasm_alloc","_rm_wasm_free","_rm_wasm_is_simd","_rm_wasm_load_rgba8","_rm_wasm_commit_dst_as_src","_rm_wasm_reset","_rm_wasm_get_rgba_ptr","_rm_wasm_get_width","_rm_wasm_get_height","_rm_wasm_get_last_ms","_rm_wasm_resize","_rm_wasm_blur","_rm_wasm_sharpen","_rm_wasm_convolve3x3","_rm_wasm_modulate","_rm_wasm_gamma","_rm_wasm_negate","_rm_wasm_grayscale","_rm_wasm_morphology","_rm_wasm_dither","_rm_wasm_palette","_rm_wasm_flip","_rm_wasm_flop","_rm_wasm_rotate","_rm_wasm_qr","_rm_wasm_run_pipeline"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8","stringToUTF8","lengthBytesUTF8"]' \
  -o web/rcre_magick.js

ls -lh web/rcre_magick.js web/rcre_magick.wasm
gzip -c web/rcre_magick.wasm | wc -c | awk '{printf "Compressed WASM size: %.1f KB gzip\n", $1/1024}'
