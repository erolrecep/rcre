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

mkdir -p web/wasm

emcc -std=c2x -O3 -msimd128 -Wall -Wextra -Wpedantic \
  -Iprojects/rcre_nqueens/include \
  src/wasm/nqueens_wasm.c \
  projects/rcre_nqueens/src/nqueens_core.c \
  -s ALLOW_MEMORY_GROWTH=0 \
  -s INITIAL_MEMORY=4MB \
  -s MODULARIZE=1 \
  -s EXPORT_NAME=createRCRENQueens \
  -s ENVIRONMENT=web,worker,node \
  -s EXPORTED_FUNCTIONS='["_nq_init","_nq_restart","_nq_set_pinned","_nq_clear_pinned","_nq_step","_nq_run_steps","_nq_get_queens_ptr","_nq_get_pinned_ptr","_nq_get_solutions_ptr","_nq_get_fundamental_ptr","_nq_get_stored_count","_nq_get_n","_nq_is_done","_nq_get_reg","_nq_get_metric","_nq_bench_algo","_nq_get_bench_metric"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8","HEAP32"]' \
  -o web/wasm/rcre_nqueens.js

ls -lh web/wasm/rcre_nqueens.js web/wasm/rcre_nqueens.wasm
gzip -c web/wasm/rcre_nqueens.wasm | wc -c | awk '{printf "Compressed WASM size: %.1f KB gzip\n", $1/1024}'
