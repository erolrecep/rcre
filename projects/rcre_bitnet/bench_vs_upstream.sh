#!/usr/bin/env bash
# Optional apples-to-apples benchmark helper: compares RCRE rcre-bitnet
# (CPU TL1 vs Apple Metal GPU) and prints instructions for running the
# official microsoft/BitNet reference on hosts with cmake installed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${1:-models/bitnet-b1.58-2B-4T}"
if [ ! -f "$MODEL_DIR/model.safetensors" ]; then
    echo "Model weights not found in $MODEL_DIR"
    exit 1
fi

echo "=== Running RCRE BitNet E2E Head-to-Head Benchmark ==="
./rcre-bitnet --model-dir "$MODEL_DIR" --bench-e2e

if command -v cmake >/dev/null 2>&1; then
    echo ""
    echo "cmake detected! To compare against upstream microsoft/BitNet:"
    echo "  git clone --recursive https://github.com/microsoft/BitNet.git /tmp/BitNet"
    echo "  cd /tmp/BitNet && python3 setup_env.py -md models/BitNet-b1.58-2B-4T -q tl1"
    echo "  python3 run_inference.py -m models/BitNet-b1.58-2B-4T/model-tl1.gguf -p \"The capital of France is\" -n 128 -t 6 -temp 0"
else
    echo ""
    echo "Note: cmake is not installed on this host, so upstream microsoft/BitNet"
    echo "was not built locally. Install cmake (e.g. 'brew install cmake') to run"
    echo "an apples-to-apples comparison on the exact same prompt and machine."
fi
