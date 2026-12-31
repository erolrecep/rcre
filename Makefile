CC ?= clang
AR ?= ar
# H9 (2.6.0): -ffp-contract=off library-wide — the determinism policy is
# BIT-IDENTICAL results across pool sizes and machines; FMA contraction
# varies with code shape (measured: 256^3 serial vs pool disagreed in the
# default-contract build, identical with -ffp-contract=off; the rcvc
# palette precedent).
CFLAGS ?= -std=c2x -Wall -Wextra -Wpedantic -O3 -Iinclude -Isrc/hal -Isrc/core -Isrc/ml -ffp-contract=off -fPIC
SANITIZER_FLAGS ?= -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -Iinclude -Isrc/hal -Isrc/core -Isrc/ml -ffp-contract=off

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    CAM_SRCS = src/extras/cam_core.c src/extras/rcre_ringbuf.c src/extras/cam_dummy.c src/extras/cam_avf.m src/extras/gui_mac.m src/extras/gpu_metal.m
    CAM_OBJS = src/extras/cam_core.o src/extras/rcre_ringbuf.o src/extras/cam_dummy.o src/extras/cam_avf.o src/extras/gui_mac.o src/extras/gpu_metal.o
    GPU_METAL_OBJ = src/extras/gpu_metal.o
    CAM_LDFLAGS = -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation -framework Cocoa -framework Metal -framework MetalPerformanceShaders
    OPEN_CMD = open
else ifeq ($(UNAME_S),Linux)
    CAM_SRCS = src/extras/cam_core.c src/extras/rcre_ringbuf.c src/extras/cam_dummy.c src/extras/cam_v4l2.c src/extras/gui_stub.c src/extras/gpu_stub.c
    CAM_OBJS = src/extras/cam_core.o src/extras/rcre_ringbuf.o src/extras/cam_dummy.o src/extras/cam_v4l2.o src/extras/gui_stub.o src/extras/gpu_stub.o
    GPU_METAL_OBJ =
    CAM_LDFLAGS =
    OPEN_CMD = xdg-open
    CFLAGS += -D_GNU_SOURCE
    SANITIZER_FLAGS += -D_GNU_SOURCE
else
    CAM_SRCS = src/extras/cam_core.c src/extras/rcre_ringbuf.c src/extras/cam_dummy.c src/extras/gui_stub.c src/extras/gpu_stub.c
    CAM_OBJS = src/extras/cam_core.o src/extras/rcre_ringbuf.o src/extras/cam_dummy.o src/extras/gui_stub.o src/extras/gpu_stub.o
    CAM_LDFLAGS =
    OPEN_CMD = echo
endif

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
    AVX2_FLAGS ?= -mavx2 -mfma
else ifeq ($(UNAME_M),amd64)
    AVX2_FLAGS ?= -mavx2 -mfma
else
    AVX2_FLAGS ?=
endif

# Objective-C flag for the camera/GUI backend translation units (the .m files
# are macOS-only). Kept as a variable so the sanitizer loop below can reuse it
# instead of repeating a platform ifeq at every call site.
ifeq ($(UNAME_S),Darwin)
    CAM_ARC_FLAG = -fobjc-arc
else
    CAM_ARC_FLAG =
endif

# --- Zarr v3 zstd codec (H5): auto-detect libzstd (infra-immune) ----------
# When zstd.h is found (probe: system include paths + both Homebrew
# prefixes + user ZSTD_CFLAGS), src/core/zarr_zstd.c is compiled with
# -DRCRE_WITH_ZSTD and -lzstd is added to the link lines. Builds without
# libzstd simply omit the zstd codec (rcre_zarr_codec_available -> 0).
# NOTE: the probe avoids '#' (BSD make treats it as a comment inside
# $(shell ...)) by using the -include driver flag instead of a #include line.
HAVE_ZSTD := $(shell $(CC) -E -x c /dev/null -include zstd.h \
    -I/opt/homebrew/include -I/usr/local/include $(ZSTD_CFLAGS) \
    >/dev/null 2>&1 && echo 1)
ifeq ($(HAVE_ZSTD),1)
    ZSTD_SRC = src/core/zarr_zstd.c
    ZSTD_OBJ = src/core/zarr_zstd.o
    ZSTD_CFLAGS += -I/opt/homebrew/include -I/usr/local/include
    # The bridge object is linked EXPLICITLY BEFORE $(LIB) (not left to
    # archive extraction): its only outward action is a C constructor that
    # installs the ensure hook, so no other object references a symbol
    # defined in it. Placing $(ZSTD_OBJ) before $(LIB) and $(ZSTD_LIBS)
    # after $(LIB) resolves symbols in a single pass on GNU ld.bfd without
    # repeating $(LIB) (zero duplicate-library warnings on macOS ld64).
    ZSTD_LIBS = -L/opt/homebrew/lib -L/usr/local/lib -lzstd
else
    ZSTD_OBJ =
    ZSTD_LIBS =
endif

# ---------------------------------------------------------------------------
# CUDA (H6 GPU bridge) — optional; infra-immune like zstd. nvcc + the
# runtime header must both be found; otherwise the bridge keeps its
# always-compiled "cpu" backend and device gates skip cleanly.
#   CUDA_HOME=/usr/local/cuda CUDA_ARCH=sm_120 make ...
# ---------------------------------------------------------------------------
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= native
# nvcc may not be on PATH in non-interactive shells — fall back to
# $(CUDA_HOME)/bin/nvcc. (The || grouping matters: (a || b) so only one
# path is ever printed.)
NVCC_PATH := $(shell command -v nvcc 2>/dev/null || { test -x $(CUDA_HOME)/bin/nvcc && printf '%s' $(CUDA_HOME)/bin/nvcc; })
HAVE_CUDA := $(shell test -n "$(NVCC_PATH)" && "$(NVCC_PATH)" --version >/dev/null 2>&1 && test -f $(CUDA_HOME)/include/cuda_runtime.h && echo 1)
ifeq ($(HAVE_CUDA),1)
    GPU_CUDA_OBJS = src/extras/gpu_cuda.o src/extras/gpu_kernels.o
    CUDA_CFLAGS = -I$(CUDA_HOME)/include
    CUDA_LIBS = -L$(CUDA_HOME)/lib64 -lcudart -lstdc++
    NVCC = $(NVCC_PATH)
    NVCC_FLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -fPIC
else
    GPU_CUDA_OBJS =
    CUDA_LIBS =
endif

# ---------------------------------------------------------------------------
# MPI (H9 MPI shim) — optional; infra-immune like CUDA/zstd. mpicc must be
# found AND <mpi.h> must compile; then the real-MPI backend (src/extras/
# mpi_real.c, compiled with -DRCRE_HAVE_MPI) is linked and
# `make test-mpi2` runs the 2-process gates under mpirun. Otherwise the
# loopback backend is the oracle and the 2-process gates skip clean (the
# H6 CUDA pattern: a missing backend is a skipped gate, not a failure).
# ---------------------------------------------------------------------------
MPICC := $(shell command -v mpicc 2>/dev/null)
MPIRUN := $(shell command -v mpirun 2>/dev/null)
HAVE_MPI := $(shell if test -n "$(MPICC)" && test -n "$(MPIRUN)"; then printf '\043include <mpi.h>\n' > .mpichk.c && $(MPICC) -c .mpichk.c -o .mpichk.o >/dev/null 2>&1 && T=1 || T=0; else T=0; fi; rm -f .mpichk.c .mpichk.o; test $$T -eq 1 && echo 1)
ifeq ($(HAVE_MPI),1)
    MPI_CFLAGS = -DRCRE_HAVE_MPI
else
    MPI_CFLAGS =
endif

IR_SRCS = src/ir/shapetracker.c \
          src/ir/uop.c \
          src/ir/autograd_ir.c \
          src/ir/schedule.c \
          src/ir/exec_cpu.c \
          src/ir/renderer.c \
          src/ir/device.c

CORE_SRCS = src/core/arena.c \
            src/core/tensor.c \
            src/core/linalg.c \
            src/core/reduce.c \
            src/core/threadpool.c \
            src/hal/cpu_probe.c \
            src/hal/hal_dispatch.c \
            src/hal/kernels_scalar.c \
            src/hal/kernels_neon.c \
            src/hal/kernels_avx2.c \
            src/hal/kernels_avx512.c \
            src/hal/kernels_wasm.c \
            $(IR_SRCS)
CORE_OBJS = $(CORE_SRCS:.c=.o)
CORE_LIB = lib/librcre_core.a
CORE_HEADER = dist/rcre_core.h

SRCS = src/core/arena.c \
       src/core/slice.c \
       src/core/str.c \
       src/core/tensor.c \
       $(IR_SRCS) \
       src/core/adapt.c \
       src/core/threadpool.c \
       src/core/prof.c \
       src/core/sparse.c \
       src/core/nlp.c \
       src/core/io.c \
       src/core/df.c \
       src/core/linalg.c \
       src/core/reduce.c \
       src/core/sf.c \
       src/core/rng.c \
       src/core/fft.c \
                 src/core/direct.c \
       src/core/krylov.c \
       src/core/multigrid.c \
       src/core/pde.c \
       src/core/nbody.c \
       src/core/mcmc.c \
       src/core/stream.c \
       src/core/opt.c \
       src/core/pde3d.c \
       src/core/dist.c \
       src/extras/mpi_ctx.c \
       src/extras/mpi_real.c \
       src/core/chunked.c \
       src/cv/color.c \
       src/cv/geom.c \
       src/cv/resize_windowed.c \
       src/cv/strip_pipeline.c \
       src/cv/filter.c \
       src/cv/fft.c \
       src/cv/features.c \
       src/cv/homography.c \
       src/cv/optical_flow.c \
       src/cv/nn.c \
       src/cv/codec.c \
       src/cv/onnx_subset.c \
       src/ml/linear.c \
       src/ml/cluster.c \
       src/ml/e_means.c \
       src/ml/gbdt_infer.c \
       src/ml/forest.c \
       src/ml/hnsw.c \
       src/ml/stat.c \
       src/ml/prep.c \
       src/ml/metric.c \
       src/autograd/scalar_autograd.c \
       src/autograd/tensor_autograd.c \
       src/nn/loss.c \
       src/nn/optim.c \
       src/nn/data.c \
       src/nn/vis.c \
       src/nn/vis_ds.c \
       src/nn/unet.c \
       src/hal/cpu_probe.c \
       src/hal/hal_dispatch.c \
       src/hal/kernels_scalar.c \
       src/hal/kernels_neon.c \
       src/hal/kernels_avx2.c \
       src/hal/kernels_avx512.c \
       src/hal/kernels_wasm.c \
       src/transformer/nn.c \
       src/transformer/model.c \
       src/transformer/kv_cache.c \
       src/transformer/tokenizer.c \
       src/transformer/dataset.c \
       src/transformer/optim.c \
       src/transformer/generate.c \
       src/transformer/gguf.c \
       src/transformer/llm.c \
       src/transformer/bitnet.c \
       src/gen/ae.c \
       src/gen/vae.c \
       src/gen/diffusion.c \
       src/gen/vit_dit.c \
       src/gen/text_dit.c \
       src/gen/flux_ops.c \
       src/gen/flux_tokenizers.c \
       src/gen/flux_encoders.c \
       src/gen/flux_vae.c \
       src/gen/flux_dit.c \
       src/gen/flux_lora.c \
       src/gen/flux_dataset.c \
       src/gen/flux_train.c \
       src/gen/lifecycle.c \
       src/recon/recon_ops.c \
       src/recon/deconv.c \
       src/recon/denoise.c \
       src/recon/inpaint.c \
       src/recon/mfsr.c \
       src/recon/pnp.c \
       src/recon/dip.c \
       src/recon/unrolled.c \
       src/recon/diff_recon.c
SRCS += $(ZSTD_SRC)
# H6: GPU bridge registry + CPU reference backend (zero-dependency, always
# linked; the cuda backend objects are opt-in via HAVE_CUDA above).
SRCS += src/extras/gpu_ctx.c

GPU_STUB_SRC = src/extras/gpu_stub.c
ASAN_BASE_SRCS = $(filter-out src/core/zarr_zstd.c,$(SRCS))
ASAN_BASE_OBJS = $(patsubst %.c,build/asan/%.o,$(ASAN_BASE_SRCS))
ASAN_GPU_OBJ = build/asan/src/extras/gpu_stub.o
ASAN_LIB = lib/librcre_asan.a

TSAN_FLAGS ?= -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=thread -Iinclude -Isrc/hal -Isrc/core -Isrc/ml -ffp-contract=off
ifeq ($(UNAME_S),Linux)
    TSAN_FLAGS += -D_GNU_SOURCE
endif
TSAN_BASE_SRCS = $(filter-out src/core/zarr_zstd.c,$(SRCS))
TSAN_BASE_OBJS = $(patsubst %.c,build/tsan/%.o,$(TSAN_BASE_SRCS))
TSAN_GPU_OBJ = build/tsan/src/extras/gpu_stub.o
TSAN_LIB = lib/librcre_tsan.a

# ASan build of the Zarr suite (test-sanitizers target): the zstd bridge
# TU is only compiled with RCRE_WITH_ZSTD here — the plain SRCS build
# leaves it an empty shell (still exercised by the other sanitizer
# targets, which validate the no-zstd no-op hook path).
ifeq ($(HAVE_ZSTD),1)
ZARR_ASAN_LD := -L/opt/homebrew/lib -L/usr/local/lib -lzstd
ZARR_ASAN_SRC := src/core/zarr_zstd.c
ZARR_ASAN_DEF := -DRCRE_WITH_ZSTD
else
ZARR_ASAN_LD :=
ZARR_ASAN_SRC :=
ZARR_ASAN_DEF :=
endif

# The zstd codec TU gets RCRE_WITH_ZSTD only for its own object (the rest of
# the core never includes <zstd.h>). Specific rules beat the %.o pattern.
src/core/zarr_zstd.o: src/core/zarr_zstd.c include/rcre.h
	$(CC) $(CFLAGS) $(ZSTD_CFLAGS) -DRCRE_WITH_ZSTD -c $< -o $@

OBJS = $(SRCS:.c=.o)
ALL_OBJS = $(OBJS) $(CAM_OBJS)
LIB = lib/librcre.a
DYLIB = lib/librcre.dylib
AMALGAMATED_HEADER = dist/rcre.h

# ---------------------------------------------------------------------------
# Test discovery (single source of truth)
# ---------------------------------------------------------------------------
# Every tests/test_*.c is auto-wired into the unit & sanitizer gates, so a new
# test file can never sit un-built or un-run again. Tests that need a
# non-standard build — extra non-library sources, an external toolchain
# (mpicc), or a Python fixture — are listed in TESTS_SPECIAL and built by
# their own dedicated target instead; they are excluded from the generic loop
# so their special flags are never lost.
TESTS_SPECIAL := test_http test_mpi2 test_zarr_conformance test_flux test_flux_lora
TESTS := $(basename $(notdir $(wildcard tests/test_*.c)))
TESTS := $(filter-out $(TESTS_SPECIAL),$(TESTS))
TEST_BINS = $(addprefix bin/,$(TESTS))
SAN_BINS = $(addprefix bin/,$(addsuffix _asan,$(TESTS)))

EXAMPLES = webcam_edge_filter tabular_gbdt_predict hnsw_vector_search mlp_autograd_train gpt_generate sparse_prune_bench rcre_chat
EXAMPLE_BINS = $(addprefix bin/,$(EXAMPLES))

.DEFAULT_GOAL := help

.PHONY: default help prep all clean core lint-core-budget test-core bench_ir_fusion test test-sanitizers test-conformance lint-hygiene test-portable test-all test-fuzz test-http test-tsan test-mpi2 audit-tests bench bench_h5 bench_io bench_regression bench-regression bench_kv_cache bench_bitnet conformance-zarr profile bench_h6 bench_h7 bench_h8 examples dist docs up_docs sync_blog up_web_app webcam_test webcam_test_gui webcam_test_terminal webcam_test_dummy gbdt_test hnsw_test mlp_train gpt_demo gpt_train sparse_bench project_lens_test project_lens_demo project_facex_test project_facex_demo project_mobilenet_test project_mobilenet_demo project_perf_test project_perf_demo project_perf_bench project_sr_test project_sr_demo project_wavelet_test project_wavelet_demo project_gbdt_test project_gbdt_demo project_gbdt_bench project_omnisearch_test project_omnisearch_demo project_omnisearch_bench project_galton_test project_galton_demo project_galton_bench project_emeans_test project_emeans_demo project_emeans_bench project_manifold_test project_manifold_demo project_manifold_animate project_manifold_swiss project_manifold_pacmap project_manifold_san project_gen_test project_gen_demo project_gen_san project_gen_pipeline project_gen_deploy project_rcvc_sync project_rcvc_test project_rcvc_san project_rcvc_all project_bitnet_build project_bitnet_test project_bitnet_demo project_bitnet_bench project_bitnet_san project_bitnet_clean

default: help

prep:
	@chmod +x scripts/prep.sh 2>/dev/null || true
	@bash scripts/prep.sh

all: $(LIB) $(DYLIB) $(AMALGAMATED_HEADER) $(EXAMPLE_BINS)

dist: $(AMALGAMATED_HEADER)

$(AMALGAMATED_HEADER): $(SRCS) include/rcre.h include/rcre_str.h include/rcre_nlp.h include/rcre_gen.h include/rcre_recon.h include/rcre_unet.h include/rcre_transformer.h include/extras/rcre_gpu.h src/hal/gemm_presets.h src/hal/gemm_blis.h scripts/amalgamate.py
	@mkdir -p dist
	python3 scripts/amalgamate.py

$(LIB): $(ALL_OBJS)
	@mkdir -p lib
	$(AR) rcs $@ $^
	@echo "✅ Built $@"

$(DYLIB): $(ALL_OBJS)
	@mkdir -p lib
	$(CC) -shared $(CFLAGS) $^ $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@
	@echo "✅ Built $@"

$(OBJS): include/rcre.h include/rcre_str.h include/rcre_nlp.h include/rcre_ir.h

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

build/asan/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(SANITIZER_FLAGS) -c $< -o $@

$(ASAN_LIB): $(ASAN_BASE_OBJS)
	@mkdir -p lib
	$(AR) rcs $@ $^

build/tsan/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(TSAN_FLAGS) -c $< -o $@

$(TSAN_LIB): $(TSAN_BASE_OBJS)
	@mkdir -p lib
	$(AR) rcs $@ $^

# H6 CUDA backend: host side compiles with the C compiler (+ CUDA includes),
# kernels with nvcc. Only exist when HAVE_CUDA=1.
src/extras/gpu_ctx.o: src/extras/gpu_ctx.c include/extras/rcre_gpu.h include/rcre.h
	$(CC) $(CFLAGS) -Isrc/extras -c $< -o $@

src/extras/gpu_cuda.o: src/extras/gpu_cuda.c include/extras/rcre_gpu.h include/rcre.h
	$(CC) $(CFLAGS) -I$(CUDA_HOME)/include -fPIC -c $< -o $@

src/extras/gpu_kernels.o: src/extras/gpu_kernels.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

src/hal/kernels_avx2.o: src/hal/kernels_avx2.c
	$(CC) $(CFLAGS) $(AVX2_FLAGS) -c $< -o $@

# e-means: its strict-parity contract (bit-exact FP32 state machine vs the
# Python oracle) assumes no FMA contraction. Scope the flag to this
# translation unit — the rest of the library keeps its default behavior.
src/ml/e_means.o: src/ml/e_means.c
	$(CC) $(CFLAGS) -ffp-contract=off -c $< -o $@

src/extras/%.o: src/extras/%.c
	$(CC) $(CFLAGS) -Isrc/extras -c $< -o $@

src/extras/%.o: src/extras/%.m
	$(CC) $(CFLAGS) -Isrc/extras -fobjc-arc -c $< -o $@

# H6 GPU bridge test (pattern rule can't see CUDA_LDFLAGS, so be explicit):
# cpu backend always; metal/cuda gates run only when their backend is linked in.
bin/test_gpu: tests/test_gpu.c $(LIB) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) $(CUDA_LIBS) -lm -lpthread -o $@

bin/bench_h6: benchmarks/bench_h6.c $(LIB) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) $(CUDA_LIBS) -lm -lpthread -o $@

bin/test_sota: tests/test_sota.c $(LIB) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) $(CUDA_LIBS) -lm -lpthread -o $@

bin/test_amalgamated: tests/test_amalgamated.c $(AMALGAMATED_HEADER)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< -lm -lpthread -o $@

bin/test_%: tests/test_%.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

bin/%: examples/%.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

examples: $(EXAMPLE_BINS)
	@echo "✅ Built all RCRE examples in bin/"

# =============================================================================
# Interactive Developer Operations
# =============================================================================

up_web_app:
	@echo "🌐 Launching RCRE Educational Suite & In-Browser Playground..."
	@echo "   Serving at: http://localhost:8080"
	@($(OPEN_CMD) http://localhost:8080 2>/dev/null &) || true
	@python3 -m http.server 8080 --directory web/

# Optional runtime parameters (calibrated to MacBook 16:10 aspect ratio)
FRAMES ?= 200
WIDTH ?= 768
HEIGHT ?= 480

# Support lowercase parameter overrides passed on command line (e.g. make width=640)
ifdef width
    WIDTH = $(width)
endif
ifdef height
    HEIGHT = $(height)
endif
ifdef frames
    FRAMES = $(frames)
endif

ARGS ?=

webcam_test: bin/webcam_edge_filter
	@bin/webcam_edge_filter --width $(WIDTH) --height $(HEIGHT) --frames $(FRAMES) $(ARGS)

webcam_test_gui: bin/webcam_edge_filter
	@echo "📷 Launching RCRE Live Camera Stream (16:10 MacBook Aspect)..."
	@echo "   👉 Controls: Spacebar to toggle views (Camera <-> Edge <-> Split), 'f' for fullscreen, 'q' to stop"
	@bin/webcam_edge_filter --gui --width $(WIDTH) --height $(HEIGHT) --frames $(FRAMES) $(ARGS)

webcam_test_terminal: bin/webcam_edge_filter
	@echo "📷 Launching RCRE Real-time Camera Stream in Terminal (ASCII/ANSI)..."
	@bin/webcam_edge_filter --terminal --width $(WIDTH) --height $(HEIGHT) --frames $(FRAMES) $(ARGS)

webcam_test_dummy: bin/webcam_edge_filter
	@echo "📷 Launching RCRE Synthetic Test Camera Stream (16:10 MacBook Aspect)..."
	@bin/webcam_edge_filter --dummy --terminal --width $(WIDTH) --height $(HEIGHT) --frames $(FRAMES) $(ARGS)

gbdt_test: bin/tabular_gbdt_predict
	@bin/tabular_gbdt_predict

hnsw_test: bin/hnsw_vector_search
	@bin/hnsw_vector_search

mlp_train: bin/mlp_autograd_train
	@bin/mlp_autograd_train

gpt_demo: bin/gpt_generate
	@bin/gpt_generate $(ARGS)

gpt_train: bin/gpt_generate
	@bin/gpt_generate $(ARGS)

sparse_bench: bin/sparse_prune_bench
	@bin/sparse_prune_bench

project_lens_test: $(LIB)
	@$(MAKE) -C projects/reverse_image_search test

project_lens_demo: $(LIB)
	@$(MAKE) -C projects/reverse_image_search demo

project_facex_test: $(LIB)
	@$(MAKE) -C projects/facial_expression_analysis test

project_facex_demo: $(LIB)
	@$(MAKE) -C projects/facial_expression_analysis demo

project_mobilenet_test: $(LIB)
	@$(MAKE) -C projects/cifar100_mobilenet test

project_mobilenet_demo: $(LIB)
	@$(MAKE) -C projects/cifar100_mobilenet demo

project_perf_test: $(LIB)
	@$(MAKE) -C projects/c_performance test

project_perf_demo: $(LIB)
	@$(MAKE) -C projects/c_performance demo

project_perf_bench: $(LIB)
	@$(MAKE) -C projects/c_performance bench

project_sr_test: $(LIB)
	@$(MAKE) -C projects/document_super_resolution test

project_sr_demo: $(LIB)
	@$(MAKE) -C projects/document_super_resolution demo

project_wavelet_test: $(LIB)
	@$(MAKE) -C projects/wavelet_compression test

project_wavelet_demo: $(LIB)
	@$(MAKE) -C projects/wavelet_compression demo

project_gbdt_test: $(LIB)
	@$(MAKE) -C projects/rcre_gbdt test

project_gbdt_demo: $(LIB)
	@$(MAKE) -C projects/rcre_gbdt demo

project_gbdt_bench: $(LIB)
	@$(MAKE) -C projects/rcre_gbdt bench

project_omnisearch_test: $(LIB)
	@$(MAKE) -C projects/omnisearch_hash test

project_omnisearch_demo: $(LIB)
	@$(MAKE) -C projects/omnisearch_hash demo

project_omnisearch_bench: $(LIB)
	@$(MAKE) -C projects/omnisearch_hash bench

project_galton_test: $(LIB)
	@$(MAKE) -C projects/rcre_galtonboard test

project_galton_demo: $(LIB)
	@$(MAKE) -C projects/rcre_galtonboard demo

project_galton_bench: $(LIB)
	@$(MAKE) -C projects/rcre_galtonboard bench

project_emeans_test: $(LIB)
	@$(MAKE) -C projects/rcre_emeans test

project_emeans_demo: $(LIB)
	@$(MAKE) -C projects/rcre_emeans demo

project_emeans_bench: $(LIB)
	@$(MAKE) -C projects/rcre_emeans bench

project_manifold_test: $(LIB)
	@$(MAKE) -C projects/rcre_manifold test

project_manifold_demo: $(LIB)
	@$(MAKE) -C projects/rcre_manifold demo

project_manifold_animate: $(LIB)
	@$(MAKE) -C projects/rcre_manifold animate

project_manifold_swiss: $(LIB)
	@$(MAKE) -C projects/rcre_manifold animate-swiss

project_manifold_pacmap: $(LIB)
	@$(MAKE) -C projects/rcre_manifold animate-pacmap

project_manifold_san: $(LIB)
	@$(MAKE) -C projects/rcre_manifold san

project_gen_test: $(LIB)
	@$(MAKE) -C projects/rcre_gen_studio test

project_gen_demo: $(LIB)
	@$(MAKE) -C projects/rcre_gen_studio demo

project_gen_san: $(LIB)
	@$(MAKE) -C projects/rcre_gen_studio san

project_gen_pipeline: $(LIB)
	@$(MAKE) -C projects/rcre_gen_studio pipeline

project_gen_deploy: $(LIB)
	@$(MAKE) -C projects/rcre_gen_studio deploy

# ---------------------------------------------------------------------------
# Project 14: RCRE vs Go High-Performance Server Benchmark (rcre-server-bench)
# ---------------------------------------------------------------------------
project_server_bench_build: $(LIB)
	@$(MAKE) -C projects/rcre_server_vs_go_benchmark build

project_server_bench_verify: $(LIB)
	@$(MAKE) -C projects/rcre_server_vs_go_benchmark verify

project_server_bench_test: project_server_bench_verify

project_server_bench_san: project_server_bench_verify

project_server_bench_bench: $(LIB)
	@$(MAKE) -C projects/rcre_server_vs_go_benchmark bench

project_server_bench_clean:
	@$(MAKE) -C projects/rcre_server_vs_go_benchmark clean

# ---------------------------------------------------------------------------
# Project 15: RCRE Zero-Copy Camera Stream & Live Studio (rcre-cam-stream)
# ---------------------------------------------------------------------------
project_cam_stream_build: $(LIB)
	@$(MAKE) -C projects/rcre_cam_stream build

project_cam_stream_demo: $(LIB)
	@$(MAKE) -C projects/rcre_cam_stream demo

project_cam_stream_run: $(LIB)
	@$(MAKE) -C projects/rcre_cam_stream run

project_cam_stream_san: $(LIB)
	@$(MAKE) -C projects/rcre_cam_stream san

project_cam_stream_clean:
	@$(MAKE) -C projects/rcre_cam_stream clean

# ---------------------------------------------------------------------------
# Project 17: RCRE BitNet 1.58-bit Inference & QAT Engine (rcre-bitnet)
# ---------------------------------------------------------------------------
project_bitnet_build: $(LIB)
	@$(MAKE) -C projects/rcre_bitnet build

project_bitnet_test: $(LIB)
	@$(MAKE) -C projects/rcre_bitnet test

project_bitnet_demo: $(LIB)
	@$(MAKE) -C projects/rcre_bitnet demo

project_bitnet_bench: $(LIB)
	@$(MAKE) -C projects/rcre_bitnet bench

project_bitnet_san: $(LIB)
	@$(MAKE) -C projects/rcre_bitnet san

project_bitnet_clean:
	@$(MAKE) -C projects/rcre_bitnet clean

# ---------------------------------------------------------------------------
# RCVC: High-Performance Computer Vision Engine (Archived / Retired)
# ---------------------------------------------------------------------------
project_rcvc_sync: dist
	@cp dist/rcre.h ../_retired/rcvc/include/rcre.h
	@echo "✅ Synced dist/rcre.h to apps/_retired/rcvc/include/rcre.h"

project_rcvc_test:
	@$(MAKE) -C ../_retired/rcvc test

project_rcvc_san:
	@$(MAKE) -C ../_retired/rcvc san

project_rcvc_all: project_rcvc_test project_rcvc_san


bin/bench_hal: benchmarks/bench_hal.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bin/bench_io: benchmarks/bench_io.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

bin/bench_roofline: benchmarks/bench_roofline.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

RCRE_BENCH_OUT ?= build/bench_regression_latest.json
BENCH_BASELINE ?=

bin/bench_kv_cache: benchmarks/bench_kv_cache.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_kv_cache: bin/bench_kv_cache
	@bin/bench_kv_cache

bin/bench_bitnet: benchmarks/bench_bitnet.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

bench_bitnet: bin/bench_bitnet
	@bin/bench_bitnet

bin/bench_regression: benchmarks/bench_regression.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_regression: bin/bench_regression
	@bin/bench_regression

bench-regression: bin/bench_regression
	@mkdir -p $(dir $(RCRE_BENCH_OUT))
	bin/bench_regression --json > $(RCRE_BENCH_OUT)
	python3 scripts/check_bench_regression.py --current $(RCRE_BENCH_OUT) --floors benchmarks/baselines/ci_floors.json $(if $(BENCH_BASELINE),--baseline $(BENCH_BASELINE),)

bin/bench_linalg: benchmarks/bench_linalg.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bin/bench_rng: benchmarks/bench_rng.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_rng: bin/bench_rng
	@bin/bench_rng

bin/bench_h2: benchmarks/bench_h2.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_h2: bin/bench_h2
	@bin/bench_h2

bin/bench_h3: benchmarks/bench_h3.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_h3: bin/bench_h3
	@bin/bench_h3

bin/bench_h4: benchmarks/bench_h4.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_h4: bin/bench_h4
	@bin/bench_h4

bin/bench_h5: benchmarks/bench_h5.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

bench_h5: bin/bench_h5
	@bin/bench_h5

bin/bench_h7: benchmarks/bench_h7.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_h7: bin/bench_h7
	@bin/bench_h7

bin/bench_h8: benchmarks/bench_h8.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_h8: bin/bench_h8
	@bin/bench_h8

bench_h6: bin/bench_h6
	@bin/bench_h6

bench: bin/bench_hal bin/bench_linalg bin/bench_rng bin/bench_h2 bin/bench_h3 bin/bench_h4 bin/bench_h5 bin/bench_h6 bin/bench_h7 bin/bench_h8
	@bin/bench_hal
	@bin/bench_linalg
	@bin/bench_rng
	@bin/bench_h2
	@bin/bench_h3
	@bin/bench_h4
	@bin/bench_h5
	@bin/bench_h6
	@bin/bench_h7
	@bin/bench_h8

# --- Zarr v3 conformance (H5): 13 fixed arrays round-trip through
# zarr-python in BOTH directions, bit-identical (FNV-1a 64 gates), plus
# semantic metadata checks, golden metadata, and NaN-fill survival.
# Skips cleanly (exit 0) when no zarr venv is available (infra-immune).
# Override with: make conformance-zarr ZARR_VENV=/path/to/venv
ZARR_VENV ?= /tmp/zarrvenv
conformance-zarr:
	@PY=$(ZARR_VENV)/bin/python; \
	if [ -x "$$PY" ] && "$$PY" -c 'import zarr' 2>/dev/null; then \
		make bin/test_zarr_conformance; \
		rm -rf /tmp/rcre_zarr_conf && mkdir -p /tmp/rcre_zarr_conf; \
		"$$PY" tests/ref_zarr_conformance.py write /tmp/rcre_zarr_conf; \
		bin/test_zarr_conformance /tmp/rcre_zarr_conf; \
		rc=$$?; \
		"$$PY" tests/ref_zarr_conformance.py verify /tmp/rcre_zarr_conf; \
		rv=$$?; \
		if [ $$rc -ne 0 ] || [ $$rv -ne 0 ]; then exit 1; fi; \
	else \
		echo "⚠️  conformance-zarr: zarr not available in $(ZARR_VENV) — SKIP (clean)"; \
	fi

bin/test_zarr_conformance: tests/test_zarr_conformance.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o $@

bench_io: bin/bench_io
	@bin/bench_io

bin/bench_str: benchmarks/bench_str.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_str: bin/bench_str
	@bin/bench_str

bin/bench_nlp: benchmarks/bench_nlp.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_nlp: bin/bench_nlp
	@bin/bench_nlp

bench_roofline: bin/bench_roofline
	@bin/bench_roofline

test-fuzz: $(ASAN_LIB) $(ASAN_GPU_OBJ)
	@mkdir -p bin
	@echo "🧪 Running Deterministic Fuzz Regression Harness (ASan+UBSan)..."
	$(CC) $(SANITIZER_FLAGS) -DFUZZ_STANDALONE tests/fuzz/fuzz_io.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/fuzz_io_standalone
	@bin/fuzz_io_standalone
	$(CC) $(SANITIZER_FLAGS) -DFUZZ_STANDALONE tests/fuzz/fuzz_str.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/fuzz_str_standalone
	@bin/fuzz_str_standalone
	$(CC) $(SANITIZER_FLAGS) -DFUZZ_STANDALONE tests/fuzz/fuzz_nlp.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/fuzz_nlp_standalone
	@bin/fuzz_nlp_standalone
	$(CC) $(SANITIZER_FLAGS) -DFUZZ_STANDALONE tests/fuzz/fuzz_codec.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/fuzz_codec_standalone
	@bin/fuzz_codec_standalone
	$(CC) $(SANITIZER_FLAGS) -DFUZZ_STANDALONE tests/fuzz/fuzz_gguf.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/fuzz_gguf_standalone
	@bin/fuzz_gguf_standalone
	$(CC) $(SANITIZER_FLAGS) -DFUZZ_STANDALONE tests/fuzz/fuzz_onnx.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/fuzz_onnx_standalone
	@bin/fuzz_onnx_standalone

test-http: $(LIB) $(ASAN_LIB) $(ASAN_GPU_OBJ)
	@mkdir -p bin
	@echo "🌐 Running RCRE Extras HTTP/1.1 Reactor Tests (Release + ASan/UBSan)..."
	$(CC) $(CFLAGS) tests/test_http.c src/extras/http_server.c $(ZSTD_OBJ) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) -lm -lpthread -o bin/test_http
	@bin/test_http
	$(CC) $(SANITIZER_FLAGS) tests/test_http.c src/extras/http_server.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/test_http_asan
	@bin/test_http_asan

test-tsan: $(TSAN_LIB) $(TSAN_GPU_OBJ)
	@mkdir -p bin
	@echo "🧵 Running ThreadSanitizer (TSan) Concurrency Verification..."
	$(CC) $(TSAN_FLAGS) tests/test_hal.c $(TSAN_GPU_OBJ) $(TSAN_LIB) -lm -lpthread -o bin/test_hal_tsan
	@bin/test_hal_tsan
	$(CC) $(TSAN_FLAGS) tests/test_threadpool.c $(TSAN_GPU_OBJ) $(TSAN_LIB) -lm -lpthread -o bin/test_threadpool_tsan
	@bin/test_threadpool_tsan
	$(CC) $(TSAN_FLAGS) tests/test_http.c src/extras/http_server.c $(TSAN_GPU_OBJ) $(TSAN_LIB) -lm -lpthread -o bin/test_http_tsan
	@bin/test_http_tsan

# =============================================================================
# Profiling & Telemetry (rcre_prof) — CI threshold gate + trace export
# =============================================================================
PROF_DIR := prof
profile:
	@mkdir -p $(PROF_DIR) bin
	@echo "🔬 Building profiling workload with engine instrumentation (-DRCRE_ENABLE_PROFILING)..."
	$(CC) $(CFLAGS) -DRCRE_ENABLE_PROFILING $(filter-out src/core/zarr_zstd.c,$(SRCS)) $(GPU_STUB_SRC) benchmarks/bench_prof.c -lm -lpthread -o bin/bench_prof
	@echo "🔬 Running RCRE profiling workload..."
	@bin/bench_prof $(PROF_DIR)/rcre_profile.json $(PROF_DIR)/rcre_profile.html

# P4: verify the amalgamated header compiles STANDALONE (no src/ tree).
# Catches relative includes that leak into dist/rcre.h (e.g. ../core/rcre_rng.h).
test-portable: $(AMALGAMATED_HEADER)
	@echo "🔒 Verifying dist/rcre.h compiles in a clean directory (no src/ tree)..."
	@tmpdir=$$(mktemp -d); \
	 cp $(AMALGAMATED_HEADER) $$tmpdir/rcre.h; \
	 printf '#define RCRE_IMPLEMENTATION\n#include "rcre.h"\nint main(void){RCRE_ProfContext*p=rcre_prof_init(64);rcre_hal_init();RCRE_Arena*a=rcre_arena_create(4096);RCRE_PROFILE_SCOPE(p,"boot",z);void*buf=rcre_arena_alloc(a,16,64);if(!buf)return 1;RCRE_PROFILE_END(z);rcre_prof_sample_arena(p,a);rcre_prof_free(p);rcre_arena_destroy(a);return 0;}\n' > $$tmpdir/probe.c; \
	 $(CC) -std=c2x -O1 -I$$tmpdir $$tmpdir/probe.c -lm -lpthread -o $$tmpdir/probe && \
	 $$tmpdir/probe && echo "✅ dist/rcre.h is portable (compiles + runs standalone)"; \
	 rc=$$?; rm -rf $$tmpdir; exit $$rc

# =============================================================================
# Verification & Testing Suites
# =============================================================================

# Run every discovered test binary. The list is derived from the filesystem
# (see TESTS above), so a new tests/test_*.c is built and run automatically —
# the build list and the run list can never drift apart again.
test: $(LIB) $(AMALGAMATED_HEADER) $(TEST_BINS)
	@echo "🚀 Running RCRE Full Unit Test Suite (Core, Camera & Amalgamated)..."
	@for t in $(TESTS); do \
	  printf '  ▶ %s\n' "$$t"; \
	  "bin/$$t" || exit 1; \
	done
	@echo "🎉 All RCRE Unit Tests Passed!"


# Compile and run every discovered test under ASan/UBSan. The generic link line
# covers the vast majority; the case below carries the handful of tests that need
# non-standard translation units (the camera/GUI backends, the zstd codec
# bridge) or that run without the library at all (the standalone amalgamation
# check). The test list is derived from the filesystem (see TESTS above), so
# the sanitizer gate can never drift from the unit gate again.
test-sanitizers: $(AMALGAMATED_HEADER) $(ASAN_LIB) $(ASAN_GPU_OBJ)
	@mkdir -p bin
	@echo "🛡️ Compiling and running tests with AddressSanitizer & UBSan..."
	@set -e; \
	for t in $(TESTS); do \
	  src="tests/$$t.c"; \
	  bin="bin/$${t}_asan"; \
	  printf '  ▶ %s_asan\n' "$$t"; \
	  case "$$t" in \
	    test_amalgamated) \
	      $(CC) $(SANITIZER_FLAGS) $$src -lm -lpthread -o $$bin ;; \
	    test_cam|test_sota) \
	      $(CC) $(SANITIZER_FLAGS) $$src $(CAM_SRCS) -Isrc/extras $(CAM_ARC_FLAG) $(ASAN_LIB) $(CAM_LDFLAGS) -lm -lpthread -o $$bin ;; \
	    test_zarr) \
	      $(CC) $(SANITIZER_FLAGS) $(ZSTD_CFLAGS) $(ZARR_ASAN_DEF) $$src $(ZARR_ASAN_SRC) $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread $(ZARR_ASAN_LD) -o $$bin ;; \
	    *) \
	      $(CC) $(SANITIZER_FLAGS) $$src $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o $$bin ;; \
	  esac; \
	  "$$bin"; \
	done
	@echo "🎉 Zero Memory Leaks & Zero Undefined Behavior Detected!"

# ---------------------------------------------------------------------------
# Test-wiring audit (regression guard)
# ---------------------------------------------------------------------------
# Two-way consistency check between the test tree and the build wiring:
#   1. every tests/test_*.c is referenced by TESTS or TESTS_SPECIAL (no test
#      file can be added and silently left un-built / un-run);
#   2. every name in TESTS_SPECIAL still has a test file on disk (no stale
#      exclusion left behind after a test is removed or renamed).
# The generic TESTS list is derived from the filesystem, so check (1) also
# guards any future change to the discovery logic.
audit-tests:
	@missing=0; \
	for f in tests/test_*.c; do \
	  b=$$(basename "$$f" .c); \
	  case " $(TESTS) $(TESTS_SPECIAL) " in \
	    *" $$b "*) ;; \
	    *) echo "  ✗ NOT WIRED: $$f (add it to TESTS or TESTS_SPECIAL)"; missing=1 ;; \
	  esac; \
	done; \
	for s in $(TESTS_SPECIAL); do \
	  if [ ! -f "tests/$$s.c" ]; then \
	    echo "  ✗ STALE: TESTS_SPECIAL references tests/$$s.c but it does not exist"; missing=1; \
	  fi; \
	done; \
	if [ $$missing -ne 0 ]; then exit 1; fi
	@echo "✅ Test-wiring audit: $(words $(TESTS)) generic + $(words $(TESTS_SPECIAL)) special tests, all wired"

$(CORE_LIB): $(CORE_OBJS)
	@mkdir -p lib
	$(AR) rcs $@ $(CORE_OBJS)

$(CORE_HEADER): scripts/amalgamate.py include/rcre.h include/rcre_ir.h $(CORE_SRCS)
	@mkdir -p dist
	python3 scripts/amalgamate.py --profile=core

core: $(CORE_LIB) $(CORE_HEADER)

lint-core-budget: $(CORE_HEADER)
	@echo "📏 Checking Tiny Core LOC budget (<= 15,000 lines) & standalone compile..."
	python3 scripts/lint_core_budget.py

bin/test_ir_schedule_device: tests/test_ir_schedule_device.c $(LIB) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) $(CUDA_LIBS) -lm -lpthread -o $@

test-core: bin/test_ir_shapetracker bin/test_ir_uop_autograd bin/test_ir_schedule_device
	./bin/test_ir_shapetracker
	./bin/test_ir_uop_autograd
	./bin/test_ir_schedule_device

bin/bench_ir_fusion: benchmarks/bench_ir_fusion.c $(LIB) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(ZSTD_OBJ) $(GPU_METAL_OBJ) $(GPU_CUDA_OBJS) $(LIB) $(CAM_LDFLAGS) $(ZSTD_LIBS) $(CUDA_LIBS) -lm -lpthread -o $@

bench_ir_fusion: bin/bench_ir_fusion
	./bin/bench_ir_fusion

lint-hygiene:
	@echo "🧹 Running Tier A brand & naming hygiene linter..."
	python3 scripts/lint_hygiene.py

test-conformance: bin/test_math_conformance
	@echo "📐 Running Self-Contained Mathematical Conformance Suite..."
	./bin/test_math_conformance

test-all: lint-hygiene audit-tests test test-sanitizers test-conformance
	@echo ""
	@echo "=================================================================="
	@echo "🎉 ALL VERIFICATION LAYERS (Hygiene, Wiring, Units, Sanitizers, Conformance) PASSED!"
	@echo "=================================================================="

clean:
	rm -rf lib bin dist build src/core/*.o src/ir/*.o src/cv/*.o src/ml/*.o src/hal/*.o src/extras/*.o src/autograd/*.o src/nn/*.o src/transformer/*.o src/gen/*.o src/recon/*.o
	@echo "🧹 Cleaned all build artifacts"

docs:
	@echo "📖 Generating C23 API documentation from headers..."
	python3 scripts/generate_docs.py
	@echo "✅ Documentation generated in web/docs/"

up_docs: docs
	@echo "🌐 Launching Documentation at http://localhost:8080/docs/ ..."
	python3 -m http.server 8080 --directory web & PID=$$!; \
	sleep 1; \
	open http://localhost:8080/docs/; \
	wait $$PID

sync_blog: docs
	@echo "📦 Syncing RCRE web suite & documentation to personal blog..."
	mkdir -p ../personal-blog/blog/receps_blog/static/rcre
	cp -r web/* ../personal-blog/blog/receps_blog/static/rcre/
	@echo "🔨 Building personal blog with Hugo..."
	cd ../personal-blog && make build
	@echo "✅ Synced and built into personal blog at erolrecep.github.io/rcre/!"

help:
	@echo "=================================================================="
	@echo "  RCRE — Recep's Code Run Everywhere: Command Center             "
	@echo "=================================================================="
	@echo "Interactive Operations:"
	@echo "  make up_web_app            Serve educational visualizers at http://localhost:8080"
	@echo "  make up_docs               Serve documentation at http://localhost:8080/docs/"
	@echo "  make webcam_test           Interactive camera test (choose Terminal or GUI window)"
	@echo "  make webcam_test_gui       Launch live webcam edge detection with Native GUI window"
	@echo "  make webcam_test_terminal  Launch live webcam edge detection in Terminal (ASCII)"
	@echo "  make webcam_test_dummy     Launch synthetic animated camera preview"
	@echo "  make gbdt_test             Run 100k-sample GBDT inference benchmark"
	@echo "  make hnsw_test             Run 64-D HNSW vector similarity search benchmark"
	@echo "  make project_lens_test     Run Reverse Image Search (rcre-lens) test suite"
	@echo "  make project_lens_demo     Run Reverse Image Search (rcre-lens) live demo"
	@echo "  make project_facex_test    Run Facial Expression (rcre-facex) verification suite"
	@echo "  make project_facex_demo    Run Facial Expression (rcre-facex) archetype demo"
	@echo "  make project_perf_test     Run Hardware Benchmark (rcre-perf) verification suite"
	@echo "  make project_perf_demo     Run Hardware Benchmark (rcre-perf) live demo"
	@echo "  make project_sr_test       Run Document Super-Resolution (rcre-sr) test suite"
	@echo "  make project_sr_demo       Run Document Super-Resolution (rcre-sr) live demo"
	@echo "  make project_emeans_test   Run e-means Clustering (rcre-emeans) test suite"
	@echo "  make project_emeans_demo   Run e-means Clustering (rcre-emeans) visual ASCII demo"
	@echo "  make project_emeans_bench  Run e-means vs Lloyd benchmark (4krgb & sift100k)"
	@echo "  make project_manifold_test    Run Manifold Learning (rcre-manifold) verification suite"
	@echo "  make project_manifold_demo    Run Manifold Learning (rcre-manifold) 10D ASCII untangling demo"
	@echo "  make project_manifold_animate Run Manifold Interactive Terminal Timeline Animation (UMAP 10D)"
	@echo "  make project_manifold_swiss   Run 3D Swiss Roll Unrolling Terminal Animation"
	@echo "  make project_manifold_pacmap  Run PaCMAP 3-Stage Annealing Terminal Animation"
	@echo "  make project_manifold_san     Run Manifold Learning under ASan + UBSan sanitizers"
	@echo "  make t2i-download             Download SHA-256 verified FLUX.1-schnell GGUF weights"
	@echo "  make t2i-inference            Run local C23 FLUX.1-schnell Text-to-Image (supports PROMPT/WIDTH/HEIGHT/STEPS/SEED/OUT)"
	@echo "  make t2i-serve                Start local FLUX.1-schnell HTTP daemon (127.0.0.1:8090) for playground.html Tier 4"
	@echo "  make t2i-test                 Run FLUX.1-schnell C23 ops, RoPE, Flash-Attention & tokenizer ASan/UBSan tests"
	@echo "  make project_bitnet_demo      Run BitNet b1.58 (rcre-bitnet) parity, GGUF & decode demo"
	@echo "  make project_bitnet_test      Run BitNet b1.58 demo + native STE QAT training smoke test"
	@echo "  make project_bitnet_bench     Run 30-layer BitNet-b1.58-2B-4T projection benchmark"
	@echo "  make project_bitnet_san       Run BitNet b1.58 project under ASan + UBSan sanitizers"
	@echo "  make bench_bitnet             Run core HAL I2_S / TL1 LUT SIMD projection benchmark"
	@echo ""
	@echo "Build & Documentation Targets:"
	@echo "  make prep               Detect OS/Arch/Bitness and prepare build environment"
	@echo "  make all                Build static/shared libraries, dist header & examples"
	@echo "  make dist               Generate single-header amalgamated dist/rcre.h"
	@echo "  make docs               Extract API signatures and build web documentation"
	@echo "  make sync_blog          Sync web suite & docs to erolrecep.github.io via Hugo"
	@echo "  make examples           Compile all standalone examples into bin/"
	@echo "  make bench              Run hardware acceleration GEMM benchmark"
	@echo "  make bench-regression   Run multi-arch regression benchmark (median/p99 + CI floor gate)"
	@echo "  make profile            Run telemetry profiler workload (CPU, RAM, storage, Perfetto trace)"
	@echo "  make clean              Remove all build artifacts and libraries"
	@echo ""
	@echo "Verification & Quality Gates:"
	@echo "  make test               Run full unit test suite (all discovered tests)"
	@echo "  make audit-tests        Verify every tests/test_*.c is wired into a gate"
	@echo "  make test-portable      Verify amalgamated dist/rcre.h standalone portability"
	@echo "  make test-sanitizers    Run AddressSanitizer & UndefinedBehaviorSanitizer"
	@echo "  make lint-hygiene       Enforce 3-tier naming hygiene policy (zero Tier A brands)"
	@echo "  make test-conformance   Run self-contained C23 mathematical conformance tests"
	@echo "  make test-all           Run all test suites & verification gates"
	@echo "=================================================================="


# ---------------------------------------------------------------------------
# H9: MPI gates
# ---------------------------------------------------------------------------
check-mpi:
	@if test -n "$(MPICC)" && test -n "$(MPIRUN)" && test "$(HAVE_MPI)" = "1"; then \
	    echo "✅ MPI found: $(MPICC) / $(MPIRUN) (2-process gates enabled)"; \
	else \
	    echo "ℹ️  MPI not found (mpicc+mpirun required) — 2-process gates skip clean;"; \
	    echo "   the loopback backend is the conformance oracle (docs/hpc.md 13)."; \
	fi

test-mpi2: check-mpi
ifeq ($(HAVE_MPI),1)
	@echo "🌐 Building + running the 2-process distributed gates (mpirun -np 2)..."
	$(MPICC) $(CFLAGS) $(MPI_CFLAGS) $(filter-out src/core/zarr_zstd.c,$(SRCS)) $(GPU_STUB_SRC) tests/test_mpi2.c -lm -lpthread -o bin/test_mpi2
	$(MPIRUN) -np 2 bin/test_mpi2
else
	@echo "🌐 Skipping 2-process gates (no MPI) — loopback oracle covers the data paths."
endif

# ---------------------------------------------------------------------------
# H9: benchmark (256^3 bit-reproducible run + dist ops + FFT bars)
# ---------------------------------------------------------------------------
bin/bench_h9: benchmarks/bench_h9.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $< $(LIB) -lm -lpthread -o $@

bench_h9: bin/bench_h9
	@echo "📊 RCRE H9 benchmark (2.6.0)..."
	@bin/bench_h9

# ---------------------------------------------------------------------------
# Text-to-Image Inference & Commercial QLoRA Fine-Tuning (FLUX.1-schnell)
# ---------------------------------------------------------------------------
T2I_PROMPT       ?= $(if $(filter command line,$(origin PROMPT)),$(PROMPT),a cinematic golden sunset over the Bosphorus in Istanbul with sailboats and warm glowing clouds, ultra detailed photography)
T2I_CONTROL      ?= $(if $(filter command line,$(origin CONTROL)),$(CONTROL),a red vintage tram crossing a quiet cobblestone street in Lisbon)
T2I_WIDTH        ?= $(if $(filter command line,$(origin WIDTH)),$(WIDTH),512)
T2I_HEIGHT       ?= $(if $(filter command line,$(origin HEIGHT)),$(HEIGHT),512)
T2I_STEPS        ?= $(if $(filter command line,$(origin STEPS)),$(STEPS),4)
T2I_T5_LEN       ?= $(if $(filter command line,$(origin T5_LEN)),$(T5_LEN),256)
T2I_SEED         ?= $(if $(filter command line,$(origin SEED)),$(SEED),42)
T2I_OUT          ?= $(if $(filter command line,$(origin OUT)),$(OUT),flux_out.png)
T2I_PORT         ?= $(if $(filter command line,$(origin PORT)),$(PORT),8090)
T2I_MODEL_DIR    ?= $(if $(filter command line,$(origin MODEL_DIR)),$(MODEL_DIR),$(HOME)/.cache/rcre/models/flux1-schnell)
T2I_LORA_DIR     ?= $(if $(filter command line,$(origin LORA_DIR)),$(LORA_DIR),$(HOME)/.cache/rcre/loras)
T2I_LORA         ?= $(if $(filter command line,$(origin LORA)),$(LORA),)
T2I_DATASET      ?= $(if $(filter command line,$(origin DATASET)),$(DATASET),$(HOME)/.cache/rcre/datasets/dog-example)
T2I_CACHE        ?= $(if $(filter command line,$(origin CACHE)),$(CACHE),$(HOME)/.cache/rcre/datasets/dog-example.rcache)
T2I_OUT_LORA     ?= $(if $(filter command line,$(origin OUT_LORA)),$(OUT_LORA),$(T2I_LORA_DIR)/sks_dog.rlora)
T2I_OUT_ST       ?= $(if $(filter command line,$(origin OUT_ST)),$(OUT_ST),$(T2I_LORA_DIR)/sks_dog.safetensors)
T2I_RANK         ?= $(if $(filter command line,$(origin RANK)),$(RANK),8)
T2I_ALPHA        ?= $(if $(filter command line,$(origin ALPHA)),$(ALPHA),$(T2I_RANK))
T2I_PRESET       ?= $(if $(filter command line,$(origin PRESET)),$(PRESET),attn)
T2I_TRAIN_STEPS  ?= $(if $(filter command line,$(origin TRAIN_STEPS)),$(TRAIN_STEPS),60)
T2I_GRAD_ACCUM   ?= $(if $(filter command line,$(origin GRAD_ACCUM)),$(GRAD_ACCUM),1)
T2I_LR           ?= $(if $(filter command line,$(origin LR)),$(LR),1e-4)
T2I_WARMUP       ?= $(if $(filter command line,$(origin WARMUP)),$(WARMUP),5)
T2I_TRIGGER      ?= $(if $(filter command line,$(origin TRIGGER)),$(TRIGGER),sks dog)

.PHONY: t2i-download t2i-dataset t2i-build t2i-inference t2i-cache t2i-finetune t2i-eval t2i-serve t2i-test t2i-lora-test

t2i-download:
	@python3 scripts/download_flux_schnell.py --dir "$(T2I_MODEL_DIR)"

t2i-dataset:
	@python3 scripts/download_t2i_dataset.py --out "$(T2I_DATASET)" --trigger "$(T2I_TRIGGER)"

t2i-build: $(LIB)
	@$(MAKE) -C projects/rcre_imagine all

t2i-inference: t2i-build
	@if [ ! -f "$(T2I_MODEL_DIR)/flux1-schnell-Q4_0.gguf" ]; then \
	    echo "❌ FLUX.1-schnell weights not found in $(T2I_MODEL_DIR)"; \
	    echo "   Run 'make t2i-download' first (downloads SHA-256 verified Apache-2.0 GGUF files)."; \
	    exit 1; \
	fi
	@LORA_ARGS=""; \
	for spec in $(T2I_LORA); do LORA_ARGS="$$LORA_ARGS --lora $$spec"; done; \
	./projects/rcre_imagine/rcre-imagine \
	    --model-dir "$(T2I_MODEL_DIR)" \
	    --prompt "$(T2I_PROMPT)" \
	    --width $(T2I_WIDTH) \
	    --height $(T2I_HEIGHT) \
	    --steps $(T2I_STEPS) \
	    --seed $(T2I_SEED) \
	    $$LORA_ARGS \
	    --out "$(T2I_OUT)"

t2i-cache: t2i-build
	@mkdir -p "$(dir $(T2I_CACHE))"
	./projects/rcre_imagine/rcre-imagine \
	    --model-dir "$(T2I_MODEL_DIR)" \
	    --cache-dataset "$(T2I_DATASET)" \
	    --cache-out "$(T2I_CACHE)" \
	    --width $(T2I_WIDTH) \
	    --height $(T2I_HEIGHT) \
	    --t5-len $(T2I_T5_LEN)

t2i-finetune: t2i-build
	@mkdir -p "$(T2I_LORA_DIR)" "$(dir $(T2I_OUT_LORA))"
	./projects/rcre_imagine/rcre-imagine \
	    --model-dir "$(T2I_MODEL_DIR)" \
	    --train-lora "$(T2I_CACHE)" \
	    --out-lora "$(T2I_OUT_LORA)" \
	    --out-safetensors "$(T2I_OUT_ST)" \
	    --rank $(T2I_RANK) \
	    --alpha $(T2I_ALPHA) \
	    --preset $(T2I_PRESET) \
	    --train-steps $(T2I_TRAIN_STEPS) \
	    --grad-accum $(T2I_GRAD_ACCUM) \
	    --lr $(T2I_LR) \
	    --warmup $(T2I_WARMUP) \
	    --trigger "$(T2I_TRIGGER)" \
	    --seed $(T2I_SEED)

t2i-eval: t2i-build
	./projects/rcre_imagine/rcre-imagine \
	    --model-dir "$(T2I_MODEL_DIR)" \
	    --eval-ab \
	    --lora "$(if $(T2I_LORA),$(T2I_LORA),$(T2I_OUT_LORA):1.0)" \
	    --prompt "$(if $(filter command line,$(origin PROMPT)),$(PROMPT),a photo of $(T2I_TRIGGER) sitting in a cozy Parisian cafe, golden hour photography)" \
	    --control-prompt "$(T2I_CONTROL)" \
	    --width $(T2I_WIDTH) \
	    --height $(T2I_HEIGHT) \
	    --steps $(T2I_STEPS) \
	    --seed $(T2I_SEED) \
	    --out "$(if $(filter command line,$(origin OUT)),$(OUT),flux_ab_eval.png)"

t2i-serve: t2i-build
	@if [ ! -f "$(T2I_MODEL_DIR)/flux1-schnell-Q4_0.gguf" ]; then \
	    echo "❌ FLUX.1-schnell weights not found in $(T2I_MODEL_DIR)"; \
	    echo "   Run 'make t2i-download' first."; \
	    exit 1; \
	fi
	@mkdir -p "$(T2I_LORA_DIR)"
	./projects/rcre_imagine/rcre-imagine \
	    --model-dir "$(T2I_MODEL_DIR)" \
	    --lora-dir "$(T2I_LORA_DIR)" \
	    --serve $(T2I_PORT)

t2i-lora-test:
	@mkdir -p bin
	$(CC) -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	    -Iinclude -Isrc/core -Isrc/gen -Itests \
	    tests/test_flux_lora.c src/gen/flux_ops.c src/gen/flux_lora.c src/gen/flux_train.c \
	    $(if $(filter Darwin,$(UNAME_S)),src/extras/gpu_metal.m,src/extras/gpu_stub.c) src/extras/gpu_ctx.c \
	    src/core/arena.c src/core/tensor.c src/core/linalg.c src/core/krylov.c src/core/rng.c src/core/io.c src/core/str.c src/core/slice.c \
	    src/core/threadpool.c src/core/prof.c \
	    src/transformer/llm.c src/transformer/gguf.c src/transformer/nn.c \
	    src/hal/cpu_probe.c src/hal/hal_dispatch.c src/hal/kernels_scalar.c src/hal/kernels_neon.c \
	    src/hal/kernels_avx2.c src/hal/kernels_avx512.c src/hal/kernels_wasm.c \
	    $(if $(filter Darwin,$(UNAME_S)),-fobjc-arc -framework Metal -framework MetalPerformanceShaders -framework Foundation,) \
	    -lm -lpthread -o bin/test_flux_lora
	./bin/test_flux_lora

t2i-test: t2i-lora-test
	@mkdir -p bin
	$(CC) -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	    -Iinclude -Isrc/core -Isrc/gen -Itests \
	    tests/test_flux.c src/gen/flux_ops.c src/gen/flux_tokenizers.c src/gen/flux_lora.c \
	    $(if $(filter Darwin,$(UNAME_S)),src/extras/gpu_metal.m,src/extras/gpu_stub.c) src/extras/gpu_ctx.c \
	    src/core/arena.c src/core/tensor.c src/core/linalg.c src/core/krylov.c src/core/rng.c src/core/io.c src/core/str.c src/core/slice.c \
	    src/core/threadpool.c src/core/prof.c \
	    src/transformer/llm.c src/transformer/gguf.c src/transformer/nn.c \
	    src/hal/cpu_probe.c src/hal/hal_dispatch.c src/hal/kernels_scalar.c src/hal/kernels_neon.c \
	    src/hal/kernels_avx2.c src/hal/kernels_avx512.c src/hal/kernels_wasm.c \
	    $(if $(filter Darwin,$(UNAME_S)),-fobjc-arc -framework Metal -framework MetalPerformanceShaders -framework Foundation,) \
	    -lm -lpthread -o bin/test_flux
	./bin/test_flux

# ==============================================================================
# RCRE Native Qwen4 Inference Engine (projects/inference-engine)
# ==============================================================================
INFER_MODEL_DIR ?= $(HOME)/models/qwen4-35b-a3b-q4
INFER_PORT      ?= 8088
INFER_PROMPT    ?= Explain how Mixture-of-Experts and Gated DeltaNet reduce LLM memory bandwidth on Apple Silicon.
INFER_MAX_TOK   ?= 256
INFER_EFFORT    ?= off

.PHONY: infer-build infer-serve infer-prompt infer-bench

infer-build: $(STATIC_LIB)
	$(MAKE) -C projects/inference-engine

infer-serve: infer-build
	./projects/inference-engine/rcre-infer \
	    --model-dir "$(INFER_MODEL_DIR)" \
	    --web-dir projects/inference-engine/web \
	    --serve $(INFER_PORT)

infer-prompt: infer-build
	./projects/inference-engine/rcre-infer \
	    --model-dir "$(INFER_MODEL_DIR)" \
	    --effort $(INFER_EFFORT) \
	    --max-tokens $(INFER_MAX_TOK) \
	    --prompt "$(INFER_PROMPT)"

infer-bench: infer-build
	./projects/inference-engine/rcre-infer --model-dir "$(INFER_MODEL_DIR)" --bench

# ==============================================================================
# RCRE N-Queens Bitboard & Backtracking Visualizer (projects/rcre_nqueens)
# ==============================================================================
.PHONY: nqueens-build nqueens-test nqueens-wasm

nqueens-build:
	$(MAKE) -C projects/rcre_nqueens all

nqueens-test:
	$(MAKE) -C projects/rcre_nqueens test

nqueens-wasm:
	bash scripts/build_wasm_nqueens.sh

# ==============================================================================
# RCRE-Img: Zero-Dependency C23 Image Engine, CLI & WASM Studio
# ==============================================================================
.PHONY: project_img_build project_img_delegates project_img_test project_img_san project_img_bench project_img_wasm project_img_clean

project_img_build: $(LIB)
	$(MAKE) -C projects/rcre_img all

project_img_delegates: $(LIB)
	$(MAKE) -C projects/rcre_img delegates

project_img_test: $(LIB)
	$(MAKE) -C projects/rcre_img test

project_img_san: $(LIB)
	$(MAKE) -C projects/rcre_img san

project_img_bench: $(LIB)
	$(MAKE) -C projects/rcre_img bench

project_img_wasm:
	$(MAKE) -C projects/rcre_img wasm

project_img_clean:
	$(MAKE) -C projects/rcre_img clean
