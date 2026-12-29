# ============================================================================
#  RCRE-GBDT — second-order regularized GBDT gradient boosted trees (built on RCRE)
#  Zero external dependencies. C23. Portable (clang/gcc), M5-friendly.
# ============================================================================

CC      ?= cc
AR      ?= ar
CFLAGS  ?= -std=c2x -O3 -Wall -Wextra
LDFLAGS ?=
LDLIBS  := -lm -lpthread

# RCRE single header: prefer the parent repo's fresh dist, else vendored copy
RCRE_DIR ?= ../../dist
ifeq ($(wildcard $(RCRE_DIR)/rcre.h),)
RCRE_DIR := third_party
endif

INCLUDES := -Iinclude -Isrc -I$(RCRE_DIR)

SRCS := src/gbdt_glue.c \
        src/gbdt_core.c \
        src/gbdt_boost.c \
        src/gbdt_predict.c \
        src/gbdt_io.c \
        src/gbdt_metrics.c

OBJ  := $(SRCS:src/%.c=obj/%.o)
LIB  := lib/libgbdt.a
BIN  := bin
TESTS := bin/test_gbdt_proj
BENCH := bin/bench_gbdt
CLI   := bin/gbdt_cli

.PHONY: all clean test bench cli demo

all: $(LIB) $(CLI) $(BENCH) $(TESTS)
	@echo "✅ RCRE-GBDT built (RCRE header: $(RCRE_DIR)/rcre.h)"

$(LIB): $(OBJ)
	@mkdir -p lib
	$(AR) rcs $@ $(OBJ)

obj/%.o: src/%.c include/rcre_gbdt.h src/gbdt_internal.h
	@mkdir -p obj
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(CLI): examples/gbdt_cli.c $(LIB)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

$(BENCH): benchmarks/bench_gbdt.c $(LIB)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

$(TESTS): tests/test_gbdt_proj.c $(LIB)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

test: $(TESTS)
	@$(TESTS)

bench: $(BENCH)
	@$(BENCH)

cli: $(CLI)

demo: $(CLI)
	@$(CLI) demo

clean:
	rm -rf obj lib $(BIN)
