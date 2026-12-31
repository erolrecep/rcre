CC      ?= cc
CFLAGS  := -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -I../../include -I../../src/hal -Isrc
OBJC_FL := -std=c2x -Wall -Wextra -Wpedantic -O3 -fobjc-arc -ffp-contract=off -I../../include -I../../src/hal -Isrc
SANFLG  := -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -ffp-contract=off -I../../include -I../../src/hal -Isrc
LDFLAGS := -lm -lpthread

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    EXTRA_LD := -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation -framework Cocoa -framework Metal -framework MetalPerformanceShaders
    CFLAGS   += -DRCRE_BITNET_METAL=1
    MTL_OBJ  := src/bitnet_metal.o
else
    EXTRA_LD :=
    CFLAGS   += -D_GNU_SOURCE -DRCRE_BITNET_METAL=0
    SANFLG   += -D_GNU_SOURCE -DRCRE_BITNET_METAL=0
    MTL_OBJ  :=
endif

HAVE_ZSTD := $(shell $(CC) -E -x c /dev/null -include zstd.h -I/opt/homebrew/include -I/usr/local/include >/dev/null 2>&1 && echo 1)
ifeq ($(HAVE_ZSTD),1)
    ZSTD_OBJ := ../../src/core/zarr_zstd.o
    ZSTD_LD  := -L/opt/homebrew/lib -L/usr/local/lib -lzstd
else
    ZSTD_OBJ :=
    ZSTD_LD  :=
endif

SRCS   := src/bitnet_loader.c src/bitnet_tokenizer.c src/main.c
OBJS   := $(SRCS:.c=.o) $(MTL_OBJ)
TARGET := rcre-bitnet

.PHONY: all build test demo bench bench-e2e san clean

all: build

build: $(TARGET)

%.o: %.c src/bitnet_loader.h src/bitnet_tokenizer.h src/bitnet_metal.h
	$(CC) $(CFLAGS) -c $< -o $@

src/bitnet_metal.o: src/bitnet_metal.m src/bitnet_metal.h src/bitnet_metal_shaders.h
	$(CC) $(OBJC_FL) -DRCRE_BITNET_METAL=1 -c $< -o $@

$(TARGET): $(OBJS) ../../lib/librcre.a
	$(CC) $(OBJS) $(ZSTD_OBJ) ../../lib/librcre.a $(EXTRA_LD) $(ZSTD_LD) $(LDFLAGS) -o $@
	@echo "✅ Built $(TARGET)"

demo: $(TARGET)
	@./$(TARGET) --demo

test: $(TARGET)
	@./$(TARGET) --demo
	@./$(TARGET) --train-qat

bench: $(TARGET)
	@./$(TARGET) --bench

bench-e2e: $(TARGET)
	@./$(TARGET) --model-dir models/bitnet-b1.58-2B-4T --bench-e2e

san:
	$(CC) $(SANFLG) -DRCRE_BITNET_METAL=0 $(SRCS) ../../lib/librcre_asan.a $(LDFLAGS) -o $(TARGET)-asan
	@./$(TARGET)-asan --demo
	@./$(TARGET)-asan --train-qat
	@rm -f $(TARGET)-asan

clean:
	rm -f $(OBJS) $(TARGET) $(TARGET)-asan
