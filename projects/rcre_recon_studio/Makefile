CC ?= clang
CFLAGS ?= -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -I../../include
SAN_FLAGS ?= -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -I../../include

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    EXTRA_LDFLAGS = -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation -framework Cocoa -framework Metal -framework MetalPerformanceShaders
else
    EXTRA_LDFLAGS =
endif

LIB = ../../lib/librcre.a
ASAN_LIB = ../../lib/librcre_asan.a
ASAN_GPU_OBJ = ../../build/asan/src/extras/gpu_stub.o

.PHONY: all demo test san clean

all: bin/rcre_recon_studio

bin/rcre_recon_studio: src/main.c $(LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) src/main.c $(LIB) $(EXTRA_LDFLAGS) -lm -lpthread -o $@
	@echo "✅ Built $@"

demo: all
	./bin/rcre_recon_studio

test: all
	./bin/rcre_recon_studio --verify

san: $(ASAN_LIB) $(ASAN_GPU_OBJ)
	@mkdir -p bin
	$(CC) $(SAN_FLAGS) src/main.c $(ASAN_GPU_OBJ) $(ASAN_LIB) -lm -lpthread -o bin/rcre_recon_studio_san
	./bin/rcre_recon_studio_san --verify --quick

clean:
	rm -rf bin
