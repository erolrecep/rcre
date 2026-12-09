CC      ?= cc
CFLAGS  := -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -I../../include -Isrc
OBJC_FL := -std=c2x -Wall -Wextra -Wpedantic -Wno-overlength-strings -O3 -fobjc-arc -I../../include -Isrc
LDFLAGS := ../../lib/librcre.a -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Cocoa -framework AVFoundation -framework CoreVideo -framework CoreMedia -lm -lpthread

SRCS_C  := src/safetensors_loader.c src/qwen4_tokenizer.c src/server.c src/main.c
OBJS    := $(SRCS_C:.c=.o) src/qwen4_metal.o

TARGET  := rcre-infer

.PHONY: all clean

all: $(TARGET)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

src/qwen4_metal.o: src/qwen4_metal.m src/qwen4_shaders.h src/qwen4_engine.h src/safetensors_loader.h
	$(CC) $(OBJC_FL) -c $< -o $@

$(TARGET): $(OBJS) ../../lib/librcre.a
	$(CC) $(OBJS) $(LDFLAGS) -o $@
	@echo "✅ Built $(TARGET)"

clean:
	rm -f $(OBJS) $(TARGET)
