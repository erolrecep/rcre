CC      ?= clang
CFLAGS  := -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -Iinclude -I../../include
SAN_FL  := -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -Iinclude -I../../include
ifeq ($(shell uname -s),Linux)
    CFLAGS += -D_GNU_SOURCE
    SAN_FL += -D_GNU_SOURCE
endif
RCRE_LIB := ../../lib/librcre.a
LDFLAGS := $(RCRE_LIB) -lm -lpthread

# Optional native high-speed delegates (auto-detected via pkg-config)
DEL_CFLAGS  :=
DEL_LDFLAGS :=
PKG_PNG  := $(shell pkg-config --exists libpng 2>/dev/null && echo 1 || echo 0)
PKG_JPG  := $(shell pkg-config --exists libjpeg 2>/dev/null && echo 1 || echo 0)
PKG_TIFF := $(shell pkg-config --exists libtiff-4 2>/dev/null && echo 1 || echo 0)
PKG_WEBP := $(shell pkg-config --exists libwebp 2>/dev/null && echo 1 || echo 0)

ifeq ($(PKG_PNG),1)
    DEL_CFLAGS  += -DRM_WITH_LIBPNG $(shell pkg-config --cflags libpng)
    DEL_LDFLAGS += $(shell pkg-config --libs libpng)
endif
ifeq ($(PKG_JPG),1)
    DEL_CFLAGS  += -DRM_WITH_LIBJPEG $(shell pkg-config --cflags libjpeg)
    DEL_LDFLAGS += $(shell pkg-config --libs libjpeg)
endif
ifeq ($(PKG_TIFF),1)
    DEL_CFLAGS  += -DRM_WITH_LIBTIFF $(shell pkg-config --cflags libtiff-4)
    DEL_LDFLAGS += $(shell pkg-config --libs libtiff-4)
endif
ifeq ($(PKG_WEBP),1)
    DEL_CFLAGS  += -DRM_WITH_LIBWEBP $(shell pkg-config --cflags libwebp)
    DEL_LDFLAGS += $(shell pkg-config --libs libwebp)
endif

LIB_SRCS := src/rm_image.c src/rm_simd.c src/rm_ops_color.c src/rm_ops_filter.c \
            src/rm_ops_geom.c src/rm_ops_palette.c src/rm_pipeline.c src/rm_codec.c \
            src/rm_exif.c src/rm_qr.c src/rm_caption.c src/rm_display.c src/rm_cli.c
LIB_OBJS := $(LIB_SRCS:.c=.o)

TARGET      := bin/rcre-magick
TARGET_FULL := bin/rcre-magick-full

.PHONY: all delegates test san bench wasm clean

all: $(TARGET)

$(LIB_OBJS): %.o: %.c include/rcre_magick.h
	$(CC) $(CFLAGS) -c $< -o $@

$(TARGET): $(LIB_OBJS) src/main.c $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $(LIB_OBJS) src/main.c $(LDFLAGS) -o $@
	@echo "✅ Built $(TARGET) (zero-dependency)"

delegates: $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $(DEL_CFLAGS) $(LIB_SRCS) src/main.c $(RCRE_LIB) $(DEL_LDFLAGS) -lm -lpthread -o $(TARGET_FULL)
	@echo "✅ Built $(TARGET_FULL) (with opt-in delegates)"

test: all
	@mkdir -p bin
	$(CC) $(CFLAGS) $(LIB_SRCS) tests/test_magick_unit.c $(LDFLAGS) -o bin/test_magick_unit
	./bin/test_magick_unit
	$(CC) $(CFLAGS) $(LIB_SRCS) tests/test_gm_conformance.c $(LDFLAGS) -o bin/test_gm_conformance
	./bin/test_gm_conformance

test-delegates: delegates
	@mkdir -p bin
	$(CC) $(CFLAGS) $(DEL_CFLAGS) $(LIB_SRCS) tests/test_magick_unit.c $(RCRE_LIB) $(DEL_LDFLAGS) -lm -lpthread -o bin/test_magick_unit_full
	./bin/test_magick_unit_full

san: $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(SAN_FL) $(LIB_SRCS) tests/test_magick_unit.c $(LDFLAGS) -o bin/test_magick_san
	./bin/test_magick_san

bench: all
	./$(TARGET) bench --size 4k -j 1
	@echo ""
	./$(TARGET) bench --size 4k -j 0

wasm:
	@chmod +x scripts/build_wasm.sh
	@bash scripts/build_wasm.sh

clean:
	rm -rf $(LIB_OBJS) bin
