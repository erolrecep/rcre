CC       ?= clang
CFLAGS   := -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -I../include -I../../../include
SAN_FL   := -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -I../include -I../../../include
ifeq ($(shell uname -s),Linux)
    CFLAGS += -D_GNU_SOURCE
    SAN_FL += -D_GNU_SOURCE
endif
RCRE_LIB := ../../../lib/librcre.a
LDFLAGS  := $(RCRE_LIB) -lm -lpthread

RM_SRCS := ../src/rm_image.c ../src/rm_simd.c ../src/rm_ops_color.c ../src/rm_ops_filter.c \
           ../src/rm_ops_geom.c ../src/rm_ops_palette.c ../src/rm_pipeline.c ../src/rm_codec.c \
           ../src/rm_exif.c ../src/rm_qr.c ../src/rm_caption.c ../src/rm_display.c

.PHONY: all native san run-native gui clean

all: native

native: bin/photo_pack

bin/photo_pack: photo_pack.c $(RM_SRCS) $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) $(RM_SRCS) photo_pack.c $(LDFLAGS) -o $@
	@echo "✅ Built bin/photo_pack"

san: $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(SAN_FL) $(RM_SRCS) photo_pack.c $(LDFLAGS) -o bin/photo_pack_san
	./bin/photo_pack_san --sample /tmp/rm_tut_san
	@rm -rf /tmp/rm_tut_san

run-native: native
	./bin/photo_pack --sample out_demo

gui:
	@echo "Serving RCRE-Magick Photo Pack Studio at http://localhost:8090/tutorial_app/gui/"
	python3 -m http.server 8090 --directory ..

clean:
	rm -rf bin out_demo
