CC = cc
CFLAGS = -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -I../../include
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIBS = ../../lib/librcre.a -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Cocoa -framework AVFoundation -framework CoreVideo -framework CoreMedia -lm -lpthread
else
    LIBS = ../../lib/librcre.a -lm -lpthread
endif

.PHONY: all clean

all: rcre-imagine

rcre-imagine: main.c ../../lib/librcre.a
	$(CC) $(CFLAGS) main.c $(LIBS) -o $@

clean:
	rm -f rcre-imagine flux_out.png
