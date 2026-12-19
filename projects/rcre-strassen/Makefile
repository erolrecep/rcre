CC       ?= clang
CFLAGS   := -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -Iinclude -I../../include
SAN_FL   := -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -Iinclude -I../../include
ifeq ($(shell uname -s),Linux)
    CFLAGS += -D_GNU_SOURCE
    SAN_FL += -D_GNU_SOURCE
endif
RCRE_LIB := ../../lib/librcre.a
LDFLAGS  := $(RCRE_LIB) -lm -lpthread

.PHONY: all test san bench clean

all: bin/bench_strassen

bin/bench_strassen: src/strassen.c src/bench_strassen.c include/rcre_strassen.h $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) src/strassen.c src/bench_strassen.c $(LDFLAGS) -o $@
	@echo "✅ Built bin/bench_strassen"

test: $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) src/strassen.c tests/test_strassen.c $(LDFLAGS) -o bin/test_strassen
	./bin/test_strassen

san: $(RCRE_LIB)
	@mkdir -p bin
	$(CC) $(SAN_FL) src/strassen.c tests/test_strassen.c $(LDFLAGS) -o bin/test_strassen_san
	./bin/test_strassen_san

bench: all
	./bin/bench_strassen

clean:
	rm -rf bin
