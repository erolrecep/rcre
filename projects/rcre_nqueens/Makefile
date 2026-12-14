CC ?= clang
CFLAGS = -std=c2x -Wall -Wextra -Wpedantic -O3 -ffp-contract=off -Iinclude
SAN_FLAGS = -std=c2x -Wall -Wextra -Wpedantic -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude

.PHONY: all test bench clean

all: bin/rcre-nqueens

bin/rcre-nqueens: src/nqueens_core.c src/main.c include/rcre_nqueens.h
	@mkdir -p bin
	$(CC) $(CFLAGS) src/nqueens_core.c src/main.c -o $@

test: tests/test_nqueens.c src/nqueens_core.c include/rcre_nqueens.h
	@mkdir -p bin
	$(CC) $(SAN_FLAGS) src/nqueens_core.c tests/test_nqueens.c -o bin/test_nqueens
	./bin/test_nqueens

bench: bin/rcre-nqueens
	./bin/rcre-nqueens --n 12 --bench

clean:
	rm -rf bin
