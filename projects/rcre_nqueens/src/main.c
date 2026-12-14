/**
 * @file main.c
 * @brief Native ISO C23 CLI & benchmark runner for RCRE N-Queens.
 */

#include "rcre_nqueens.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void print_board(const uint8_t* sol, uint32_t n) {
    for (uint32_t r = 0U; r < n; ++r) {
        printf("  ");
        for (uint32_t c = 0U; c < n; ++c) {
            printf("%c ", (sol[r] == c) ? 'Q' : '.');
        }
        putchar('\n');
    }
}

int main(int argc, char** argv) {
    uint32_t n = 8U;
    RCRE_NQ_Algo algo = RCRE_NQ_ALGO_BITMASK;
    bool run_bench = false;
    bool print_first = true;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            n = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--algo") == 0 && i + 1 < argc) {
            const char* a = argv[++i];
            if (strcmp(a, "naive") == 0) algo = RCRE_NQ_ALGO_NAIVE;
            else if (strcmp(a, "symmetry") == 0) algo = RCRE_NQ_ALGO_SYMMETRY;
            else algo = RCRE_NQ_ALGO_BITMASK;
        } else if (strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        } else if (strcmp(argv[i], "--no-board") == 0) {
            print_first = false;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: rcre-nqueens [--n 4..16] [--algo naive|bitmask|symmetry] [--bench] [--no-board]\n");
            return 0;
        }
    }

    if (run_bench) {
        double t0 = now_ms();
        RCRE_NQ_BenchResult rn = (n <= 12U) ? rcre_nq_bench_naive(n) : (RCRE_NQ_BenchResult){0};
        double t1 = now_ms();
        RCRE_NQ_BenchResult rb = rcre_nq_bench_bitmask(n);
        double t2 = now_ms();
        RCRE_NQ_BenchResult rs = rcre_nq_bench_symmetry(n);
        double t3 = now_ms();

        printf("RCRE N-Queens Benchmark (N=%u)\n", n);
        if (n <= 12U) {
            printf("  Naive 2D Scan : %10llu sol | %10llu nodes | %10llu checks | %7.3f ms\n",
                   (unsigned long long)rn.solutions, (unsigned long long)rn.nodes,
                   (unsigned long long)rn.conflict_checks, t1 - t0);
        }
        printf("  Bitmask O(1)  : %10llu sol | %10llu nodes | %10llu checks | %7.3f ms\n",
               (unsigned long long)rb.solutions, (unsigned long long)rb.nodes,
               (unsigned long long)rb.conflict_checks, t2 - t1);
        printf("  Symmetry Bitb : %10llu sol | %10llu nodes | %10llu checks | %7.3f ms\n",
               (unsigned long long)rs.solutions, (unsigned long long)rs.nodes,
               (unsigned long long)rs.conflict_checks, t3 - t2);
        return 0;
    }

    RCRE_NQ_State st;
    rcre_nq_init(&st, n, algo);
    double t0 = now_ms();
    rcre_nq_run_steps(&st, 100000000U, false);
    double t1 = now_ms();

    const char* name = (algo == RCRE_NQ_ALGO_NAIVE) ? "Naive 2D Scan"
                       : (algo == RCRE_NQ_ALGO_SYMMETRY) ? "Symmetry Bitboard"
                                                         : "Bitmask O(1)";
    printf("RCRE N-Queens (%s, N=%u, elapsed=%.2f ms)\n", name, st.n, t1 - t0);
    printf("  Solutions: %llu (Fundamental D4 unique: %llu)\n",
           (unsigned long long)st.solutions_found, (unsigned long long)st.fundamental_found);
    printf("  Nodes: %llu | Backtracks: %llu | Conflict checks: %llu | Max depth: %u\n",
           (unsigned long long)st.nodes_visited, (unsigned long long)st.backtracks,
           (unsigned long long)st.conflict_checks, st.max_depth);

    if (print_first && st.stored_count > 0U) {
        printf("\nFirst solution (stored %u):\n", st.stored_count);
        print_board(st.solutions, st.n);
    }
    return 0;
}
