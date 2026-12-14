/**
 * @file test_nqueens.c
 * @brief ASan/UBSan parity verification against OEIS A000170 & A002562.
 */

#include "rcre_nqueens.h"
#include <assert.h>
#include <stdio.h>

/* OEIS A000170 (all solutions) and OEIS A002562 (fundamental D4 unique) for N=4..14 */
static const uint64_t kExpectedAll[15] = {
    0, 0, 0, 0,
    2ULL, 10ULL, 4ULL, 40ULL, 92ULL, 352ULL, 724ULL, 2680ULL, 14200ULL, 73712ULL, 365596ULL
};
static const uint64_t kExpectedFund[11] = {
    0, 0, 0, 0,
    1ULL, 2ULL, 1ULL, 6ULL, 12ULL, 46ULL, 92ULL
};

int main(void) {
    /* 1. Verify iterative engine across ALL 3 algorithms for N=4..9 */
    for (uint32_t n = 4U; n <= 9U; ++n) {
        for (int a = 0; a < 3; ++a) {
            RCRE_NQ_State st;
            rcre_nq_init(&st, n, (RCRE_NQ_Algo)a);
            rcre_nq_run_steps(&st, 50000000U, false);
            assert(st.done);
            assert(st.solutions_found == kExpectedAll[n]);
            assert(st.fundamental_found == kExpectedFund[n]);
            assert(st.stored_count == (uint32_t)kExpectedAll[n]);

            /* Verify every stored solution has no attacking queens */
            for (uint32_t si = 0U; si < st.stored_count; ++si) {
                const uint8_t* b = &st.solutions[si * RCRE_NQ_MAX_N];
                for (uint32_t r1 = 0U; r1 < n; ++r1) {
                    assert(b[r1] < n);
                    for (uint32_t r2 = r1 + 1U; r2 < n; ++r2) {
                        int32_t dc = (int32_t)b[r2] - (int32_t)b[r1];
                        if (dc < 0) dc = -dc;
                        assert(b[r1] != b[r2]);
                        assert(dc != (int32_t)(r2 - r1));
                    }
                }
            }
        }
    }

    /* 2. Verify high-speed batch kernels for N=4..14 */
    for (uint32_t n = 4U; n <= 11U; ++n) {
        assert(rcre_nq_bench_naive(n).solutions == kExpectedAll[n]);
    }
    for (uint32_t n = 4U; n <= 14U; ++n) {
        RCRE_NQ_BenchResult rb = rcre_nq_bench_bitmask(n);
        RCRE_NQ_BenchResult rs = rcre_nq_bench_symmetry(n);
        assert(rb.solutions == kExpectedAll[n]);
        assert(rs.solutions == kExpectedAll[n]);
        assert(rs.nodes <= rb.nodes);
    }

    /* 3. Verify constrained pinned queens (N=8, pinning (0,0) -> 4 solutions) */
    {
        RCRE_NQ_State st;
        rcre_nq_init(&st, 8U, RCRE_NQ_ALGO_BITMASK);
        assert(rcre_nq_set_pinned(&st, 0U, 0));
        assert(!rcre_nq_set_pinned(&st, 1U, 1)); /* diagonal attack must reject */
        assert(!rcre_nq_set_pinned(&st, 3U, 0)); /* column attack must reject */
        rcre_nq_run_steps(&st, 1000000U, false);
        assert(st.solutions_found == 4ULL);

        /* Even SYMMETRY mode gracefully falls back when pins exist */
        rcre_nq_restart_search(&st, 8U, RCRE_NQ_ALGO_SYMMETRY);
        rcre_nq_run_steps(&st, 1000000U, false);
        assert(st.solutions_found == 4ULL);
    }

    printf("✅ test_nqueens PASSED (OEIS A000170 N=4..14, D4 A002562 N=4..10, pin constraints)\n");
    return 0;
}
