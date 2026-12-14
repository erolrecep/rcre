/**
 * @file rcre_nqueens.h
 * @brief Zero-allocation ISO C23 N-Queens Bitboard & Backtracking Engine for RCRE.
 *
 * Designed to compile cleanly both natively (with ASan/UBSan) and to
 * WebAssembly (`rcre_nqueens.wasm`) for the interactive RCRE web visualizer.
 *
 * Zero heap allocations (`malloc`/`free`) are performed anywhere in the solver.
 */

#ifndef RCRE_NQUEENS_H
#define RCRE_NQUEENS_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RCRE_NQ_MIN_N         4U
#define RCRE_NQ_MAX_N         16U
#define RCRE_NQ_MAX_SOLUTIONS 4096U

typedef enum {
    RCRE_NQ_ALGO_NAIVE    = 0, /* 2D row/col/diagonal linear scan O(N) per candidate */
    RCRE_NQ_ALGO_BITMASK  = 1, /* O(1) bitwise register masks (cols, diag_l, diag_r) */
    RCRE_NQ_ALGO_SYMMETRY = 2  /* Mirror-pruned bitboard exploiting D4 symmetry */
} RCRE_NQ_Algo;

typedef enum {
    RCRE_NQ_EVENT_IDLE      = 0,
    RCRE_NQ_EVENT_PROBE     = 1,
    RCRE_NQ_EVENT_CONFLICT  = 2,
    RCRE_NQ_EVENT_PLACE     = 3,
    RCRE_NQ_EVENT_BACKTRACK = 4,
    RCRE_NQ_EVENT_SOLUTION  = 5,
    RCRE_NQ_EVENT_DONE      = 6
} RCRE_NQ_Event;

typedef struct {
    uint64_t solutions;
    uint64_t nodes;
    uint64_t backtracks;
    uint64_t conflict_checks;
} RCRE_NQ_BenchResult;

typedef struct {
    uint32_t     n;
    RCRE_NQ_Algo algo;
    uint32_t     full_mask;
    bool         done;
    bool         has_pins;

    /* Live board placements (-1 = empty) & user-pinned constraints */
    int32_t queens[RCRE_NQ_MAX_N];
    int32_t pinned[RCRE_NQ_MAX_N];

    /* Explicit iterative backtracking stack (0 mallocs!) */
    uint32_t stack_cols[RCRE_NQ_MAX_N];
    uint32_t stack_ld[RCRE_NQ_MAX_N];
    uint32_t stack_rd[RCRE_NQ_MAX_N];
    uint32_t stack_avail[RCRE_NQ_MAX_N];
    bool     row_init[RCRE_NQ_MAX_N];
    int32_t  next_col[RCRE_NQ_MAX_N];
    bool     pending_unwind;
    uint32_t sym_odd_phase; /* 0 = col0 < n/2, 1 = odd-N col0 == n/2 & col1 < n/2 */

    /* Live CPU bitboard register mirrors for web inspection */
    uint32_t reg_cols;
    uint32_t reg_ld;
    uint32_t reg_rd;
    uint32_t reg_attacked;
    uint32_t reg_safe;
    uint32_t reg_next_bit;

    /* Last visual step event */
    RCRE_NQ_Event last_event;
    int32_t       evt_row;
    int32_t       evt_col;
    int32_t       conflict_row;
    int32_t       conflict_col;

    /* Live search telemetry */
    uint64_t nodes_visited;
    uint64_t backtracks;
    uint64_t conflict_checks;
    uint64_t solutions_found;
    uint64_t fundamental_found;
    uint32_t cur_depth;
    uint32_t max_depth;

    /* Capped solution gallery buffer */
    uint8_t  solutions[RCRE_NQ_MAX_SOLUTIONS * RCRE_NQ_MAX_N];
    uint8_t  is_fundamental[RCRE_NQ_MAX_SOLUTIONS];
    uint32_t stored_count;
} RCRE_NQ_State;

/** Initialize/reset solver state (clears pins too). */
void rcre_nq_init(RCRE_NQ_State* s, uint32_t n, RCRE_NQ_Algo algo);

/** Restart search while preserving existing pinned[row] constraints. */
void rcre_nq_restart_search(RCRE_NQ_State* s, uint32_t n, RCRE_NQ_Algo algo);

/** Toggle or set a user-pinned queen at (row, col). col < 0 clears pin on row.
 *  Returns false if (row, col) conflicts with another pinned queen. */
bool rcre_nq_set_pinned(RCRE_NQ_State* s, uint32_t row, int32_t col);

/** Clear all user-pinned constraints and restart search. */
void rcre_nq_clear_pinned(RCRE_NQ_State* s);

/** Advance solver by exactly one atomic visual step. Returns false if already DONE. */
bool rcre_nq_step(RCRE_NQ_State* s);

/** Advance up to max_steps atomic steps, optionally stopping immediately on SOLUTION.
 *  Returns the number of steps actually executed. */
uint32_t rcre_nq_run_steps(RCRE_NQ_State* s, uint32_t max_steps, bool stop_on_solution);

/** Check if solution array sol[0..n-1] is lexicographically minimal under all 8 D4 symmetries. */
bool rcre_nq_is_canonical_fundamental(const uint8_t* sol, uint32_t n);

/** Fast uninstrumented batch benchmark kernels (all solutions counted for N=4..16). */
RCRE_NQ_BenchResult rcre_nq_bench_naive(uint32_t n);
RCRE_NQ_BenchResult rcre_nq_bench_bitmask(uint32_t n);
RCRE_NQ_BenchResult rcre_nq_bench_symmetry(uint32_t n);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_NQUEENS_H */
