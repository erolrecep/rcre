/**
 * @file nqueens_wasm.c
 * @brief Thin Emscripten WASM bridge over RCRE's zero-malloc C23 N-Queens engine.
 */

#include "rcre_nqueens.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define NQ_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define NQ_EXPORT
#endif

static RCRE_NQ_State g_nq;
static RCRE_NQ_BenchResult g_bench;

NQ_EXPORT void nq_init(uint32_t n, uint32_t algo) {
    rcre_nq_init(&g_nq, n, (RCRE_NQ_Algo)algo);
}

NQ_EXPORT void nq_restart(uint32_t n, uint32_t algo) {
    rcre_nq_restart_search(&g_nq, n, (RCRE_NQ_Algo)algo);
}

NQ_EXPORT int32_t nq_set_pinned(uint32_t row, int32_t col) {
    return rcre_nq_set_pinned(&g_nq, row, col) ? 1 : 0;
}

NQ_EXPORT void nq_clear_pinned(void) {
    rcre_nq_clear_pinned(&g_nq);
}

NQ_EXPORT int32_t nq_step(void) {
    return rcre_nq_step(&g_nq) ? 1 : 0;
}

NQ_EXPORT uint32_t nq_run_steps(uint32_t max_steps, int32_t stop_on_solution) {
    return rcre_nq_run_steps(&g_nq, max_steps, stop_on_solution != 0);
}

NQ_EXPORT int32_t* nq_get_queens_ptr(void) {
    return g_nq.queens;
}

NQ_EXPORT int32_t* nq_get_pinned_ptr(void) {
    return g_nq.pinned;
}

NQ_EXPORT uint8_t* nq_get_solutions_ptr(void) {
    return g_nq.solutions;
}

NQ_EXPORT uint8_t* nq_get_fundamental_ptr(void) {
    return g_nq.is_fundamental;
}

NQ_EXPORT uint32_t nq_get_stored_count(void) {
    return g_nq.stored_count;
}

NQ_EXPORT uint32_t nq_get_n(void) {
    return g_nq.n;
}

NQ_EXPORT int32_t nq_is_done(void) {
    return g_nq.done ? 1 : 0;
}

NQ_EXPORT int32_t nq_get_reg(uint32_t idx) {
    switch (idx) {
        case 0U:  return (int32_t)g_nq.reg_cols;
        case 1U:  return (int32_t)g_nq.reg_ld;
        case 2U:  return (int32_t)g_nq.reg_rd;
        case 3U:  return (int32_t)g_nq.reg_attacked;
        case 4U:  return (int32_t)g_nq.reg_safe;
        case 5U:  return (int32_t)g_nq.reg_next_bit;
        case 6U:  return (int32_t)g_nq.cur_depth;
        case 7U:  return (int32_t)g_nq.last_event;
        case 8U:  return g_nq.evt_row;
        case 9U:  return g_nq.evt_col;
        case 10U: return g_nq.conflict_row;
        case 11U: return g_nq.conflict_col;
        case 12U: return (int32_t)g_nq.cur_depth;
        case 13U: return (int32_t)g_nq.max_depth;
        case 14U: return g_nq.has_pins ? 1 : 0;
        case 15U: return (int32_t)g_nq.sym_odd_phase;
        default:  return 0;
    }
}

NQ_EXPORT double nq_get_metric(uint32_t idx) {
    switch (idx) {
        case 0U: return (double)g_nq.nodes_visited;
        case 1U: return (double)g_nq.backtracks;
        case 2U: return (double)g_nq.conflict_checks;
        case 3U: return (double)g_nq.solutions_found;
        case 4U: return (double)g_nq.fundamental_found;
        default: return 0.0;
    }
}

NQ_EXPORT void nq_bench_algo(uint32_t n, uint32_t algo) {
    if (algo == RCRE_NQ_ALGO_NAIVE) g_bench = rcre_nq_bench_naive(n);
    else if (algo == RCRE_NQ_ALGO_SYMMETRY) g_bench = rcre_nq_bench_symmetry(n);
    else g_bench = rcre_nq_bench_bitmask(n);
}

NQ_EXPORT double nq_get_bench_metric(uint32_t idx) {
    switch (idx) {
        case 0U: return (double)g_bench.solutions;
        case 1U: return (double)g_bench.nodes;
        case 2U: return (double)g_bench.backtracks;
        case 3U: return (double)g_bench.conflict_checks;
        default: return 0.0;
    }
}
