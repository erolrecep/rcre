/**
 * @file nqueens_core.c
 * @brief Zero-malloc ISO C23 iterative N-Queens solver & D4 symmetry kernels.
 */

#include "rcre_nqueens.h"
#include <string.h>

static uint32_t clamp_n(uint32_t n) {
    if (n < RCRE_NQ_MIN_N) return RCRE_NQ_MIN_N;
    if (n > RCRE_NQ_MAX_N) return RCRE_NQ_MAX_N;
    return n;
}

static uint32_t ctz_u32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(v);
#else
    uint32_t c = 0U;
    while ((v & 1U) == 0U) {
        v >>= 1U;
        c++;
    }
    return c;
#endif
}

bool rcre_nq_is_canonical_fundamental(const uint8_t* sol, uint32_t n) {
    if (!sol || n < 1U || n > RCRE_NQ_MAX_N) return false;
    uint8_t rot[RCRE_NQ_MAX_N];
    uint8_t cur[RCRE_NQ_MAX_N];
    for (uint32_t i = 0U; i < n; ++i) cur[i] = sol[i];

    /* Check all 4 rotations and their horizontal reflections (D4 group = 8 transforms) */
    for (uint32_t r = 0U; r < 4U; ++r) {
        /* 1. Compare current rotation against original sol (skip r==0 identity) */
        if (r > 0U) {
            for (uint32_t i = 0U; i < n; ++i) {
                if (cur[i] < sol[i]) return false;
                if (cur[i] > sol[i]) break;
            }
        }
        /* 2. Compare horizontal reflection (col -> n - 1 - col) against original sol */
        for (uint32_t i = 0U; i < n; ++i) {
            uint8_t refl = (uint8_t)(n - 1U - cur[i]);
            if (refl < sol[i]) return false;
            if (refl > sol[i]) break;
        }
        /* Rotate 90 deg clockwise: row' = col, col' = n - 1 - row */
        if (r < 3U) {
            for (uint32_t i = 0U; i < n; ++i) {
                rot[cur[i]] = (uint8_t)(n - 1U - i);
            }
            for (uint32_t i = 0U; i < n; ++i) cur[i] = rot[i];
        }
    }
    return true;
}

static void refresh_pins_flag(RCRE_NQ_State* s) {
    s->has_pins = false;
    for (uint32_t i = 0U; i < s->n; ++i) {
        if (s->pinned[i] >= (int32_t)s->n) s->pinned[i] = -1;
        if (s->pinned[i] >= 0) s->has_pins = true;
    }
}

static void sync_board_to_depth(RCRE_NQ_State* s, uint32_t depth) {
    for (uint32_t r = depth; r < s->n; ++r) {
        s->queens[r] = s->pinned[r];
    }
}

static void record_single_solution(RCRE_NQ_State* s, const uint8_t* board) {
    bool fund = rcre_nq_is_canonical_fundamental(board, s->n);
    s->solutions_found++;
    if (fund) s->fundamental_found++;
    if (s->stored_count < RCRE_NQ_MAX_SOLUTIONS) {
        uint32_t idx = s->stored_count++;
        memcpy(&s->solutions[idx * RCRE_NQ_MAX_N], board, s->n);
        s->is_fundamental[idx] = fund ? 1U : 0U;
    }
}

static void record_current_solution(RCRE_NQ_State* s, bool emit_mirror) {
    uint8_t board[RCRE_NQ_MAX_N];
    for (uint32_t i = 0U; i < s->n; ++i) {
        board[i] = (uint8_t)s->queens[i];
    }
    record_single_solution(s, board);

    if (emit_mirror && s->n >= 2U) {
        uint8_t mirror[RCRE_NQ_MAX_N];
        for (uint32_t i = 0U; i < s->n; ++i) {
            mirror[i] = (uint8_t)(s->n - 1U - board[i]);
        }
        record_single_solution(s, mirror);
    }
}

static void reset_search_fields(RCRE_NQ_State* s, uint32_t n, RCRE_NQ_Algo algo) {
    s->n = clamp_n(n);
    s->algo = algo;
    s->full_mask = (1U << s->n) - 1U;
    s->done = false;
    s->pending_unwind = false;
    s->sym_odd_phase = 0U;

    memset(s->stack_cols, 0, sizeof(s->stack_cols));
    memset(s->stack_ld, 0, sizeof(s->stack_ld));
    memset(s->stack_rd, 0, sizeof(s->stack_rd));
    memset(s->stack_avail, 0, sizeof(s->stack_avail));
    memset(s->row_init, 0, sizeof(s->row_init));
    for (uint32_t i = 0U; i < RCRE_NQ_MAX_N; ++i) s->next_col[i] = -1;

    refresh_pins_flag(s);
    for (uint32_t i = 0U; i < RCRE_NQ_MAX_N; ++i) {
        s->queens[i] = (i < s->n) ? s->pinned[i] : -1;
    }
    s->next_col[0] = (s->pinned[0] >= 0) ? s->pinned[0] : 0;

    uint32_t safe0 = s->full_mask;
    if (s->pinned[0] >= 0) {
        safe0 = 1U << (uint32_t)s->pinned[0];
    } else if (s->algo == RCRE_NQ_ALGO_SYMMETRY && !s->has_pins) {
        safe0 = (1U << (s->n >> 1U)) - 1U;
    }
    s->reg_cols = 0U;
    s->reg_ld = 0U;
    s->reg_rd = 0U;
    s->reg_attacked = 0U;
    s->reg_safe = safe0;
    s->reg_next_bit = safe0 ? (safe0 & (0U - safe0)) : 0U;

    s->last_event = RCRE_NQ_EVENT_IDLE;
    s->evt_row = -1;
    s->evt_col = -1;
    s->conflict_row = -1;
    s->conflict_col = -1;

    s->nodes_visited = 0ULL;
    s->backtracks = 0ULL;
    s->conflict_checks = 0ULL;
    s->solutions_found = 0ULL;
    s->fundamental_found = 0ULL;
    s->cur_depth = 0U;
    s->max_depth = 0U;
    s->stored_count = 0U;
}

void rcre_nq_init(RCRE_NQ_State* s, uint32_t n, RCRE_NQ_Algo algo) {
    if (!s) return;
    for (uint32_t i = 0U; i < RCRE_NQ_MAX_N; ++i) {
        s->pinned[i] = -1;
        s->queens[i] = -1;
    }
    reset_search_fields(s, n, algo);
}

void rcre_nq_restart_search(RCRE_NQ_State* s, uint32_t n, RCRE_NQ_Algo algo) {
    if (!s) return;
    reset_search_fields(s, n, algo);
}

bool rcre_nq_set_pinned(RCRE_NQ_State* s, uint32_t row, int32_t col) {
    if (!s || row >= s->n || col >= (int32_t)s->n) return false;
    if (col < 0) {
        s->pinned[row] = -1;
        reset_search_fields(s, s->n, s->algo);
        return true;
    }
    /* Check against existing pins on other rows */
    for (uint32_t r = 0U; r < s->n; ++r) {
        if (r == row || s->pinned[r] < 0) continue;
        int32_t c = s->pinned[r];
        int32_t dc = (c > col) ? (c - col) : (col - c);
        int32_t dr = (r > row) ? (int32_t)(r - row) : (int32_t)(row - r);
        if (c == col || dc == dr) return false;
    }
    s->pinned[row] = col;
    reset_search_fields(s, s->n, s->algo);
    return true;
}

void rcre_nq_clear_pinned(RCRE_NQ_State* s) {
    if (!s) return;
    for (uint32_t i = 0U; i < RCRE_NQ_MAX_N; ++i) s->pinned[i] = -1;
    reset_search_fields(s, s->n, s->algo);
}

static void update_naive_regs_for_row(RCRE_NQ_State* s, uint32_t r) {
    uint32_t cols = 0U, ld = 0U, rd = 0U;
    for (uint32_t pr = 0U; pr < r; ++pr) {
        if (s->queens[pr] < 0 || (uint32_t)s->queens[pr] >= s->n) continue;
        uint32_t b = 1U << (uint32_t)s->queens[pr];
        uint32_t dist = r - pr;
        cols |= b;
        if (dist < s->n) {
            ld |= (b << dist) & s->full_mask;
            rd |= (b >> dist);
        }
    }
    s->reg_cols = cols;
    s->reg_ld = ld;
    s->reg_rd = rd;
    s->reg_attacked = (cols | ld | rd) & s->full_mask;
    s->reg_safe = s->full_mask & ~s->reg_attacked;
    s->reg_next_bit = (s->next_col[r] >= 0 && s->next_col[r] < (int32_t)s->n)
                          ? (1U << (uint32_t)s->next_col[r])
                          : 0U;
}

static bool step_naive(RCRE_NQ_State* s) {
    if (s->pending_unwind) {
        s->pending_unwind = false;
        uint32_t r = s->cur_depth;
        s->queens[r] = s->pinned[r];
    }

    uint32_t r = s->cur_depth;
    if (s->next_col[r] < 0) {
        s->next_col[r] = (s->pinned[r] >= 0) ? s->pinned[r] : 0;
    }

    int32_t col = s->next_col[r];
    if (col >= (int32_t)s->n) {
        /* Backtrack */
        s->queens[r] = s->pinned[r];
        s->next_col[r] = -1;
        s->backtracks++;
        s->evt_row = (int32_t)r;
        s->evt_col = -1;
        s->conflict_row = -1;
        s->conflict_col = -1;
        if (r == 0U) {
            s->done = true;
            s->last_event = RCRE_NQ_EVENT_DONE;
            update_naive_regs_for_row(s, 0U);
            return true;
        }
        s->cur_depth = r - 1U;
        s->queens[r - 1U] = s->pinned[r - 1U];
        s->last_event = RCRE_NQ_EVENT_BACKTRACK;
        update_naive_regs_for_row(s, s->cur_depth);
        return true;
    }

    /* Probe candidate (r, col) with O(r) linear conflict scan */
    s->nodes_visited++;
    s->queens[r] = col;
    update_naive_regs_for_row(s, r);
    s->next_col[r] = (s->pinned[r] >= 0) ? (int32_t)s->n : (col + 1);

    for (uint32_t pr = 0U; pr < r; ++pr) {
        s->conflict_checks++;
        int32_t pc = s->queens[pr];
        int32_t dc = (pc > col) ? (pc - col) : (col - pc);
        if (pc == col || dc == (int32_t)(r - pr)) {
            s->last_event = RCRE_NQ_EVENT_CONFLICT;
            s->evt_row = (int32_t)r;
            s->evt_col = col;
            s->conflict_row = (int32_t)pr;
            s->conflict_col = pc;
            return true;
        }
    }

    /* Safe placement! Check leaf vs push next row */
    s->conflict_row = -1;
    s->conflict_col = -1;
    s->evt_row = (int32_t)r;
    s->evt_col = col;

    if (r == s->n - 1U) {
        record_current_solution(s, false);
        s->last_event = RCRE_NQ_EVENT_SOLUTION;
        s->pending_unwind = true;
        return true;
    }

    s->cur_depth = r + 1U;
    if (s->cur_depth > s->max_depth) s->max_depth = s->cur_depth;
    s->next_col[r + 1U] = (s->pinned[r + 1U] >= 0) ? s->pinned[r + 1U] : 0;
    s->last_event = RCRE_NQ_EVENT_PLACE;
    return true;
}

static uint32_t compute_allowed_for_row(const RCRE_NQ_State* s, uint32_t r) {
    uint32_t attacked = (s->stack_cols[r] | s->stack_ld[r] | s->stack_rd[r]) & s->full_mask;
    uint32_t safe = s->full_mask & ~attacked;

    if (s->pinned[r] >= 0) {
        return safe & (1U << (uint32_t)s->pinned[r]);
    }
    if (s->algo == RCRE_NQ_ALGO_SYMMETRY && !s->has_pins) {
        uint32_t half = s->n >> 1U;
        uint32_t half_mask = (1U << half) - 1U;
        if (r == 0U) {
            if (s->sym_odd_phase == 0U) return safe & half_mask;
            return safe & (1U << half);
        }
        if (r == 1U && s->sym_odd_phase == 1U) {
            return safe & half_mask;
        }
    }
    return safe;
}

static bool step_bitmask(RCRE_NQ_State* s) {
    if (s->pending_unwind) {
        s->pending_unwind = false;
        sync_board_to_depth(s, s->cur_depth);
    }

    uint32_t r = s->cur_depth;
    if (!s->row_init[r]) {
        s->stack_avail[r] = compute_allowed_for_row(s, r);
        s->row_init[r] = true;
    }

    uint32_t avail = s->stack_avail[r];
    uint32_t cols = s->stack_cols[r];
    uint32_t ld = s->stack_ld[r];
    uint32_t rd = s->stack_rd[r];
    uint32_t attacked = (cols | ld | rd) & s->full_mask;

    s->reg_cols = cols;
    s->reg_ld = ld;
    s->reg_rd = rd;
    s->reg_attacked = attacked;
    s->reg_safe = avail;
    s->conflict_row = -1;
    s->conflict_col = -1;

    if (avail == 0U) {
        s->reg_next_bit = 0U;
        s->queens[r] = s->pinned[r];
        s->row_init[r] = false;
        s->backtracks++;
        s->evt_row = (int32_t)r;
        s->evt_col = -1;

        if (r == 0U) {
            if (s->algo == RCRE_NQ_ALGO_SYMMETRY && !s->has_pins &&
                (s->n & 1U) != 0U && s->sym_odd_phase == 0U) {
                s->sym_odd_phase = 1U;
                s->last_event = RCRE_NQ_EVENT_BACKTRACK;
                return true;
            }
            s->done = true;
            s->last_event = RCRE_NQ_EVENT_DONE;
            return true;
        }

        s->cur_depth = r - 1U;
        s->queens[r - 1U] = s->pinned[r - 1U];
        s->last_event = RCRE_NQ_EVENT_BACKTRACK;
        return true;
    }

    /* Extract least significant safe bit in O(1) */
    uint32_t bit = avail & (0U - avail);
    uint32_t col = ctz_u32(bit);
    s->stack_avail[r] = avail ^ bit;
    s->reg_next_bit = bit;

    s->nodes_visited++;
    s->conflict_checks++;
    s->queens[r] = (int32_t)col;
    s->evt_row = (int32_t)r;
    s->evt_col = (int32_t)col;

    bool emit_mirror = (s->algo == RCRE_NQ_ALGO_SYMMETRY && !s->has_pins);
    if (r == s->n - 1U) {
        record_current_solution(s, emit_mirror);
        s->last_event = RCRE_NQ_EVENT_SOLUTION;
        s->pending_unwind = true;
        return true;
    }

    s->stack_cols[r + 1U] = cols | bit;
    s->stack_ld[r + 1U] = ((ld | bit) << 1U) & s->full_mask;
    s->stack_rd[r + 1U] = (rd | bit) >> 1U;
    s->cur_depth = r + 1U;
    s->row_init[r + 1U] = false;
    if (s->cur_depth > s->max_depth) s->max_depth = s->cur_depth;
    s->last_event = RCRE_NQ_EVENT_PLACE;
    return true;
}

bool rcre_nq_step(RCRE_NQ_State* s) {
    if (!s || s->done) return false;
    if (s->algo == RCRE_NQ_ALGO_NAIVE) return step_naive(s);
    return step_bitmask(s);
}

uint32_t rcre_nq_run_steps(RCRE_NQ_State* s, uint32_t max_steps, bool stop_on_solution) {
    if (!s || s->done) return 0U;
    uint32_t steps = 0U;
    while (steps < max_steps && !s->done) {
        if (!rcre_nq_step(s)) break;
        steps++;
        if (stop_on_solution && s->last_event == RCRE_NQ_EVENT_SOLUTION) break;
    }
    return steps;
}

/* ========================================================================= */
/* Uninstrumented High-Speed Batch Kernels (Naive vs Bitmask vs Symmetry)    */
/* ========================================================================= */

static void bench_naive_dfs(
    uint32_t n, uint32_t r, int32_t* q, RCRE_NQ_BenchResult* res)
{
    if (r == n) {
        res->solutions++;
        return;
    }
    for (int32_t c = 0; c < (int32_t)n; ++c) {
        res->nodes++;
        bool ok = true;
        for (uint32_t pr = 0U; pr < r; ++pr) {
            res->conflict_checks++;
            int32_t pc = q[pr];
            int32_t dc = (pc > c) ? (pc - c) : (c - pc);
            if (pc == c || dc == (int32_t)(r - pr)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            q[r] = c;
            bench_naive_dfs(n, r + 1U, q, res);
        } else {
            res->backtracks++;
        }
    }
}

RCRE_NQ_BenchResult rcre_nq_bench_naive(uint32_t n) {
    RCRE_NQ_BenchResult res = {0, 0, 0, 0};
    n = clamp_n(n);
    int32_t q[RCRE_NQ_MAX_N];
    for (uint32_t i = 0U; i < n; ++i) q[i] = -1;
    bench_naive_dfs(n, 0U, q, &res);
    return res;
}

static void bench_bitmask_dfs(
    uint32_t n, uint32_t r, uint32_t full,
    uint32_t cols, uint32_t ld, uint32_t rd,
    RCRE_NQ_BenchResult* res)
{
    if (r == n) {
        res->solutions++;
        return;
    }
    uint32_t avail = full & ~(cols | ld | rd);
    if (avail == 0U) {
        res->backtracks++;
        return;
    }
    while (avail) {
        uint32_t bit = avail & (0U - avail);
        avail ^= bit;
        res->nodes++;
        res->conflict_checks++;
        bench_bitmask_dfs(
            n, r + 1U, full,
            cols | bit,
            ((ld | bit) << 1U) & full,
            (rd | bit) >> 1U,
            res);
    }
}

RCRE_NQ_BenchResult rcre_nq_bench_bitmask(uint32_t n) {
    RCRE_NQ_BenchResult res = {0, 0, 0, 0};
    n = clamp_n(n);
    uint32_t full = (1U << n) - 1U;
    bench_bitmask_dfs(n, 0U, full, 0U, 0U, 0U, &res);
    return res;
}

RCRE_NQ_BenchResult rcre_nq_bench_symmetry(uint32_t n) {
    RCRE_NQ_BenchResult res = {0, 0, 0, 0};
    n = clamp_n(n);
    uint32_t full = (1U << n) - 1U;
    uint32_t half = n >> 1U;
    uint32_t half_mask = (1U << half) - 1U;

    /* 1. Left half of row 0 (each solution mirrors horizontally to right half) */
    uint32_t avail0 = half_mask;
    while (avail0) {
        uint32_t bit = avail0 & (0U - avail0);
        avail0 ^= bit;
        res.nodes++;
        res.conflict_checks++;
        RCRE_NQ_BenchResult sub = {0, 0, 0, 0};
        bench_bitmask_dfs(
            n, 1U, full,
            bit,
            (bit << 1U) & full,
            bit >> 1U,
            &sub);
        res.solutions += sub.solutions * 2ULL;
        res.nodes += sub.nodes;
        res.backtracks += sub.backtracks;
        res.conflict_checks += sub.conflict_checks;
    }

    /* 2. Odd N: center column on row 0, left half of row 1 (mirrors pairwise too) */
    if ((n & 1U) != 0U) {
        uint32_t cbit = 1U << half;
        uint32_t cols1 = cbit;
        uint32_t ld1 = (cbit << 1U) & full;
        uint32_t rd1 = cbit >> 1U;
        uint32_t avail1 = half_mask & ~(cols1 | ld1 | rd1);
        res.nodes++;
        res.conflict_checks++;
        while (avail1) {
            uint32_t b1 = avail1 & (0U - avail1);
            avail1 ^= b1;
            res.nodes++;
            res.conflict_checks++;
            RCRE_NQ_BenchResult sub = {0, 0, 0, 0};
            bench_bitmask_dfs(
                n, 2U, full,
                cols1 | b1,
                ((ld1 | b1) << 1U) & full,
                (rd1 | b1) >> 1U,
                &sub);
            res.solutions += sub.solutions * 2ULL;
            res.nodes += sub.nodes;
            res.backtracks += sub.backtracks;
            res.conflict_checks += sub.conflict_checks;
        }
    }
    return res;
}
