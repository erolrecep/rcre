/**
 * @file bitnet.c
 * @brief Native 1.58-bit BitNet Support (I2_S, Multiply-Free TL1 LUT,
 *        W1.58A8 Dynamic Quantization, ReLU^2 GLU, HF uint8 Repacking & QAT STE)
 *
 * Strict ISO C23 compliant, zero external dependencies, zero heap allocations
 * in hot inference GEMV loops (when RCRE_Arena scratch is supplied).
 */

#include "rcre_llm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* 1. Activation Quantization & Squared-ReLU Gated FFN                       */
/* ========================================================================= */

void rcre_llm_relu2_glu(float* out, const float* gate, const float* up, size_t n) {
    if (!out || !gate || !up) return;
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float r = (g > 0.0f) ? g : 0.0f;
        out[i] = (r * r) * up[i];
    }
}

void rcre_quantize_act_i8(const float* src, int8_t* dst_q, size_t n,
                          float* out_scale, int32_t* out_sum_q) {
    if (!src || !dst_q || n == 0) {
        if (out_scale) *out_scale = 0.0f;
        if (out_sum_q) *out_sum_q = 0;
        return;
    }
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        memset(dst_q, 0, n);
        if (out_scale) *out_scale = 0.0f;
        if (out_sum_q) *out_sum_q = 0;
        return;
    }
    float scale = amax / 127.0f;
    float inv_scale = 127.0f / amax;
    int32_t sum_q = 0;
    for (size_t i = 0; i < n; ++i) {
        int v = (int)lrintf(src[i] * inv_scale);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        dst_q[i] = (int8_t)v;
        sum_q += (int32_t)v;
    }
    if (out_scale) *out_scale = scale;
    if (out_sum_q) *out_sum_q = sum_q;
}

/* ========================================================================= */
/* 2. I2_S Interleaved 128-Weight Ternary Packing                            */
/* ========================================================================= */

static inline uint8_t bitnet_trit_encode(int8_t w) {
    if (w < 0) return 0U;
    if (w > 0) return 2U;
    return 1U;
}

static inline int8_t bitnet_trit_decode(uint8_t c) {
    static const int8_t k_map[4] = { -1, 0, 1, 0 };
    return k_map[c & 3U];
}

static inline uint8_t bitnet_i2_s_get_code(const uint8_t* row_ptr, size_t col) {
    size_t blk = col >> 7U;
    size_t off = col & 127U;
    size_t j   = off & 31U;
    size_t grp = off >> 5U; /* 0..3 */
    uint8_t byte = row_ptr[blk * 32U + j];
    return (uint8_t)((byte >> (6U - grp * 2U)) & 3U);
}

RCRE_NODISCARD size_t rcre_bitnet_i2_s_nbytes(size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) return 0;
    size_t row_bytes = ((cols + (RCRE_QK_I2_S - 1U)) / RCRE_QK_I2_S) * 32U;
    return rows * row_bytes + sizeof(float);
}

RCRE_NODISCARD int rcre_quantize_i2_s(const float* src_f32, void* dst_i2_s,
                                      size_t rows, size_t cols) {
    if (!src_f32 || !dst_i2_s || rows == 0 || cols == 0) {
        return RCRE_ERR_INVALID_ARG;
    }
    size_t numel = rows * cols;
    double abs_sum = 0.0;
    for (size_t i = 0; i < numel; ++i) {
        abs_sum += (double)fabsf(src_f32[i]);
    }
    float gamma = (float)(abs_sum / (double)numel);
    float inv_gamma = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;

    size_t n_blocks = (cols + (RCRE_QK_I2_S - 1U)) / RCRE_QK_I2_S;
    size_t row_bytes = n_blocks * 32U;
    uint8_t* out = (uint8_t*)dst_i2_s;

    for (size_t r = 0; r < rows; ++r) {
        const float* src_row = src_f32 + r * cols;
        uint8_t* dst_row = out + r * row_bytes;
        for (size_t b = 0; b < n_blocks; ++b) {
            size_t base = b * RCRE_QK_I2_S;
            uint8_t* bp = dst_row + b * 32U;
            for (size_t j = 0; j < 32U; ++j) {
                uint8_t c0 = 1U, c1 = 1U, c2 = 1U, c3 = 1U;
                size_t k0 = base + j;
                size_t k1 = base + j + 32U;
                size_t k2 = base + j + 64U;
                size_t k3 = base + j + 96U;
                if (k0 < cols) {
                    int q = (int)lrintf(src_row[k0] * inv_gamma);
                    c0 = bitnet_trit_encode((int8_t)(q < -1 ? -1 : (q > 1 ? 1 : q)));
                }
                if (k1 < cols) {
                    int q = (int)lrintf(src_row[k1] * inv_gamma);
                    c1 = bitnet_trit_encode((int8_t)(q < -1 ? -1 : (q > 1 ? 1 : q)));
                }
                if (k2 < cols) {
                    int q = (int)lrintf(src_row[k2] * inv_gamma);
                    c2 = bitnet_trit_encode((int8_t)(q < -1 ? -1 : (q > 1 ? 1 : q)));
                }
                if (k3 < cols) {
                    int q = (int)lrintf(src_row[k3] * inv_gamma);
                    c3 = bitnet_trit_encode((int8_t)(q < -1 ? -1 : (q > 1 ? 1 : q)));
                }
                bp[j] = (uint8_t)((c0 << 6) | (c1 << 4) | (c2 << 2) | c3);
            }
        }
    }
    memcpy(out + rows * row_bytes, &gamma, sizeof(float));
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_dequantize_i2_s(const void* src_i2_s, float* dst_f32,
                                        size_t rows, size_t cols) {
    if (!src_i2_s || !dst_f32 || rows == 0 || cols == 0) {
        return RCRE_ERR_INVALID_ARG;
    }
    size_t n_blocks = (cols + (RCRE_QK_I2_S - 1U)) / RCRE_QK_I2_S;
    size_t row_bytes = n_blocks * 32U;
    const uint8_t* in = (const uint8_t*)src_i2_s;
    float gamma = 0.0f;
    memcpy(&gamma, in + rows * row_bytes, sizeof(float));

    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row_ptr = in + r * row_bytes;
        float* dst_row = dst_f32 + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            uint8_t code = bitnet_i2_s_get_code(row_ptr, c);
            dst_row[c] = (float)bitnet_trit_decode(code) * gamma;
        }
    }
    return RCRE_OK;
}

/* ========================================================================= */
/* 3. TL1 16-Row Tiled LUT Packing (Zero Multiplications in Inner Loop)      */
/* ========================================================================= */

static inline uint8_t bitnet_tl1_pair_idx(int8_t w0, int8_t w1) {
    return (uint8_t)((w0 + 1) * 3 + (w1 + 1));
}

RCRE_NODISCARD size_t rcre_bitnet_tl1_nbytes(size_t rows, size_t cols,
                                             size_t* out_rows_pad,
                                             size_t* out_k_pairs_pad) {
    size_t rows_pad = ((rows + 15U) / 16U) * 16U;
    size_t k_pairs = (cols + 1U) / 2U;
    size_t k_pairs_pad = (k_pairs + 1U) & ~(size_t)1U;
    if (out_rows_pad) *out_rows_pad = rows_pad;
    if (out_k_pairs_pad) *out_k_pairs_pad = k_pairs_pad;
    return rows_pad * (k_pairs_pad / 2U);
}

RCRE_NODISCARD int rcre_bitnet_pack_tl1_from_i2_s(const void* src_i2_s,
                                                  size_t rows, size_t cols,
                                                  RCRE_Arena* arena,
                                                  RCRE_BitNetTL1Weight* out_tl1) {
    if (!src_i2_s || !out_tl1 || rows == 0 || cols == 0) {
        return RCRE_ERR_INVALID_ARG;
    }
    size_t rows_pad = 0, k_pairs_pad = 0;
    size_t nbytes = rcre_bitnet_tl1_nbytes(rows, cols, &rows_pad, &k_pairs_pad);
    uint8_t* dst = arena ? (uint8_t*)rcre_arena_alloc(arena, nbytes, 64)
                         : (uint8_t*)calloc(1, nbytes);
    if (!dst) return RCRE_ERR_OUT_OF_MEMORY;

    size_t row_bytes = ((cols + (RCRE_QK_I2_S - 1U)) / RCRE_QK_I2_S) * 32U;
    const uint8_t* in = (const uint8_t*)src_i2_s;
    float gamma = 0.0f;
    memcpy(&gamma, in + rows * row_bytes, sizeof(float));

    size_t num_pp = k_pairs_pad >> 1U;
    size_t num_rb = rows_pad >> 4U;

    for (size_t rb = 0; rb < num_rb; ++rb) {
        for (size_t pp = 0; pp < num_pp; ++pp) {
            uint8_t* wp = dst + (rb * num_pp + pp) * 16U;
            size_t c0 = pp * 4U;
            for (size_t lr = 0; lr < 16U; ++lr) {
                size_t r = (rb << 4U) + lr;
                if (r >= rows) {
                    wp[lr] = 0x44U; /* (0,0) and (0,0) */
                    continue;
                }
                const uint8_t* rp = in + r * row_bytes;
                int8_t w0 = (c0 + 0U < cols) ? bitnet_trit_decode(bitnet_i2_s_get_code(rp, c0 + 0U)) : 0;
                int8_t w1 = (c0 + 1U < cols) ? bitnet_trit_decode(bitnet_i2_s_get_code(rp, c0 + 1U)) : 0;
                int8_t w2 = (c0 + 2U < cols) ? bitnet_trit_decode(bitnet_i2_s_get_code(rp, c0 + 2U)) : 0;
                int8_t w3 = (c0 + 3U < cols) ? bitnet_trit_decode(bitnet_i2_s_get_code(rp, c0 + 3U)) : 0;
                uint8_t lo = bitnet_tl1_pair_idx(w0, w1);
                uint8_t hi = bitnet_tl1_pair_idx(w2, w3);
                wp[lr] = (uint8_t)(lo | (hi << 4U));
            }
        }
    }

    *out_tl1 = (RCRE_BitNetTL1Weight){
        .data        = dst,
        .scale       = gamma,
        .rows        = rows,
        .cols        = cols,
        .k_pairs_pad = k_pairs_pad,
        .rows_pad    = rows_pad
    };
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_bitnet_pack_tl1_from_f32(const float* src_f32,
                                                 size_t rows, size_t cols,
                                                 RCRE_Arena* arena,
                                                 RCRE_BitNetTL1Weight* out_tl1) {
    if (!src_f32 || !out_tl1 || rows == 0 || cols == 0) {
        return RCRE_ERR_INVALID_ARG;
    }
    size_t i2_bytes = rcre_bitnet_i2_s_nbytes(rows, cols);
    RCRE_ArenaTemp tmp = {0};
    void* i2_buf = nullptr;
    if (arena) {
        tmp = rcre_arena_temp_begin(arena);
        i2_buf = rcre_arena_alloc(arena, i2_bytes, 64);
    } else {
        i2_buf = malloc(i2_bytes);
    }
    if (!i2_buf) {
        if (arena) rcre_arena_temp_end(tmp);
        return RCRE_ERR_OUT_OF_MEMORY;
    }
    int rc = rcre_quantize_i2_s(src_f32, i2_buf, rows, cols);
    if (rc != RCRE_OK) {
        if (arena) rcre_arena_temp_end(tmp);
        else free(i2_buf);
        return rc;
    }
    /* When arena is provided, pack into a temporary buffer, rewind i2_buf, then copy into caller arena */
    if (arena) {
        size_t rows_pad = 0, k_pairs_pad = 0;
        size_t tl1_bytes = rcre_bitnet_tl1_nbytes(rows, cols, &rows_pad, &k_pairs_pad);
        RCRE_BitNetTL1Weight tw = {0};
        rc = rcre_bitnet_pack_tl1_from_i2_s(i2_buf, rows, cols, nullptr, &tw);
        rcre_arena_temp_end(tmp);
        if (rc != RCRE_OK) return rc;
        uint8_t* dst = (uint8_t*)rcre_arena_alloc(arena, tl1_bytes, 64);
        if (!dst) {
            free(tw.data);
            return RCRE_ERR_OUT_OF_MEMORY;
        }
        memcpy(dst, tw.data, tl1_bytes);
        free(tw.data);
        tw.data = dst;
        *out_tl1 = tw;
        return RCRE_OK;
    }
    rc = rcre_bitnet_pack_tl1_from_i2_s(i2_buf, rows, cols, nullptr, out_tl1);
    free(i2_buf);
    return rc;
}

RCRE_NODISCARD int rcre_bitnet_pack_tl1_from_hf_u8(const uint8_t* packed_u8,
                                                   size_t packed_rows, size_t cols,
                                                   float weight_scale,
                                                   RCRE_Arena* arena,
                                                   RCRE_BitNetTL1Weight* out_tl1) {
    if (!packed_u8 || !out_tl1 || packed_rows == 0 || cols == 0) {
        return RCRE_ERR_INVALID_ARG;
    }
    /* HF bitnet-b1.58-2B-4T stores 4 output rows per uint8 byte:
     * shape = [out_features / 4, in_features]
     * bits [1:0] -> row r + 0*packed_rows
     * bits [3:2] -> row r + 1*packed_rows
     * bits [5:4] -> row r + 2*packed_rows
     * bits [7:6] -> row r + 3*packed_rows
     * trit encoding: 0 -> -1, 1 -> 0, 2 -> +1 */
    size_t rows = packed_rows * 4U;
    size_t rows_pad = 0, k_pairs_pad = 0;
    size_t nbytes = rcre_bitnet_tl1_nbytes(rows, cols, &rows_pad, &k_pairs_pad);
    uint8_t* dst = arena ? (uint8_t*)rcre_arena_alloc(arena, nbytes, 64)
                         : (uint8_t*)calloc(1, nbytes);
    if (!dst) return RCRE_ERR_OUT_OF_MEMORY;

    size_t num_pp = k_pairs_pad >> 1U;
    size_t num_rb = rows_pad >> 4U;

    for (size_t rb = 0; rb < num_rb; ++rb) {
        for (size_t pp = 0; pp < num_pp; ++pp) {
            uint8_t* wp = dst + (rb * num_pp + pp) * 16U;
            size_t c0 = pp * 4U;
            for (size_t lr = 0; lr < 16U; ++lr) {
                size_t r = (rb << 4U) + lr;
                if (r >= rows) {
                    wp[lr] = 0x44U;
                    continue;
                }
                size_t grp = r / packed_rows;
                size_t pr  = r % packed_rows;
                unsigned shift = (unsigned)(grp * 2U);
                const uint8_t* src_row = packed_u8 + pr * cols;
                int8_t w0 = (c0 + 0U < cols) ? bitnet_trit_decode((uint8_t)((src_row[c0 + 0U] >> shift) & 3U)) : 0;
                int8_t w1 = (c0 + 1U < cols) ? bitnet_trit_decode((uint8_t)((src_row[c0 + 1U] >> shift) & 3U)) : 0;
                int8_t w2 = (c0 + 2U < cols) ? bitnet_trit_decode((uint8_t)((src_row[c0 + 2U] >> shift) & 3U)) : 0;
                int8_t w3 = (c0 + 3U < cols) ? bitnet_trit_decode((uint8_t)((src_row[c0 + 3U] >> shift) & 3U)) : 0;
                uint8_t lo = bitnet_tl1_pair_idx(w0, w1);
                uint8_t hi = bitnet_tl1_pair_idx(w2, w3);
                wp[lr] = (uint8_t)(lo | (hi << 4U));
            }
        }
    }

    *out_tl1 = (RCRE_BitNetTL1Weight){
        .data        = dst,
        .scale       = weight_scale,
        .rows        = rows,
        .cols        = cols,
        .k_pairs_pad = k_pairs_pad,
        .rows_pad    = rows_pad
    };
    return RCRE_OK;
}

void rcre_bitnet_build_tl1_lut(const int8_t* x_q, size_t cols,
                               size_t k_pairs_pad,
                               uint8_t* lut_lo, uint8_t* lut_hi) {
    if (!x_q || !lut_lo || !lut_hi) return;
    for (size_t p = 0; p < k_pairs_pad; ++p) {
        size_t i0 = p * 2U;
        size_t i1 = i0 + 1U;
        int16_t x0 = (i0 < cols) ? (int16_t)x_q[i0] : 0;
        int16_t x1 = (i1 < cols) ? (int16_t)x_q[i1] : 0;
        int16_t t[16] = {
            (int16_t)(-x0 - x1), (int16_t)(-x0), (int16_t)(-x0 + x1),
            (int16_t)(-x1),      0,              x1,
            (int16_t)( x0 - x1), x0,             (int16_t)( x0 + x1),
            0, 0, 0, 0, 0, 0, 0
        };
        uint8_t* lp = lut_lo + p * 16U;
        uint8_t* hp = lut_hi + p * 16U;
        for (size_t c = 0; c < 16U; ++c) {
            uint16_t u = (uint16_t)t[c];
            lp[c] = (uint8_t)(u & 0xFFU);
            hp[c] = (uint8_t)(u >> 8U);
        }
    }
}

/* ========================================================================= */
/* 4. Multi-Threaded Bit-Deterministic GEMV Dispatchers (I2_S & TL1)         */
/* ========================================================================= */

typedef struct {
    const uint8_t* w_bytes;
    const int8_t*  x_q;
    float*         y;
    size_t         rows;
    size_t         cols;
    size_t         row_bytes;
    int32_t        sum_x;
    float          combined_scale;
} RCRE_BitNetI2STask;

static void bitnet_i2_s_worker(void* arg, size_t task_id) {
    const RCRE_BitNetI2STask* t = (const RCRE_BitNetI2STask*)arg;
    const uint8_t* wp = t->w_bytes + task_id * t->row_bytes;
    int32_t acc = rcre_hal.dot_i2_i8(wp, t->x_q, t->cols, t->sum_x);
    t->y[task_id] = (float)acc * t->combined_scale;
}

void rcre_bitnet_gemv_i2_s(const void* w_i2_s, const float* x, float* y,
                           size_t rows, size_t cols,
                           RCRE_Arena* scratch, RCRE_ThreadPool* pool) {
    if (!w_i2_s || !x || !y || rows == 0 || cols == 0) return;

    int8_t stack_q[1024];
    int8_t* x_q = nullptr;
    RCRE_ArenaTemp tmp = {0};
    bool used_heap = false;
    if (scratch) {
        tmp = rcre_arena_temp_begin(scratch);
        x_q = (int8_t*)rcre_arena_alloc(scratch, cols, 64);
    } else if (cols <= sizeof(stack_q)) {
        x_q = stack_q;
    } else {
        x_q = (int8_t*)malloc(cols);
        used_heap = true;
    }
    if (!x_q) {
        if (scratch) rcre_arena_temp_end(tmp);
        return;
    }

    float x_scale = 0.0f;
    int32_t sum_x = 0;
    rcre_quantize_act_i8(x, x_q, cols, &x_scale, &sum_x);

    size_t row_bytes = ((cols + (RCRE_QK_I2_S - 1U)) / RCRE_QK_I2_S) * 32U;
    float w_scale = 0.0f;
    memcpy(&w_scale, (const uint8_t*)w_i2_s + rows * row_bytes, sizeof(float));

    RCRE_BitNetI2STask task = {
        .w_bytes        = (const uint8_t*)w_i2_s,
        .x_q            = x_q,
        .y              = y,
        .rows           = rows,
        .cols           = cols,
        .row_bytes      = row_bytes,
        .sum_x          = sum_x,
        .combined_scale = w_scale * x_scale
    };

    if (pool && rows >= 32U) {
        rcre_threadpool_parallel_for(pool, rows, bitnet_i2_s_worker, &task);
    } else {
        for (size_t r = 0; r < rows; ++r) {
            bitnet_i2_s_worker(&task, r);
        }
    }

    if (scratch) rcre_arena_temp_end(tmp);
    else if (used_heap) free(x_q);
}

typedef struct {
    const uint8_t* w_tl1;
    const uint8_t* lut_lo;
    const uint8_t* lut_hi;
    float*         y;
    size_t         rows;
    size_t         k_pairs_pad;
    size_t         num_pp;
    float          combined_scale;
} RCRE_BitNetTL1Task;

static void bitnet_tl1_worker(void* arg, size_t task_id) {
    const RCRE_BitNetTL1Task* t = (const RCRE_BitNetTL1Task*)arg;
    size_t r0 = task_id << 4U;
    size_t rem = t->rows - r0;
    size_t block_rows = (rem < 16U) ? rem : 16U;
    const uint8_t* wp = t->w_tl1 + task_id * t->num_pp * 16U;
    rcre_hal.gemv_tl1_i8(block_rows, t->k_pairs_pad, wp,
                         t->lut_lo, t->lut_hi, t->combined_scale, t->y + r0);
}

void rcre_bitnet_gemv_tl1(const RCRE_BitNetTL1Weight* w_tl1, const float* x,
                          float* y, RCRE_Arena* scratch, RCRE_ThreadPool* pool) {
    if (!w_tl1 || !w_tl1->data || !x || !y || w_tl1->rows == 0 || w_tl1->cols == 0) return;

    size_t cols = w_tl1->cols;
    size_t kp = w_tl1->k_pairs_pad;
    size_t lut_bytes = kp * 16U;

    int8_t* x_q = nullptr;
    uint8_t* lut_lo = nullptr;
    uint8_t* lut_hi = nullptr;
    RCRE_ArenaTemp tmp = {0};
    bool used_heap = false;

    uint8_t stack_buf[4096];
    size_t need = ((cols + 63U) & ~(size_t)63U) + 2U * lut_bytes;

    if (scratch) {
        tmp = rcre_arena_temp_begin(scratch);
        x_q    = (int8_t*)rcre_arena_alloc(scratch, cols, 64);
        lut_lo = (uint8_t*)rcre_arena_alloc(scratch, lut_bytes, 64);
        lut_hi = (uint8_t*)rcre_arena_alloc(scratch, lut_bytes, 64);
    } else if (need <= sizeof(stack_buf)) {
        x_q    = (int8_t*)stack_buf;
        lut_lo = stack_buf + ((cols + 63U) & ~(size_t)63U);
        lut_hi = lut_lo + lut_bytes;
    } else {
        x_q    = (int8_t*)malloc(cols);
        lut_lo = (uint8_t*)malloc(lut_bytes);
        lut_hi = (uint8_t*)malloc(lut_bytes);
        used_heap = true;
    }

    if (!x_q || !lut_lo || !lut_hi) {
        if (scratch) rcre_arena_temp_end(tmp);
        else if (used_heap) { free(x_q); free(lut_lo); free(lut_hi); }
        return;
    }

    float x_scale = 0.0f;
    rcre_quantize_act_i8(x, x_q, cols, &x_scale, nullptr);
    rcre_bitnet_build_tl1_lut(x_q, cols, kp, lut_lo, lut_hi);

    size_t num_rb = (w_tl1->rows + 15U) >> 4U;
    RCRE_BitNetTL1Task task = {
        .w_tl1          = w_tl1->data,
        .lut_lo         = lut_lo,
        .lut_hi         = lut_hi,
        .y              = y,
        .rows           = w_tl1->rows,
        .k_pairs_pad    = kp,
        .num_pp         = kp >> 1U,
        .combined_scale = w_tl1->scale * x_scale
    };

    if (pool && num_rb >= 2U &&
        ((uint64_t)w_tl1->rows * (uint64_t)w_tl1->cols >= 3000000ULL)) {
        rcre_threadpool_parallel_for(pool, num_rb, bitnet_tl1_worker, &task);
    } else {
        rcre_hal.gemv_tl1_i8(w_tl1->rows, kp, w_tl1->data,
                             lut_lo, lut_hi, w_tl1->scale * x_scale, y);
    }

    if (scratch) rcre_arena_temp_end(tmp);
    else if (used_heap) { free(x_q); free(lut_lo); free(lut_hi); }
}

/* ========================================================================= */
/* 5. Native 1.58-bit QAT Trainer (Straight-Through Estimator, FP32 Master)  */
/* ========================================================================= */

static void bitnet_qat_fake_quant_w(const float* src, float* dst, size_t n) {
    double abs_sum = 0.0;
    for (size_t i = 0; i < n; ++i) abs_sum += (double)fabsf(src[i]);
    float gamma = (float)(abs_sum / (double)n);
    if (gamma < 1e-12f) {
        memset(dst, 0, n * sizeof(float));
        return;
    }
    float inv_g = 1.0f / gamma;
    for (size_t i = 0; i < n; ++i) {
        float q = roundf(src[i] * inv_g);
        if (q > 1.0f) q = 1.0f;
        if (q < -1.0f) q = -1.0f;
        dst[i] = q * gamma;
    }
}

static void bitnet_qat_fake_quant_a(const float* src, float* dst, size_t n) {
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        memset(dst, 0, n * sizeof(float));
        return;
    }
    float scale = amax / 127.0f;
    float inv = 127.0f / amax;
    for (size_t i = 0; i < n; ++i) {
        float q = roundf(src[i] * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[i] = q * scale;
    }
}

static void bitnet_qat_rmsnorm_bwd(float* dx, float* dw, const float* dy,
                                   const float* x, const float* w,
                                   size_t n, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float mean_ss = ss / (float)n + eps;
    float inv = 1.0f / sqrtf(mean_ss);
    float dot = 0.0f;
    for (size_t i = 0; i < n; ++i) dot += dy[i] * w[i] * x[i];
    float c = dot / ((float)n * mean_ss);
    for (size_t i = 0; i < n; ++i) {
        dx[i] += inv * (dy[i] * w[i] - x[i] * c);
        if (dw) dw[i] += dy[i] * x[i] * inv;
    }
}

RCRE_NODISCARD float rcre_bitnet_qat_step_f32(
    RCRE_LlamaModel* model,
    const int32_t* tokens,
    size_t seq_len,
    float lr
) {
    if (!model || !tokens || seq_len < 2 || model->wtype != RCRE_LLM_W_F32) {
        return -1.0f;
    }
    const RCRE_LlamaConfig* c = &model->cfg;
    size_t L = c->n_layers, D = c->dim, H = c->hidden_dim, V = c->vocab_size;
    size_t T = seq_len - 1U;
    bool use_subln = c->use_subln;
    bool use_relu2 = c->use_relu2;

    float* layer_in  = (float*)calloc((L + 1U) * T * D, sizeof(float));
    float* blk_n1    = (float*)calloc(L * T * D, sizeof(float));
    float* blk_at    = (float*)calloc(L * T * D, sizeof(float));
    float* blk_r1    = (float*)calloc(L * T * D, sizeof(float));
    float* blk_n2    = (float*)calloc(L * T * D, sizeof(float));
    float* blk_gt    = (float*)calloc(L * T * H, sizeof(float));
    float* blk_up    = (float*)calloc(L * T * H, sizeof(float));
    float* blk_ac    = (float*)calloc(L * T * H, sizeof(float));
    float* blk_ac_n  = (float*)calloc(L * T * H, sizeof(float));
    float* final_x   = (float*)calloc(T * D, sizeof(float));
    float* logits    = (float*)calloc(T * V, sizeof(float));
    float* dlogits   = (float*)calloc(T * V, sizeof(float));
    float* dx_cur    = (float*)calloc(T * D, sizeof(float));
    float* dx_next   = (float*)calloc(T * D, sizeof(float));
    float* wq_dd     = (float*)calloc(D * D, sizeof(float));
    float* wq_hd     = (float*)calloc(H * D, sizeof(float));
    float* wq_up     = (float*)calloc(H * D, sizeof(float));
    float* wq_dh     = (float*)calloc(D * H, sizeof(float));

    if (!layer_in || !blk_n1 || !blk_at || !blk_r1 || !blk_n2 ||
        !blk_gt || !blk_up || !blk_ac || !blk_ac_n || !final_x ||
        !logits || !dlogits || !dx_cur || !dx_next ||
        !wq_dd || !wq_hd || !wq_up || !wq_dh) {
        free(layer_in); free(blk_n1); free(blk_at); free(blk_r1); free(blk_n2);
        free(blk_gt); free(blk_up); free(blk_ac); free(blk_ac_n); free(final_x);
        free(logits); free(dlogits); free(dx_cur); free(dx_next);
        free(wq_dd); free(wq_hd); free(wq_up); free(wq_dh);
        return -1.0f;
    }

    for (size_t t = 0; t < T; ++t) {
        int32_t tok = tokens[t];
        if (tok < 0 || (size_t)tok >= V) tok = 0;
        memcpy(layer_in + t * D, model->tok_emb + (size_t)tok * D, D * sizeof(float));
    }

    /* Forward with W1.58A8 fake quantization per BitLinear */
    for (size_t l = 0; l < L; ++l) {
        const RCRE_LlamaLayerWeights* lw = &model->layers[l];
        bitnet_qat_fake_quant_w((const float*)lw->wo, wq_dd, D * D);
        bitnet_qat_fake_quant_w((const float*)lw->w_gate, wq_hd, H * D);
        bitnet_qat_fake_quant_w((const float*)lw->w_up, wq_up, H * D);
        bitnet_qat_fake_quant_w((const float*)lw->w_down, wq_dh, D * H);

        float* cur_in  = layer_in + l * T * D;
        float* cur_out = layer_in + (l + 1U) * T * D;
        float* n1 = blk_n1 + l * T * D;
        float* at = blk_at + l * T * D;
        float* r1 = blk_r1 + l * T * D;
        float* n2 = blk_n2 + l * T * D;
        float* gt = blk_gt + l * T * H;
        float* up = blk_up + l * T * H;
        float* ac = blk_ac + l * T * H;
        float* an = blk_ac_n + l * T * H;

        for (size_t t = 0; t < T; ++t) {
            rcre_llm_rmsnorm(n1 + t * D, cur_in + t * D, (const float*)lw->rms_att, D, c->rms_eps);
            bitnet_qat_fake_quant_a(n1 + t * D, n1 + t * D, D);
            rcre_hal.gemv_f32(D, D, 1.0f, wq_dd, D, n1 + t * D, 0.0f, at + t * D);
            for (size_t i = 0; i < D; ++i) r1[t * D + i] = cur_in[t * D + i] + at[t * D + i];

            rcre_llm_rmsnorm(n2 + t * D, r1 + t * D, (const float*)lw->rms_ffn, D, c->rms_eps);
            bitnet_qat_fake_quant_a(n2 + t * D, n2 + t * D, D);
            rcre_hal.gemv_f32(H, D, 1.0f, wq_hd, D, n2 + t * D, 0.0f, gt + t * H);
            rcre_hal.gemv_f32(H, D, 1.0f, wq_up, D, n2 + t * D, 0.0f, up + t * H);
            if (use_relu2) {
                rcre_llm_relu2_glu(ac + t * H, gt + t * H, up + t * H, H);
            } else {
                rcre_llm_swiglu(ac + t * H, gt + t * H, up + t * H, H);
            }
            if (use_subln && lw->rms_ffn_sub) {
                rcre_llm_rmsnorm(an + t * H, ac + t * H, (const float*)lw->rms_ffn_sub, H, c->rms_eps);
            } else {
                memcpy(an + t * H, ac + t * H, H * sizeof(float));
            }
            bitnet_qat_fake_quant_a(an + t * H, an + t * H, H);
            rcre_hal.gemv_f32(D, H, 1.0f, wq_dh, H, an + t * H, 0.0f, cur_out + t * D);
            for (size_t i = 0; i < D; ++i) cur_out[t * D + i] += r1[t * D + i];
        }
    }

    float total_loss = 0.0f;
    float* head_w = (float*)model->lm_head;
    for (size_t t = 0; t < T; ++t) {
        rcre_llm_rmsnorm(final_x + t * D, layer_in + L * T * D + t * D,
                         model->rms_final, D, c->rms_eps);
        rcre_hal.gemv_f32(V, D, 1.0f, head_w, D, final_x + t * D, 0.0f, logits + t * V);
        float* lt = logits + t * V;
        float* dl = dlogits + t * V;
        float mx = lt[0];
        for (size_t v = 1; v < V; ++v) if (lt[v] > mx) mx = lt[v];
        float s = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            dl[v] = expf(lt[v] - mx);
            s += dl[v];
        }
        int32_t tgt = tokens[t + 1U];
        if (tgt < 0 || (size_t)tgt >= V) tgt = 0;
        for (size_t v = 0; v < V; ++v) dl[v] /= s;
        total_loss += -logf(dl[tgt] + 1e-12f);
        dl[tgt] -= 1.0f;
        for (size_t v = 0; v < V; ++v) dl[v] /= (float)T;
    }
    total_loss /= (float)T;

    /* Head backward */
    float* d_final_w = (float*)calloc(D, sizeof(float));
    float* dfx = (float*)calloc(T * D, sizeof(float));
    if (d_final_w && dfx) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t v = 0; v < V; ++v) {
                float gv = dlogits[t * V + v];
                for (size_t d = 0; d < D; ++d) {
                    dfx[t * D + d] += gv * head_w[v * D + d];
                    head_w[v * D + d] -= lr * gv * final_x[t * D + d];
                }
            }
            bitnet_qat_rmsnorm_bwd(dx_cur + t * D, d_final_w, dfx + t * D,
                                   layer_in + L * T * D + t * D,
                                   model->rms_final, D, c->rms_eps);
        }
        for (size_t d = 0; d < D; ++d) model->rms_final[d] -= lr * d_final_w[d];
    }
    free(d_final_w);
    free(dfx);

    /* Backward across layers using Straight-Through Estimator (STE) */
    float* d_an   = (float*)calloc(H, sizeof(float));
    float* d_act  = (float*)calloc(H, sizeof(float));
    float* d_gate = (float*)calloc(H, sizeof(float));
    float* d_up   = (float*)calloc(H, sizeof(float));
    float* d_n2   = (float*)calloc(D, sizeof(float));
    float* d_n1   = (float*)calloc(D, sizeof(float));

    if (d_an && d_act && d_gate && d_up && d_n2 && d_n1) {
        for (size_t li = L; li > 0; --li) {
            size_t l = li - 1U;
            RCRE_LlamaLayerWeights* lw = &model->layers[l];
            bitnet_qat_fake_quant_w((const float*)lw->wo, wq_dd, D * D);
            bitnet_qat_fake_quant_w((const float*)lw->w_gate, wq_hd, H * D);
            bitnet_qat_fake_quant_w((const float*)lw->w_up, wq_up, H * D);
            bitnet_qat_fake_quant_w((const float*)lw->w_down, wq_dh, D * H);

            float* wo = (float*)lw->wo;
            float* wg = (float*)lw->w_gate;
            float* wu = (float*)lw->w_up;
            float* wd = (float*)lw->w_down;
            float* cur_in = layer_in + l * T * D;
            float* n1 = blk_n1 + l * T * D;
            float* r1 = blk_r1 + l * T * D;
            float* n2 = blk_n2 + l * T * D;
            float* gt = blk_gt + l * T * H;
            float* up = blk_up + l * T * H;
            float* ac = blk_ac + l * T * H;
            float* an = blk_ac_n + l * T * H;

            memset(dx_next, 0, T * D * sizeof(float));
            for (size_t t = 0; t < T; ++t) {
                const float* dy = dx_cur + t * D;
                memset(d_an, 0, H * sizeof(float));
                memset(d_act, 0, H * sizeof(float));
                memset(d_n2, 0, D * sizeof(float));
                memset(d_n1, 0, D * sizeof(float));

                for (size_t d = 0; d < D; ++d) {
                    float gd = dy[d];
                    for (size_t h = 0; h < H; ++h) {
                        d_an[h] += gd * wq_dh[d * H + h];
                        wd[d * H + h] -= lr * gd * an[t * H + h];
                    }
                }
                if (use_subln && lw->rms_ffn_sub) {
                    bitnet_qat_rmsnorm_bwd(d_act, nullptr, d_an,
                                           ac + t * H, (const float*)lw->rms_ffn_sub, H, c->rms_eps);
                } else {
                    memcpy(d_act, d_an, H * sizeof(float));
                }
                for (size_t h = 0; h < H; ++h) {
                    float g = gt[t * H + h];
                    if (use_relu2) {
                        float r = (g > 0.0f) ? g : 0.0f;
                        d_up[h]   = d_act[h] * (r * r);
                        d_gate[h] = d_act[h] * up[t * H + h] * (2.0f * r);
                    } else {
                        float sig = 1.0f / (1.0f + expf(-g));
                        float silu = g * sig;
                        float dsilu = sig * (1.0f + g * (1.0f - sig));
                        d_up[h]   = d_act[h] * silu;
                        d_gate[h] = d_act[h] * up[t * H + h] * dsilu;
                    }
                }
                for (size_t h = 0; h < H; ++h) {
                    float dg = d_gate[h], du = d_up[h];
                    for (size_t d = 0; d < D; ++d) {
                        d_n2[d] += dg * wq_hd[h * D + d] + du * wq_up[h * D + d];
                        wg[h * D + d] -= lr * dg * n2[t * D + d];
                        wu[h * D + d] -= lr * du * n2[t * D + d];
                    }
                }
                memcpy(dx_next + t * D, dy, D * sizeof(float));
                bitnet_qat_rmsnorm_bwd(dx_next + t * D, nullptr, d_n2, r1 + t * D,
                                       (const float*)lw->rms_ffn, D, c->rms_eps);
                for (size_t d = 0; d < D; ++d) {
                    float dr = dx_next[t * D + d];
                    for (size_t c2 = 0; c2 < D; ++c2) {
                        d_n1[c2] += dr * wq_dd[d * D + c2];
                        wo[d * D + c2] -= lr * dr * n1[t * D + c2];
                    }
                }
                bitnet_qat_rmsnorm_bwd(dx_next + t * D, nullptr, d_n1, cur_in + t * D,
                                       (const float*)lw->rms_att, D, c->rms_eps);
            }
            memcpy(dx_cur, dx_next, T * D * sizeof(float));
        }
    }

    for (size_t t = 0; t < T; ++t) {
        int32_t tok = tokens[t];
        if (tok >= 0 && (size_t)tok < V) {
            for (size_t d = 0; d < D; ++d) {
                model->tok_emb[(size_t)tok * D + d] -= lr * dx_cur[t * D + d];
            }
        }
    }

    free(d_an); free(d_act); free(d_gate); free(d_up); free(d_n2); free(d_n1);
    free(layer_in); free(blk_n1); free(blk_at); free(blk_r1); free(blk_n2);
    free(blk_gt); free(blk_up); free(blk_ac); free(blk_ac_n); free(final_x);
    free(logits); free(dlogits); free(dx_cur); free(dx_next);
    free(wq_dd); free(wq_hd); free(wq_up); free(wq_dh);
    return total_loss;
}
