/**
 * @file bench_bitnet.c
 * @brief Roofline Benchmark for BitNet-b1.58-2B-4T Projections
 *
 * Benchmarks exact BitNet-b1.58-2B-4T projection shapes:
 *   Q / O:       2560 x 2560
 *   K / V:        640 x 2560
 *   Gate / Up:   6912 x 2560
 *   Down:        2560 x 6912
 *
 * Compares F32 HAL GEMV, I2_S Scalar, I2_S HAL (1T & MT), TL1 LUT HAL (1T & MT)
 * and extrapolates 30-layer transformer projection decode throughput (tok/s).
 */

#include "rcre.h"
#include "rcre_llm.h"
#include "hal_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double bb_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    const char* name;
    size_t rows;
    size_t cols;
    int count_per_layer;
} ProjSpec;

int main(void) {
    rcre_hal_init();
    RCRE_CpuTopology topo = rcre_cpu_get_topology();
    size_t mt_threads = topo.perf_cores > 0 ? topo.perf_cores : (topo.logical_cores > 0 ? topo.logical_cores : 4U);
    if (mt_threads > 8U) mt_threads = 8U;
    RCRE_ThreadPool* pool = rcre_threadpool_create(mt_threads);
    RCRE_Arena* arena = rcre_arena_create(64U * 1024U * 1024U);
    if (!arena) return 1;

    static const ProjSpec specs[4] = {
        { "Q / O    (2560x2560)", 2560, 2560, 2 },
        { "K / V    ( 640x2560)",  640, 2560, 2 },
        { "Gate/Up  (6912x2560)", 6912, 2560, 2 },
        { "Down     (2560x6912)", 2560, 6912, 1 }
    };

    printf("===================================================================================\n");
    printf(" RCRE BitNet-b1.58-2B-4T Projection Benchmark\n");
    printf(" HAL Backend : %s | MT Pool: %zu threads (perf_cores=%u)\n",
           rcre_hal.backend_name, mt_threads, topo.perf_cores);
    printf("===================================================================================\n");
    printf("%-22s | %8s | %8s | %8s | %8s | %8s | %8s\n",
           "Shape", "F32 ms", "I2S-Sc", "I2S-1T", "I2S-MT", "TL1-1T", "TL1-MT");
    printf("-----------------------+----------+----------+----------+----------+----------+----------\n");

    double tot_f32 = 0.0, tot_sc = 0.0, tot_i2_1t = 0.0, tot_i2_mt = 0.0, tot_t1_1t = 0.0, tot_t1_mt = 0.0;
    uint64_t s = 0x12345678ULL;
    const int ITERS = 30;

    for (size_t i = 0; i < 4; ++i) {
        size_t R = specs[i].rows, C = specs[i].cols;
        rcre_arena_reset(arena);
        float* w_f32 = (float*)malloc(R * C * sizeof(float));
        float* x     = (float*)malloc(C * sizeof(float));
        float* y     = (float*)malloc(R * sizeof(float));
        int8_t* x_q  = (int8_t*)malloc(C);
        uint8_t* w_i2 = (uint8_t*)calloc(1, rcre_bitnet_i2_s_nbytes(R, C));
        if (!w_f32 || !x || !y || !x_q || !w_i2) return 1;

        for (size_t k = 0; k < R * C; ++k) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            w_f32[k] = (float)((int)(s >> 48) - 32768) / 32768.0f;
        }
        for (size_t k = 0; k < C; ++k) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            x[k] = (float)((int)(s >> 48) - 32768) / 16384.0f;
        }
        (void)rcre_quantize_i2_s(w_f32, w_i2, R, C);
        RCRE_BitNetTL1Weight tl1 = {0};
        (void)rcre_bitnet_pack_tl1_from_i2_s(w_i2, R, C, arena, &tl1);

        /* Warmup + measure */
        rcre_hal.gemv_f32(R, C, 1.0f, w_f32, C, x, 0.0f, y);
        double t0 = bb_now_ms();
        for (int it = 0; it < ITERS; ++it) rcre_hal.gemv_f32(R, C, 1.0f, w_f32, C, x, 0.0f, y);
        double ms_f32 = (bb_now_ms() - t0) / ITERS;

        float xs = 0.0f; int32_t sx = 0;
        rcre_quantize_act_i8(x, x_q, C, &xs, &sx);
        size_t rb = ((C + 127U) / 128U) * 32U;
        t0 = bb_now_ms();
        for (int it = 0; it < 5; ++it) {
            for (size_t r = 0; r < R; ++r) y[r] = (float)rcre_scalar_dot_i2_i8(w_i2 + r * rb, x_q, C, sx) * xs;
        }
        double ms_sc = (bb_now_ms() - t0) / 5.0;

        rcre_bitnet_gemv_i2_s(w_i2, x, y, R, C, arena, nullptr);
        t0 = bb_now_ms();
        for (int it = 0; it < ITERS; ++it) rcre_bitnet_gemv_i2_s(w_i2, x, y, R, C, arena, nullptr);
        double ms_i2_1t = (bb_now_ms() - t0) / ITERS;

        rcre_bitnet_gemv_i2_s(w_i2, x, y, R, C, arena, pool);
        t0 = bb_now_ms();
        for (int it = 0; it < ITERS; ++it) rcre_bitnet_gemv_i2_s(w_i2, x, y, R, C, arena, pool);
        double ms_i2_mt = (bb_now_ms() - t0) / ITERS;

        rcre_bitnet_gemv_tl1(&tl1, x, y, arena, nullptr);
        t0 = bb_now_ms();
        for (int it = 0; it < ITERS; ++it) rcre_bitnet_gemv_tl1(&tl1, x, y, arena, nullptr);
        double ms_t1_1t = (bb_now_ms() - t0) / ITERS;

        rcre_bitnet_gemv_tl1(&tl1, x, y, arena, pool);
        t0 = bb_now_ms();
        for (int it = 0; it < ITERS; ++it) rcre_bitnet_gemv_tl1(&tl1, x, y, arena, pool);
        double ms_t1_mt = (bb_now_ms() - t0) / ITERS;

        printf("%-22s | %8.3f | %8.3f | %8.3f | %8.3f | %8.3f | %8.3f\n",
               specs[i].name, ms_f32, ms_sc, ms_i2_1t, ms_i2_mt, ms_t1_1t, ms_t1_mt);

        double w = (double)specs[i].count_per_layer * 30.0;
        tot_f32   += w * ms_f32;
        tot_sc    += w * ms_sc;
        tot_i2_1t += w * ms_i2_1t;
        tot_i2_mt += w * ms_i2_mt;
        tot_t1_1t += w * ms_t1_1t;
        tot_t1_mt += w * ms_t1_mt;

        free(w_f32); free(x); free(y); free(x_q); free(w_i2);
    }

    printf("-----------------------+----------+----------+----------+----------+----------+----------\n");
    printf("%-22s | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f\n",
           "30-Layer Total (ms)", tot_f32, tot_sc, tot_i2_1t, tot_i2_mt, tot_t1_1t, tot_t1_mt);
    printf("%-22s | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f\n",
           "Proj Tok/s (est.)", 1000.0/tot_f32, 1000.0/tot_sc, 1000.0/tot_i2_1t,
           1000.0/tot_i2_mt, 1000.0/tot_t1_1t, 1000.0/tot_t1_mt);
    printf("===================================================================================\n");
    printf(" Speedup TL1-MT vs F32 HAL : %.2fx\n", tot_f32 / tot_t1_mt);
    printf(" Speedup TL1-MT vs I2S-Sc  : %.2fx\n", tot_sc / tot_t1_mt);
    printf(" Speedup TL1-1T vs I2S-1T  : %.2fx\n", tot_i2_1t / tot_t1_1t);
    printf(" Speedup TL1-MT vs I2S-MT  : %.2fx\n", tot_i2_mt / tot_t1_mt);
    printf("===================================================================================\n");

    rcre_threadpool_destroy(pool);
    rcre_arena_destroy(arena);
    return 0;
}
