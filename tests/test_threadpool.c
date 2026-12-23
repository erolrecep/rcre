/**
 * @file test_threadpool.c
 * @brief Unit tests for RCRE Multicore Threadpool & Tile Partitioning
 */

#include "rcre.h"
#include "test_framework.h"
#include <stdatomic.h>
#include <pthread.h>

typedef struct {
    int* array;
    atomic_size_t executed_count;
} TaskPayload;

static void increment_task(void* arg, size_t task_id) {
    TaskPayload* p = (TaskPayload*)arg;
    p->array[task_id] = (int)(task_id * 3 + 7);
    atomic_fetch_add(&p->executed_count, 1);
}

typedef struct {
    uint8_t* grid;
    size_t width;
    size_t height;
    atomic_size_t pixel_visits;
} TilePayload;

static void tile_task(void* arg, size_t y_start, size_t y_end, size_t x_start, size_t x_end) {
    TilePayload* p = (TilePayload*)arg;
    for (size_t y = y_start; y < y_end; ++y) {
        for (size_t x = x_start; x < x_end; ++x) {
            p->grid[y * p->width + x] += 1;
            atomic_fetch_add(&p->pixel_visits, 1);
        }
    }
}

static void test_parallel_for_1d(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(pool);

    const size_t N = 10000;
    int* data = (int*)calloc(N, sizeof(int));
    ASSERT_NOT_NULL(data);

    TaskPayload payload = {
        .array = data,
        .executed_count = 0
    };

    rcre_threadpool_parallel_for(pool, N, increment_task, &payload);

    ASSERT_UINT_EQ(N, atomic_load(&payload.executed_count));
    for (size_t i = 0; i < N; ++i) {
        ASSERT_INT_EQ((int)(i * 3 + 7), data[i]);
    }

    rcre_threadpool_destroy(pool);
    free(data);
}

static void test_parallel_for_2d_tiling(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(0); /* Auto-detect hardware concurrency */
    ASSERT_NOT_NULL(pool);

    const size_t H = 105; /* Non-multiple of tile size */
    const size_t W = 197;
    const size_t tile_h = 16;
    const size_t tile_w = 32;

    uint8_t* grid = (uint8_t*)calloc(H * W, sizeof(uint8_t));
    ASSERT_NOT_NULL(grid);

    TilePayload payload = {
        .grid = grid,
        .width = W,
        .height = H,
        .pixel_visits = 0
    };

    rcre_threadpool_parallel_for_2d(pool, H, W, tile_h, tile_w, tile_task, &payload);

    ASSERT_UINT_EQ(H * W, atomic_load(&payload.pixel_visits));

    for (size_t y = 0; y < H; ++y) {
        for (size_t x = 0; x < W; ++x) {
            ASSERT_UINT_EQ(1, grid[y * W + x]); /* Exact single visit per pixel */
        }
    }

    rcre_threadpool_destroy(pool);
    free(grid);
}

static void test_single_threaded_fallback(void) {
    const size_t N = 50;
    int data[50] = {0};

    TaskPayload payload = {
        .array = data,
        .executed_count = 0
    };

    rcre_threadpool_parallel_for(NULL, N, increment_task, &payload);

    ASSERT_UINT_EQ(N, atomic_load(&payload.executed_count));
    for (size_t i = 0; i < N; ++i) {
        ASSERT_INT_EQ((int)(i * 3 + 7), data[i]);
    }
}

static void test_qos_steered_threadpools(void) {
    const RCRE_QoSClass classes[] = {
        RCRE_QOS_PERF,
        RCRE_QOS_EFFICIENCY,
        RCRE_QOS_BACKGROUND
    };
    const size_t N = 1024;
    int* data = (int*)calloc(N, sizeof(int));
    ASSERT_NOT_NULL(data);

    for (size_t c = 0; c < sizeof(classes) / sizeof(classes[0]); ++c) {
        memset(data, 0, N * sizeof(int));
        RCRE_ThreadPool* pool = rcre_threadpool_create_ex(0, classes[c]);
        ASSERT_NOT_NULL(pool);

        TaskPayload payload = { .array = data, .executed_count = 0 };
        rcre_threadpool_parallel_for(pool, N, increment_task, &payload);
        ASSERT_UINT_EQ(N, atomic_load(&payload.executed_count));
        rcre_threadpool_destroy(pool);
    }
    free(data);
}

static void test_fine_grained_batch_stress(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(0);
    ASSERT_NOT_NULL(pool);

    const size_t BATCHES = 500;
    const size_t N = 1024;
    int* data = (int*)calloc(N, sizeof(int));
    ASSERT_NOT_NULL(data);

    for (size_t b = 0; b < BATCHES; ++b) {
        memset(data, 0, N * sizeof(int));
        TaskPayload payload = { .array = data, .executed_count = 0 };
        rcre_threadpool_parallel_for(pool, N, increment_task, &payload);
        ASSERT_UINT_EQ(N, atomic_load(&payload.executed_count));
        for (size_t i = 0; i < N; ++i) {
            ASSERT_INT_EQ((int)(i * 3 + 7), data[i]);
        }
    }

    rcre_threadpool_destroy(pool);
    free(data);
}

typedef struct {
    RCRE_ThreadPool* pool;
    size_t           outer_id;
    size_t           max_workers;
    uint8_t*         inner_1d;
    uint8_t*         inner_idx;
    uint8_t*         inner_2d;
    atomic_size_t    bad_worker_id;
} NestedOuterCtx;

static void nested_inner_1d_task(void* arg, size_t task_id) {
    NestedOuterCtx* ctx = (NestedOuterCtx*)arg;
    ctx->inner_1d[ctx->outer_id * 32U + task_id] += 1U;
}

static void nested_inner_idx_task(void* arg, size_t task_id, size_t worker_id) {
    NestedOuterCtx* ctx = (NestedOuterCtx*)arg;
    if (worker_id >= ctx->max_workers) {
        atomic_fetch_add(&ctx->bad_worker_id, 1);
    }
    ctx->inner_idx[ctx->outer_id * 16U + task_id] += 1U;
}

static void nested_inner_2d_task(void* arg, size_t y0, size_t y1, size_t x0, size_t x1) {
    NestedOuterCtx* ctx = (NestedOuterCtx*)arg;
    size_t base = ctx->outer_id * 144U;
    for (size_t y = y0; y < y1; ++y) {
        for (size_t x = x0; x < x1; ++x) {
            ctx->inner_2d[base + y * 12U + x] += 1U;
        }
    }
}

typedef struct {
    RCRE_ThreadPool* pool;
    size_t           max_workers;
    uint8_t*         inner_1d;
    uint8_t*         inner_idx;
    uint8_t*         inner_2d;
    atomic_size_t    bad_worker_id;
} NestedShared;

static void nested_outer_task(void* arg, size_t task_id) {
    NestedShared* sh = (NestedShared*)arg;
    NestedOuterCtx ctx = {
        .pool = sh->pool,
        .outer_id = task_id,
        .max_workers = sh->max_workers,
        .inner_1d = sh->inner_1d,
        .inner_idx = sh->inner_idx,
        .inner_2d = sh->inner_2d,
        .bad_worker_id = 0
    };
    rcre_threadpool_parallel_for(sh->pool, 32U, nested_inner_1d_task, &ctx);
    rcre_threadpool_parallel_for_indexed(sh->pool, 16U, nested_inner_idx_task, &ctx);
    rcre_threadpool_parallel_for_2d(sh->pool, 12U, 12U, 4U, 4U, nested_inner_2d_task, &ctx);
    size_t bad = atomic_load(&ctx.bad_worker_id);
    if (bad > 0) {
        atomic_fetch_add(&sh->bad_worker_id, bad);
    }
}

static void test_nested_parallel_for_no_deadlock(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(pool);

    const size_t OUTER = 64U;
    uint8_t* buf_1d = (uint8_t*)calloc(OUTER * 32U, 1);
    uint8_t* buf_idx = (uint8_t*)calloc(OUTER * 16U, 1);
    uint8_t* buf_2d = (uint8_t*)calloc(OUTER * 144U, 1);
    ASSERT_TRUE(buf_1d && buf_idx && buf_2d);

    NestedShared sh = {
        .pool = pool,
        .max_workers = rcre_threadpool_worker_count(pool),
        .inner_1d = buf_1d,
        .inner_idx = buf_idx,
        .inner_2d = buf_2d,
        .bad_worker_id = 0
    };

    rcre_threadpool_parallel_for(pool, OUTER, nested_outer_task, &sh);

    ASSERT_UINT_EQ(0, atomic_load(&sh.bad_worker_id));
    for (size_t i = 0; i < OUTER * 32U; ++i) ASSERT_UINT_EQ(1U, buf_1d[i]);
    for (size_t i = 0; i < OUTER * 16U; ++i) ASSERT_UINT_EQ(1U, buf_idx[i]);
    for (size_t i = 0; i < OUTER * 144U; ++i) ASSERT_UINT_EQ(1U, buf_2d[i]);

    rcre_threadpool_destroy(pool);
    free(buf_1d);
    free(buf_idx);
    free(buf_2d);
}

typedef struct {
    RCRE_ThreadPool* pool;
    int              ok;
} ConcurrentCallerCtx;

static void* concurrent_caller_thread(void* arg) {
    ConcurrentCallerCtx* cc = (ConcurrentCallerCtx*)arg;
    const size_t N = 256;
    int data[256];
    cc->ok = 1;
    for (size_t b = 0; b < 50; ++b) {
        memset(data, 0, sizeof(data));
        TaskPayload payload = { .array = data, .executed_count = 0 };
        rcre_threadpool_parallel_for(cc->pool, N, increment_task, &payload);
        if (atomic_load(&payload.executed_count) != N) {
            cc->ok = 0;
            return NULL;
        }
        for (size_t i = 0; i < N; ++i) {
            if (data[i] != (int)(i * 3 + 7)) {
                cc->ok = 0;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_concurrent_pool_callers(void) {
    RCRE_ThreadPool* pool = rcre_threadpool_create(4);
    ASSERT_NOT_NULL(pool);

    ConcurrentCallerCtx c0 = { .pool = pool, .ok = 0 };
    ConcurrentCallerCtx c1 = { .pool = pool, .ok = 0 };
    pthread_t t0, t1;
    ASSERT_INT_EQ(0, pthread_create(&t0, NULL, concurrent_caller_thread, &c0));
    ASSERT_INT_EQ(0, pthread_create(&t1, NULL, concurrent_caller_thread, &c1));
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    ASSERT_INT_EQ(1, c0.ok);
    ASSERT_INT_EQ(1, c1.ok);

    rcre_threadpool_destroy(pool);
}

int main(void) {
    test_suite_begin("RCRE Multicore Threadpool & Work Stealing (THR-REQ-01 to 03)");
    TEST_RUN(test_parallel_for_1d);
    TEST_RUN(test_parallel_for_2d_tiling);
    TEST_RUN(test_single_threaded_fallback);
    TEST_RUN(test_qos_steered_threadpools);
    TEST_RUN(test_fine_grained_batch_stress);
    TEST_RUN(test_nested_parallel_for_no_deadlock);
    TEST_RUN(test_concurrent_pool_callers);
    return test_suite_report();
}
