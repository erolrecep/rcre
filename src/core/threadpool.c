/**
 * @file threadpool.c
 * @brief Lock-Free Atomic Task Scheduler & Multicore Threadpool
 * 
 * Satisfies THR-REQ-01, THR-REQ-02, and THR-REQ-03.
 * Uses atomic fetch-and-add task distribution and pthread/C23 thread workers.
 *
 * ARCHITECTURAL DESIGN NOTE (Unix Philosophy — Keep Primitives Single-Threaded):
 * Core RCRE computational kernels (CV filters, FFT, CNN layers, ML models) are
 * intentionally designed to be purely deterministic, re-entrant, and single-threaded.
 * This guarantees 100% portability to bare-metal embedded microcontrollers and WASM
 * runtimes where OS threads are absent or require SharedArrayBuffer.
 * This threadpool engine is an opt-in pipeline concurrency tool for orchestrating
 * outer loops, multi-camera capture streams, or high-level spatial tile decomposition.
 */

#include "rcre.h"
#include <stddef.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
#include <pthread.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sched.h>
#endif

typedef struct RCRE_WorkBatch {
    _Alignas(64) rcre_task_fn         task_fn;
    rcre_task_indexed_fn              task_indexed_fn;
    void*                             arg;
    size_t                            total_tasks;
    _Alignas(64) atomic_size_t        next_task;
    _Alignas(64) atomic_size_t        completed_tasks;
    char                              _pad_end[64 - sizeof(atomic_size_t)];
} RCRE_WorkBatch;

typedef struct RCRE_WorkerSlotArg {
    RCRE_ThreadPool* pool;
    size_t           worker_id;
} RCRE_WorkerSlotArg;

struct RCRE_ThreadPool {
    pthread_t*          threads;
    RCRE_WorkerSlotArg* worker_args;
    size_t              num_threads;
    RCRE_QoSClass       qos;
    pthread_mutex_t     lock;
    pthread_cond_t      work_cond;
    pthread_cond_t      done_cond;
    RCRE_WorkBatch      batch;
    size_t              active_workers;
    bool                has_batch;
    bool                stop;
};

_Static_assert(offsetof(RCRE_WorkBatch, next_task) >= 64,
               "RCRE_WorkBatch.next_task must sit on its own cache line");
_Static_assert(offsetof(RCRE_WorkBatch, completed_tasks) - offsetof(RCRE_WorkBatch, next_task) >= 64,
               "RCRE_WorkBatch.completed_tasks must not share a cache line with next_task");
_Static_assert(_Alignof(struct RCRE_ThreadPool) >= 64,
               "RCRE_ThreadPool must be at least 64-byte aligned");

/* Per-thread nesting depth guard: degrades nested parallel_for calls to serial. */
static _Thread_local unsigned int s_rcre_tp_nest_depth = 0;

static void tp_apply_worker_qos(RCRE_QoSClass qos) {
#if defined(__APPLE__)
    switch (qos) {
        case RCRE_QOS_PERF:
            (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
            break;
        case RCRE_QOS_EFFICIENCY:
            (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            break;
        case RCRE_QOS_BACKGROUND:
            (void)pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
            break;
        case RCRE_QOS_DEFAULT:
        default:
            break;
    }
#elif defined(__linux__)
    struct sched_param sp = { .sched_priority = 0 };
    if (qos == RCRE_QOS_BACKGROUND) {
  #if defined(SCHED_IDLE)
        (void)pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp);
  #endif
    } else if (qos == RCRE_QOS_EFFICIENCY) {
  #if defined(SCHED_BATCH)
        (void)pthread_setschedparam(pthread_self(), SCHED_BATCH, &sp);
  #endif
    }
#else
    (void)qos;
#endif
}

static void* worker_routine(void* arg) {
    RCRE_WorkerSlotArg* slot = (RCRE_WorkerSlotArg*)arg;
    RCRE_ThreadPool* pool = slot->pool;
    size_t worker_id = slot->worker_id;
    tp_apply_worker_qos(pool->qos);

    while (true) {
        pthread_mutex_lock(&pool->lock);
        while (!pool->stop && (!pool->has_batch ||
               atomic_load_explicit(&pool->batch.next_task, memory_order_relaxed) >= pool->batch.total_tasks)) {
            pthread_cond_wait(&pool->work_cond, &pool->lock);
        }

        if (pool->stop) {
            pthread_mutex_unlock(&pool->lock);
            break;
        }

        pool->active_workers++;
        size_t total = pool->batch.total_tasks;
        rcre_task_fn fn = pool->batch.task_fn;
        rcre_task_indexed_fn fn_idx = pool->batch.task_indexed_fn;
        void* fn_arg = pool->batch.arg;
        pthread_mutex_unlock(&pool->lock);

        /* Work-stealing atomic loop with aggregated per-drain completion */
        size_t local_done = 0;
        s_rcre_tp_nest_depth++;
        while (true) {
            size_t task_id = atomic_fetch_add_explicit(&pool->batch.next_task, 1, memory_order_relaxed);
            if (task_id >= total) {
                break;
            }

            if (fn_idx) {
                fn_idx(fn_arg, task_id, worker_id);
            } else if (fn) {
                fn(fn_arg, task_id);
            }
            local_done++;
        }
        s_rcre_tp_nest_depth--;

        if (local_done > 0) {
            atomic_fetch_add_explicit(&pool->batch.completed_tasks, local_done, memory_order_release);
        }

        pthread_mutex_lock(&pool->lock);
        pool->active_workers--;
        if (pool->active_workers == 0 &&
            atomic_load_explicit(&pool->batch.completed_tasks, memory_order_acquire) >= pool->batch.total_tasks) {
            pthread_cond_broadcast(&pool->done_cond);
        }
        pthread_mutex_unlock(&pool->lock);
    }
    return NULL;
}

RCRE_NODISCARD RCRE_ThreadPool* rcre_threadpool_create_ex(size_t num_threads, RCRE_QoSClass qos) {
    if (num_threads == 0) {
        RCRE_CpuTopology topo = rcre_cpu_get_topology();
        if (qos == RCRE_QOS_PERF && topo.perf_cores > 0) {
            num_threads = (topo.perf_cores < topo.effective_quota_cores)
                          ? topo.perf_cores : topo.effective_quota_cores;
        } else if (qos == RCRE_QOS_EFFICIENCY && topo.eff_cores > 0) {
            num_threads = (topo.eff_cores < topo.effective_quota_cores)
                          ? topo.eff_cores : topo.effective_quota_cores;
        } else {
            num_threads = (topo.effective_quota_cores > 0) ? topo.effective_quota_cores : 4;
        }
    }

    RCRE_ThreadPool* pool = NULL;
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (posix_memalign((void**)&pool, 64, sizeof(RCRE_ThreadPool)) != 0) {
        return NULL;
    }
#else
    size_t aligned_sz = (sizeof(RCRE_ThreadPool) + 63U) & ~((size_t)63U);
    pool = (RCRE_ThreadPool*)aligned_alloc(64, aligned_sz);
    if (!pool) return NULL;
#endif

    pool->num_threads = num_threads;
    pool->qos = qos;
    pool->batch.task_fn = nullptr;
    pool->batch.task_indexed_fn = nullptr;
    pool->batch.arg = nullptr;
    pool->batch.total_tasks = 0;
    atomic_init(&pool->batch.next_task, 0);
    atomic_init(&pool->batch.completed_tasks, 0);
    pool->active_workers = 0;
    pool->has_batch = false;
    pool->stop = false;

    pthread_mutex_init(&pool->lock, NULL);
    pthread_cond_init(&pool->work_cond, NULL);
    pthread_cond_init(&pool->done_cond, NULL);

    pool->threads = (pthread_t*)malloc(sizeof(pthread_t) * num_threads);
    pool->worker_args = (RCRE_WorkerSlotArg*)malloc(sizeof(RCRE_WorkerSlotArg) * num_threads);
    if (!pool->threads || !pool->worker_args) {
        free(pool->threads);
        free(pool->worker_args);
        pthread_mutex_destroy(&pool->lock);
        pthread_cond_destroy(&pool->work_cond);
        pthread_cond_destroy(&pool->done_cond);
        free(pool);
        return NULL;
    }

    for (size_t i = 0; i < num_threads; ++i) {
        pool->worker_args[i].pool = pool;
        pool->worker_args[i].worker_id = i;
        if (pthread_create(&pool->threads[i], NULL, worker_routine, &pool->worker_args[i]) != 0) {
            pool->num_threads = i;
            rcre_threadpool_destroy(pool);
            return NULL;
        }
    }

    return pool;
}

RCRE_NODISCARD RCRE_ThreadPool* rcre_threadpool_create(size_t num_threads) {
    return rcre_threadpool_create_ex(num_threads, RCRE_QOS_DEFAULT);
}

RCRE_NODISCARD size_t rcre_threadpool_worker_count(const RCRE_ThreadPool* pool) {
    if (!pool || pool->num_threads <= 1) {
        return 1U;
    }
    return pool->num_threads + 1U;
}

static void rcre_tp__dispatch_batch(
    RCRE_ThreadPool* pool,
    size_t count,
    rcre_task_fn task,
    rcre_task_indexed_fn task_indexed,
    void* arg
) {
    if (count == 0 || (!task && !task_indexed)) return;

    if (!pool || pool->num_threads <= 1 || s_rcre_tp_nest_depth > 0) {
        for (size_t i = 0; i < count; ++i) {
            if (task_indexed) {
                task_indexed(arg, i, 0);
            } else {
                task(arg, i);
            }
        }
        return;
    }

    pthread_mutex_lock(&pool->lock);
    while (pool->has_batch) {
        pthread_cond_wait(&pool->done_cond, &pool->lock);
    }
    pool->batch.task_fn = task;
    pool->batch.task_indexed_fn = task_indexed;
    pool->batch.arg = arg;
    pool->batch.total_tasks = count;
    atomic_store_explicit(&pool->batch.next_task, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->batch.completed_tasks, 0, memory_order_relaxed);
    pool->has_batch = true;
    pthread_cond_broadcast(&pool->work_cond);

    /* Main thread participates as worker_id = pool->num_threads */
    size_t main_worker_id = pool->num_threads;
    pthread_mutex_unlock(&pool->lock);

    size_t local_done = 0;
    s_rcre_tp_nest_depth++;
    while (true) {
        size_t task_id = atomic_fetch_add_explicit(&pool->batch.next_task, 1, memory_order_relaxed);
        if (task_id >= count) {
            break;
        }
        if (task_indexed) {
            task_indexed(arg, task_id, main_worker_id);
        } else {
            task(arg, task_id);
        }
        local_done++;
    }
    s_rcre_tp_nest_depth--;

    if (local_done > 0) {
        atomic_fetch_add_explicit(&pool->batch.completed_tasks, local_done, memory_order_release);
    }

    /* Wait for all tasks AND all in-flight worker drains to finish */
    pthread_mutex_lock(&pool->lock);
    while (atomic_load_explicit(&pool->batch.completed_tasks, memory_order_acquire) < count ||
           pool->active_workers > 0) {
        pthread_cond_wait(&pool->done_cond, &pool->lock);
    }
    pool->has_batch = false;
    pthread_cond_broadcast(&pool->done_cond);
    pthread_mutex_unlock(&pool->lock);
}

void rcre_threadpool_parallel_for(RCRE_ThreadPool* pool, size_t count, rcre_task_fn task, void* arg) {
    rcre_tp__dispatch_batch(pool, count, task, nullptr, arg);
}

void rcre_threadpool_parallel_for_indexed(RCRE_ThreadPool* pool, size_t count,
                                          rcre_task_indexed_fn task, void* arg) {
    rcre_tp__dispatch_batch(pool, count, nullptr, task, arg);
}

typedef struct {
    rcre_tile_fn tile_fn;
    void*        arg;
    size_t       height;
    size_t       width;
    size_t       tile_h;
    size_t       tile_w;
    size_t       tiles_x;
} TileAdapterArg;

static void tile_task_adapter(void* arg, size_t task_id) {
    TileAdapterArg* t = (TileAdapterArg*)arg;
    size_t ty = task_id / t->tiles_x;
    size_t tx = task_id % t->tiles_x;

    size_t y_start = ty * t->tile_h;
    size_t y_end = y_start + t->tile_h;
    if (y_end > t->height) y_end = t->height;

    size_t x_start = tx * t->tile_w;
    size_t x_end = x_start + t->tile_w;
    if (x_end > t->width) x_end = t->width;

    t->tile_fn(t->arg, y_start, y_end, x_start, x_end);
}

void rcre_threadpool_parallel_for_2d(RCRE_ThreadPool* pool, size_t height, size_t width, 
                                     size_t tile_h, size_t tile_w, 
                                     rcre_tile_fn tile_fn, void* arg) {
    if (height == 0 || width == 0 || tile_h == 0 || tile_w == 0 || !tile_fn) {
        return;
    }

    size_t tiles_y = (height + tile_h - 1) / tile_h;
    size_t tiles_x = (width + tile_w - 1) / tile_w;
    size_t total_tiles = tiles_y * tiles_x;

    TileAdapterArg adapt_arg = {
        .tile_fn = tile_fn,
        .arg = arg,
        .height = height,
        .width = width,
        .tile_h = tile_h,
        .tile_w = tile_w,
        .tiles_x = tiles_x
    };

    rcre_threadpool_parallel_for(pool, total_tiles, tile_task_adapter, &adapt_arg);
}

void rcre_threadpool_destroy(RCRE_ThreadPool* pool) {
    if (!pool) return;

    pthread_mutex_lock(&pool->lock);
    pool->stop = true;
    pthread_cond_broadcast(&pool->work_cond);
    pthread_mutex_unlock(&pool->lock);

    for (size_t i = 0; i < pool->num_threads; ++i) {
        pthread_join(pool->threads[i], NULL);
    }

    free(pool->threads);
    free(pool->worker_args);
    pthread_mutex_destroy(&pool->lock);
    pthread_cond_destroy(&pool->work_cond);
    pthread_cond_destroy(&pool->done_cond);
    free(pool);
}
