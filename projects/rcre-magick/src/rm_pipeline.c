/**
 * @file rm_pipeline.c
 * @brief Strip-Streaming DAG Pipeline Executor vs. Eager Execution.
 *
 * Fuses contiguous sequences of point and local-stencil stages into horizontal
 * L2/L3-cache-resident strips using per-worker RCRE_Arena ping-pong buffers.
 * Top/bottom image boundaries are replicate-padded by the exact cumulative halo
 * R = sum(stage_radius), guaranteeing bit-for-bit parity with eager execution
 * while slashing intermediate memory footprint on large images.
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
#else
    return (double)clock() * 1e3 / (double)CLOCKS_PER_SEC;
#endif
}

static inline float clamp01f(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

void rm_pipeline_init(RM_Pipeline* p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->strip_height = 64;
}

RM_Status rm_pipeline_add(RM_Pipeline* p, RM_Stage stage) {
    if (!p || p->count >= RM_MAX_PIPELINE_STAGES) return RM_ERR_ARG;
    p->stages[p->count++] = stage;
    return RM_OK;
}

static bool stage_is_streamable(const RM_Stage* st) {
    switch (st->type) {
    case RM_STAGE_MODULATE:
    case RM_STAGE_GAMMA:
    case RM_STAGE_LEVEL:
    case RM_STAGE_CONTRAST:
    case RM_STAGE_NEGATE:
    case RM_STAGE_THRESHOLD:
    case RM_STAGE_COLORSPACE:
    case RM_STAGE_CONVOLVE:
    case RM_STAGE_BLUR:
    case RM_STAGE_SHARPEN:
    case RM_STAGE_MORPHOLOGY:
        return true;
    default:
        return false;
    }
}

static int stage_halo_radius(const RM_Stage* st) {
    switch (st->type) {
    case RM_STAGE_CONVOLVE:
        return st->p.convolve.ksize / 2;
    case RM_STAGE_BLUR: {
        int r = (int)ceil(3.0 * st->p.blur.sigma);
        if (r < 1) r = 1;
        if (r > 64) r = 64;
        return r;
    }
    case RM_STAGE_SHARPEN: {
        int r = (int)ceil(3.0 * st->p.sharpen.sigma);
        if (r < 1) r = 1;
        if (r > 64) r = 64;
        return r;
    }
    case RM_STAGE_MORPHOLOGY:
        return (st->p.morph.op == RM_MORPH_OPEN || st->p.morph.op == RM_MORPH_CLOSE)
               ? (2 * st->p.morph.radius) : st->p.morph.radius;
    default:
        return 0;
    }
}

static void apply_stage_strip(const RM_Stage* st, float* src, float* dst, float* aux,
                              uint32_t w, uint32_t buf_h, uint32_t channels) {
    switch (st->type) {
    case RM_STAGE_MODULATE: {
        double pb = st->p.modulate.b > 200.0 ? 200.0 : (st->p.modulate.b < 0.0 ? 0.0 : st->p.modulate.b);
        double ps = st->p.modulate.s > 200.0 ? 200.0 : (st->p.modulate.s < 0.0 ? 0.0 : st->p.modulate.s);
        double ph = st->p.modulate.h > 200.0 ? 200.0 : (st->p.modulate.h < 0.0 ? 0.0 : st->p.modulate.h);
        rm_row_modulate(dst, src, w, 0, buf_h, pb, ps, ph, channels == 1);
        break;
    }
    case RM_STAGE_GAMMA:
        rm_row_gamma(dst, src, w, 0, buf_h, (float)(1.0 / st->p.gamma.g));
        break;
    case RM_STAGE_LEVEL:
        rm_row_level(dst, src, w, 0, buf_h, st->p.level.black, st->p.level.white,
                     (float)(1.0 / st->p.level.gamma));
        break;
    case RM_STAGE_CONTRAST:
        rm_row_contrast(dst, src, w, 0, buf_h, st->p.contrast.amount);
        break;
    case RM_STAGE_NEGATE:
        rm_row_negate(dst, src, w, 0, buf_h);
        break;
    case RM_STAGE_THRESHOLD:
        rm_row_threshold(dst, src, w, 0, buf_h, clamp01f(st->p.threshold.thresh));
        break;
    case RM_STAGE_COLORSPACE:
        rm_row_colorspace(dst, src, w, 0, buf_h, st->p.colorspace.target);
        break;
    case RM_STAGE_CONVOLVE: {
        int ks = st->p.convolve.ksize;
        float knorm[49];
        int n = ks * ks;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { knorm[i] = st->p.convolve.k[i]; sum += st->p.convolve.k[i]; }
        if (st->p.convolve.auto_norm && fabs(sum) > 1e-8) {
            for (int i = 0; i < n; ++i) knorm[i] = (float)((double)knorm[i] / sum);
        }
        if (ks == 3) {
            rm_simd_convolve3x3_rows(dst, src, w, buf_h, 0, buf_h, knorm, st->p.convolve.preserve_alpha);
        } else {
            int r = ks / 2;
            for (uint32_t y = 0; y < buf_h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int ky = -r; ky <= r; ++ky) {
                        int32_t sy = (int32_t)y + ky;
                        if (sy < 0) sy = 0;
                        if (sy >= (int32_t)buf_h) sy = (int32_t)buf_h - 1;
                        for (int kx = -r; kx <= r; ++kx) {
                            int32_t sx = (int32_t)x + kx;
                            if (sx < 0) sx = 0;
                            if (sx >= (int32_t)w) sx = (int32_t)w - 1;
                            const float* sp = src + ((size_t)sy * w + (size_t)sx) * 4U;
                            float kv = knorm[(ky + r) * ks + (kx + r)];
                            acc[0] += sp[0] * kv; acc[1] += sp[1] * kv;
                            acc[2] += sp[2] * kv; acc[3] += sp[3] * kv;
                        }
                    }
                    float* dp = dst + ((size_t)y * w + (size_t)x) * 4U;
                    dp[0] = clamp01f(acc[0]); dp[1] = clamp01f(acc[1]); dp[2] = clamp01f(acc[2]);
                    dp[3] = st->p.convolve.preserve_alpha
                            ? src[((size_t)y * w + (size_t)x) * 4U + 3] : clamp01f(acc[3]);
                }
            }
        }
        break;
    }
    case RM_STAGE_BLUR: {
        float k[129];
        int r = rm_build_gaussian_kernel1d(st->p.blur.sigma, k, 64);
        rm_simd_blur_h_rows(aux, src, w, 0, buf_h, k, r, true);
        rm_simd_blur_v_rows(dst, aux, w, buf_h, 0, buf_h, k, r, true);
        break;
    }
    case RM_STAGE_SHARPEN: {
        float k[129];
        int r = rm_build_gaussian_kernel1d(st->p.sharpen.sigma, k, 64);
        rm_simd_blur_h_rows(aux, src, w, 0, buf_h, k, r, true);
        rm_simd_blur_v_rows(dst, aux, w, buf_h, 0, buf_h, k, r, true);
        size_t npx = (size_t)w * buf_h;
        float amt = (float)st->p.sharpen.amount;
        for (size_t i = 0; i < npx; ++i) {
            for (int c = 0; c < 3; ++c) {
                float o = src[i * 4U + c];
                float b = dst[i * 4U + c];
                dst[i * 4U + c] = clamp01f(o + amt * (o - b));
            }
            dst[i * 4U + 3] = src[i * 4U + 3];
        }
        break;
    }
    case RM_STAGE_MORPHOLOGY: {
        int rad = st->p.morph.radius;
        if (st->p.morph.op == RM_MORPH_ERODE || st->p.morph.op == RM_MORPH_DILATE) {
            bool dil = (st->p.morph.op == RM_MORPH_DILATE);
            rm_morph_h_rows(aux, src, w, 0, buf_h, rad, dil);
            rm_morph_v_rows(dst, aux, w, buf_h, 0, buf_h, rad, dil);
        } else {
            bool first_dil = (st->p.morph.op == RM_MORPH_CLOSE);
            rm_morph_h_rows(aux, src, w, 0, buf_h, rad, first_dil);
            rm_morph_v_rows(dst, aux, w, buf_h, 0, buf_h, rad, first_dil);
            rm_morph_h_rows(aux, dst, w, 0, buf_h, rad, !first_dil);
            rm_morph_v_rows(dst, aux, w, buf_h, 0, buf_h, rad, !first_dil);
        }
        break;
    }
    default:
        memcpy(dst, src, (size_t)w * buf_h * 4U * sizeof(float));
        break;
    }
}

typedef struct {
    const RM_Stage* stages;
    size_t          n_stages;
    const float*    src;
    float*          dst;
    uint32_t        w, h, channels;
    uint32_t        strip_h;
    int             halo;
    uint8_t**       worker_arenas;
    size_t          arena_bytes;
} StreamCtx;

static void stream_task(void* arg, size_t task_id, size_t worker_id) {
    StreamCtx* c = (StreamCtx*)arg;
    uint32_t y0 = (uint32_t)(task_id * c->strip_h);
    uint32_t y1 = y0 + c->strip_h;
    if (y1 > c->h) y1 = c->h;
    if (y0 >= y1) return;

    uint32_t out_h = y1 - y0;
    uint32_t buf_h = out_h + 2U * (uint32_t)c->halo;
    size_t buf_bytes = (size_t)c->w * buf_h * 4U * sizeof(float);

    RCRE_Arena arena;
    if (rcre_arena_from_buffer(&arena, c->worker_arenas[worker_id], c->arena_bytes) != RCRE_OK) return;
    float* a   = (float*)rcre_arena_alloc(&arena, buf_bytes, 64);
    float* b   = (float*)rcre_arena_alloc(&arena, buf_bytes, 64);
    float* aux = (float*)rcre_arena_alloc(&arena, buf_bytes, 64);
    if (!a || !b || !aux) return;

    const size_t row_bytes = (size_t)c->w * 4U * sizeof(float);
    for (uint32_t by = 0; by < buf_h; ++by) {
        int32_t sy = (int32_t)y0 + (int32_t)by - c->halo;
        if (sy < 0) sy = 0;
        if (sy >= (int32_t)c->h) sy = (int32_t)c->h - 1;
        memcpy(a + (size_t)by * c->w * 4U, c->src + (size_t)sy * c->w * 4U, row_bytes);
    }

    const bool at_top = (y0 == 0);
    const bool at_bot = (y1 == c->h);
    float* cur = a;
    float* nxt = b;
    for (size_t i = 0; i < c->n_stages; ++i) {
        apply_stage_strip(&c->stages[i], cur, nxt, aux, c->w, buf_h, c->channels);
        float* tmp = cur; cur = nxt; nxt = tmp;
        /* Keep image-edge replicate padding exact across chained stencils */
        if (at_top) {
            for (int by = 0; by < c->halo; ++by) {
                memcpy(cur + (size_t)by * c->w * 4U,
                       cur + (size_t)c->halo * c->w * 4U, row_bytes);
            }
        }
        if (at_bot) {
            uint32_t last_valid = (uint32_t)c->halo + out_h - 1U;
            for (uint32_t by = last_valid + 1U; by < buf_h; ++by) {
                memcpy(cur + (size_t)by * c->w * 4U,
                       cur + (size_t)last_valid * c->w * 4U, row_bytes);
            }
        }
    }

    /* Emit only the exact valid interior rows [halo, halo + out_h) */
    memcpy(c->dst + (size_t)y0 * c->w * 4U,
           cur + (size_t)c->halo * c->w * 4U,
           (size_t)out_h * row_bytes);
}

static RM_Status run_single_barrier_stage(const RM_Stage* st, const RM_Image* src,
                                          RM_Image* dst, RCRE_ThreadPool* pool) {
    switch (st->type) {
    case RM_STAGE_RESIZE:
        return rm_op_resize(src, dst, st->p.resize.w, st->p.resize.h, st->p.resize.filter, nullptr, pool);
    case RM_STAGE_CROP:
        return rm_op_crop(src, dst, st->p.crop.x, st->p.crop.y, st->p.crop.w, st->p.crop.h);
    case RM_STAGE_FLIP:
        return rm_op_flip(src, dst);
    case RM_STAGE_FLOP:
        return rm_op_flop(src, dst);
    case RM_STAGE_ROTATE90:
        return rm_op_rotate90(src, dst, st->p.rotate90.degrees);
    case RM_STAGE_PALETTE:
        return rm_op_palette(src, dst, st->p.palette.k, st->p.palette.epochs,
                             st->p.palette.seed, st->p.palette.dither, pool);
    case RM_STAGE_DITHER:
        return rm_op_dither_fs(src, dst, st->p.dither.levels);
    case RM_STAGE_MODULATE:
        return rm_op_modulate(src, dst, st->p.modulate.b, st->p.modulate.s, st->p.modulate.h, pool);
    case RM_STAGE_GAMMA:
        return rm_op_gamma(src, dst, st->p.gamma.g, pool);
    case RM_STAGE_LEVEL:
        return rm_op_level(src, dst, st->p.level.black, st->p.level.white, st->p.level.gamma, pool);
    case RM_STAGE_CONTRAST:
        return rm_op_contrast(src, dst, st->p.contrast.amount, pool);
    case RM_STAGE_NEGATE:
        return rm_op_negate(src, dst, pool);
    case RM_STAGE_THRESHOLD:
        return rm_op_threshold(src, dst, st->p.threshold.thresh, pool);
    case RM_STAGE_COLORSPACE:
        return rm_op_colorspace(src, dst, st->p.colorspace.target, pool);
    case RM_STAGE_CONVOLVE:
        return rm_op_convolve(src, dst, st->p.convolve.k, st->p.convolve.ksize,
                              st->p.convolve.auto_norm, st->p.convolve.preserve_alpha, pool);
    case RM_STAGE_BLUR:
        return rm_op_blur(src, dst, st->p.blur.sigma, pool);
    case RM_STAGE_SHARPEN:
        return rm_op_sharpen(src, dst, st->p.sharpen.sigma, st->p.sharpen.amount, pool);
    case RM_STAGE_MORPHOLOGY:
        return rm_op_morphology(src, dst, st->p.morph.op, st->p.morph.radius, pool);
    default:
        return RM_ERR_UNSUPPORTED;
    }
}

RM_Status rm_pipeline_run_eager(const RM_Pipeline* p, const RM_Image* src,
                                RM_Image* dst, RCRE_ThreadPool* pool,
                                RM_PipelineStats* stats) {
    if (!p || !src || !src->data || !dst) return RM_ERR_ARG;
    double t0 = now_ms();
    RM_PipelineStats st_out;
    memset(&st_out, 0, sizeof(st_out));

    if (p->count == 0) {
        RM_Status st = (dst == src) ? RM_OK : rm_image_clone(src, dst);
        st_out.elapsed_ms = now_ms() - t0;
        if (stats) *stats = st_out;
        return st;
    }

    RM_Image cur;
    RM_Status st = rm_image_clone(src, &cur);
    if (st != RM_OK) return st;

    size_t peak = 0;
    for (size_t i = 0; i < p->count; ++i) {
        RM_Image nxt;
        size_t cur_bytes = (size_t)cur.w * cur.h * 4U * sizeof(float);
        st = run_single_barrier_stage(&p->stages[i], &cur, &nxt, pool);
        if (st != RM_OK) { rm_image_destroy(&cur); return st; }
        size_t nxt_bytes = (size_t)nxt.w * nxt.h * 4U * sizeof(float);
        if (cur_bytes + nxt_bytes > peak) peak = cur_bytes + nxt_bytes;
        st_out.eager_equiv_bytes += nxt_bytes;
        rm_image_destroy(&cur);
        cur = nxt;
        st_out.barrier_flushes++;
    }
    st_out.peak_scratch_bytes = peak;
    st_out.elapsed_ms = now_ms() - t0;
    if (dst == src) rm_image_destroy(dst);
    *dst = cur;
    if (stats) *stats = st_out;
    return RM_OK;
}

RM_Status rm_pipeline_run_stream(const RM_Pipeline* p, const RM_Image* src,
                                 RM_Image* dst, RCRE_ThreadPool* pool,
                                 RM_PipelineStats* stats) {
    if (!p || !src || !src->data || !dst) return RM_ERR_ARG;
    double t0 = now_ms();
    RM_PipelineStats st_out;
    memset(&st_out, 0, sizeof(st_out));

    if (p->count == 0) {
        RM_Status st = (dst == src) ? RM_OK : rm_image_clone(src, dst);
        st_out.elapsed_ms = now_ms() - t0;
        if (stats) *stats = st_out;
        return st;
    }

    uint32_t strip_h = p->strip_height ? p->strip_height : 64U;
    size_t n_workers = 1U;
#ifndef __EMSCRIPTEN__
    if (pool) n_workers = rcre_threadpool_worker_count(pool);
#endif

    RM_Image cur;
    RM_Status st = rm_image_clone(src, &cur);
    if (st != RM_OK) return st;

    size_t idx = 0;
    while (idx < p->count) {
        if (!stage_is_streamable(&p->stages[idx])) {
            RM_Image nxt;
            st = run_single_barrier_stage(&p->stages[idx], &cur, &nxt, pool);
            if (st != RM_OK) { rm_image_destroy(&cur); return st; }
            size_t nb = (size_t)nxt.w * nxt.h * 4U * sizeof(float);
            st_out.eager_equiv_bytes += nb;
            if (nb > st_out.peak_scratch_bytes) st_out.peak_scratch_bytes = nb;
            rm_image_destroy(&cur);
            cur = nxt;
            st_out.barrier_flushes++;
            idx++;
            continue;
        }

        size_t end = idx;
        int halo = 0;
        while (end < p->count && stage_is_streamable(&p->stages[end])) {
            halo += stage_halo_radius(&p->stages[end]);
            end++;
        }
        size_t seg_len = end - idx;
        st_out.fused_segments++;
        st_out.eager_equiv_bytes += seg_len * (size_t)cur.w * cur.h * 4U * sizeof(float);

        uint32_t buf_h = strip_h + 2U * (uint32_t)halo;
        size_t buf_bytes = (size_t)cur.w * buf_h * 4U * sizeof(float);
        size_t per_worker_arena = buf_bytes * 3U + 4096U;
        if (per_worker_arena > st_out.peak_scratch_bytes) {
            st_out.peak_scratch_bytes = per_worker_arena;
        }

        RM_Image nxt;
        st = rm_image_create(&nxt, cur.w, cur.h, cur.channels, cur.bit_depth);
        if (st != RM_OK) { rm_image_destroy(&cur); return st; }
        nxt.colorspace = cur.colorspace;
        for (size_t s = idx; s < end; ++s) {
            if (p->stages[s].type == RM_STAGE_COLORSPACE) {
                nxt.colorspace = p->stages[s].p.colorspace.target;
                if (nxt.colorspace == RM_CS_GRAY) nxt.channels = (cur.channels == 4) ? 4 : 1;
            } else if (p->stages[s].type == RM_STAGE_THRESHOLD) {
                nxt.colorspace = RM_CS_GRAY;
            }
        }

        uint8_t** arenas = (uint8_t**)calloc(n_workers, sizeof(uint8_t*));
        if (!arenas) { rm_image_destroy(&nxt); rm_image_destroy(&cur); return RM_ERR_MEMORY; }
        for (size_t w = 0; w < n_workers; ++w) {
            arenas[w] = (uint8_t*)malloc(per_worker_arena);
            if (!arenas[w]) {
                for (size_t j = 0; j < w; ++j) free(arenas[j]);
                free(arenas);
                rm_image_destroy(&nxt);
                rm_image_destroy(&cur);
                return RM_ERR_MEMORY;
            }
        }

        StreamCtx sctx = {
            .stages        = &p->stages[idx],
            .n_stages      = seg_len,
            .src           = cur.data,
            .dst           = nxt.data,
            .w             = cur.w,
            .h             = cur.h,
            .channels      = cur.channels,
            .strip_h       = strip_h,
            .halo          = halo,
            .worker_arenas = arenas,
            .arena_bytes   = per_worker_arena
        };
        size_t n_strips = ((size_t)cur.h + strip_h - 1U) / strip_h;
        st_out.strips_processed += n_strips;

#ifdef __EMSCRIPTEN__
        for (size_t s = 0; s < n_strips; ++s) stream_task(&sctx, s, 0);
#else
        if (!pool || n_strips < 2) {
            for (size_t s = 0; s < n_strips; ++s) stream_task(&sctx, s, 0);
        } else {
            rcre_threadpool_parallel_for_indexed(pool, n_strips, stream_task, &sctx);
        }
#endif

        for (size_t w = 0; w < n_workers; ++w) free(arenas[w]);
        free(arenas);
        rm_image_destroy(&cur);
        cur = nxt;
        idx = end;
    }

    st_out.elapsed_ms = now_ms() - t0;
    if (dst == src) rm_image_destroy(dst);
    *dst = cur;
    if (stats) *stats = st_out;
    return RM_OK;
}
