/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */

/**
 * @file inpaint.c
 * @brief Phase R2: Telea FMM, Harmonic/Biharmonic PDE, Criminisi Exemplar & PatchMatch Inpainting
 */

#include "rcre_recon.h"
#include <math.h>
#include <string.h>

/* ========================================================================= */
/* Internal Helpers (unique prefix: recon_inpaint_)                          */
/* ========================================================================= */

enum {
    RECON_FMM_KNOWN   = 0,
    RECON_FMM_BAND    = 1,
    RECON_FMM_UNKNOWN = 2
};

typedef struct {
    size_t idx;
    float  t;
} ReconFMMNode;

typedef struct {
    ReconFMMNode* data;
    size_t        size;
    size_t        cap;
} ReconFMMHeap;

static void recon_inpaint_heap_push(ReconFMMHeap* h, size_t idx, float t) {
    if (h->size >= h->cap) return;
    size_t i = h->size++;
    h->data[i] = (ReconFMMNode){ .idx = idx, .t = t };
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (h->data[p].t <= h->data[i].t) break;
        ReconFMMNode tmp = h->data[p];
        h->data[p] = h->data[i];
        h->data[i] = tmp;
        i = p;
    }
}

static ReconFMMNode recon_inpaint_heap_pop(ReconFMMHeap* h) {
    ReconFMMNode top = h->data[0];
    h->data[0] = h->data[--h->size];
    size_t i = 0;
    for (;;) {
        size_t l = (i << 1) + 1;
        size_t r = l + 1;
        size_t s = i;
        if (l < h->size && h->data[l].t < h->data[s].t) s = l;
        if (r < h->size && h->data[r].t < h->data[s].t) s = r;
        if (s == i) break;
        ReconFMMNode tmp = h->data[i];
        h->data[i] = h->data[s];
        h->data[s] = tmp;
        i = s;
    }
    return top;
}

static float recon_inpaint_solve_eikonal(
    const float* T,
    const uint8_t* flag,
    size_t h,
    size_t w,
    size_t y1,
    size_t x1,
    size_t y2,
    size_t x2
) {
    const float big = 1e6f;
    bool k1 = (y1 < h && x1 < w && flag[y1 * w + x1] == RECON_FMM_KNOWN);
    bool k2 = (y2 < h && x2 < w && flag[y2 * w + x2] == RECON_FMM_KNOWN);
    if (k1 && k2) {
        float t1 = T[y1 * w + x1];
        float t2 = T[y2 * w + x2];
        float r = sqrtf(fmaxf(2.0f - (t1 - t2) * (t1 - t2), 0.0f));
        float s = 0.5f * (t1 + t2 + r);
        if (s >= t1 && s >= t2) return s;
        return (t1 < t2 ? t1 : t2) + 1.0f;
    }
    if (k1) return T[y1 * w + x1] + 1.0f;
    if (k2) return T[y2 * w + x2] + 1.0f;
    return big;
}

static float recon_inpaint_fmm_distance(
    const float* T,
    const uint8_t* flag,
    size_t h,
    size_t w,
    size_t y,
    size_t x
) {
    size_t ym = (y > 0) ? (y - 1) : h;
    size_t yp = (y + 1 < h) ? (y + 1) : h;
    size_t xm = (x > 0) ? (x - 1) : w;
    size_t xp = (x + 1 < w) ? (x + 1) : w;

    float d0 = recon_inpaint_solve_eikonal(T, flag, h, w, ym, x, y, xm);
    float d1 = recon_inpaint_solve_eikonal(T, flag, h, w, yp, x, y, xm);
    float d2 = recon_inpaint_solve_eikonal(T, flag, h, w, ym, x, y, xp);
    float d3 = recon_inpaint_solve_eikonal(T, flag, h, w, yp, x, y, xp);
    float m01 = d0 < d1 ? d0 : d1;
    float m23 = d2 < d3 ? d2 : d3;
    return m01 < m23 ? m01 : m23;
}

/* ========================================================================= */
/* 1. Telea Fast Marching Method (FMM) Inpainting                            */
/* ========================================================================= */

bool rcre_recon_inpaint_telea(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    size_t radius
) {
    if (!scratch || !in || !mask || !out || channels == 0 || height == 0 || width == 0) return false;
    if (radius == 0) radius = 3;

    size_t hw = height * width;
    if (out != in) memcpy(out, in, channels * hw * sizeof(float));

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    uint8_t* flag = (uint8_t*)rcre_arena_alloc(scratch, hw * sizeof(uint8_t), 64);
    float* T = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
    /* Allow duplicate heap entries on decrease-key up to 8*hw */
    size_t heap_cap = hw * 8 + 64;
    ReconFMMNode* heap_buf = (ReconFMMNode*)rcre_arena_alloc(scratch, heap_cap * sizeof(ReconFMMNode), 64);
    if (!flag || !T || !heap_buf) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    for (size_t i = 0; i < hw; ++i) {
        if (mask[i] > 0.5f) {
            flag[i] = RECON_FMM_KNOWN;
            T[i] = 0.0f;
        } else {
            flag[i] = RECON_FMM_UNKNOWN;
            T[i] = 1e6f;
        }
    }

    ReconFMMHeap heap = { .data = heap_buf, .size = 0, .cap = heap_cap };
    static const ptrdiff_t dy4[4] = { -1, 1, 0, 0 };
    static const ptrdiff_t dx4[4] = { 0, 0, -1, 1 };

    /* Seed narrow band with unknown pixels 4-adjacent to known pixels */
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            size_t idx = y * width + x;
            if (flag[idx] != RECON_FMM_UNKNOWN) continue;
            bool touches_known = false;
            for (int d = 0; d < 4; ++d) {
                ptrdiff_t ny = (ptrdiff_t)y + dy4[d];
                ptrdiff_t nx = (ptrdiff_t)x + dx4[d];
                if (ny >= 0 && ny < (ptrdiff_t)height && nx >= 0 && nx < (ptrdiff_t)width) {
                    if (flag[(size_t)ny * width + (size_t)nx] == RECON_FMM_KNOWN) {
                        touches_known = true;
                        break;
                    }
                }
            }
            if (touches_known) {
                flag[idx] = RECON_FMM_BAND;
                T[idx] = recon_inpaint_fmm_distance(T, flag, height, width, y, x);
                recon_inpaint_heap_push(&heap, idx, T[idx]);
            }
        }
    }

    ptrdiff_t rad = (ptrdiff_t)radius;
    double rad2 = (double)(radius * radius);

    while (heap.size > 0) {
        ReconFMMNode cur = recon_inpaint_heap_pop(&heap);
        size_t idx = cur.idx;
        if (flag[idx] == RECON_FMM_KNOWN) continue;

        size_t y = idx / width;
        size_t x = idx % width;

        /* Estimate normal grad(T) at (y, x) */
        double grad_tx = 0.0, grad_ty = 0.0;
        if (x > 0 && x + 1 < width && flag[y * width + x - 1] == RECON_FMM_KNOWN && flag[y * width + x + 1] == RECON_FMM_KNOWN) {
            grad_tx = 0.5 * ((double)T[y * width + x + 1] - (double)T[y * width + x - 1]);
        } else if (x > 0 && flag[y * width + x - 1] == RECON_FMM_KNOWN) {
            grad_tx = (double)T[idx] - (double)T[y * width + x - 1];
        } else if (x + 1 < width && flag[y * width + x + 1] == RECON_FMM_KNOWN) {
            grad_tx = (double)T[y * width + x + 1] - (double)T[idx];
        }
        if (y > 0 && y + 1 < height && flag[(y - 1) * width + x] == RECON_FMM_KNOWN && flag[(y + 1) * width + x] == RECON_FMM_KNOWN) {
            grad_ty = 0.5 * ((double)T[(y + 1) * width + x] - (double)T[(y - 1) * width + x]);
        } else if (y > 0 && flag[(y - 1) * width + x] == RECON_FMM_KNOWN) {
            grad_ty = (double)T[idx] - (double)T[(y - 1) * width + x];
        } else if (y + 1 < height && flag[(y + 1) * width + x] == RECON_FMM_KNOWN) {
            grad_ty = (double)T[(y + 1) * width + x] - (double)T[idx];
        }
        double gn = hypot(grad_tx, grad_ty);
        if (gn > 1e-8) { grad_tx /= gn; grad_ty /= gn; }

        /* Telea weighted gradient transport over known neighbors within radius */
        for (size_t c = 0; c < channels; ++c) {
            float* oc = out + c * hw;
            double ia_num = 0.0;
            double w_sum = 0.0;

            for (ptrdiff_t dy = -rad; dy <= rad; ++dy) {
                ptrdiff_t qy = (ptrdiff_t)y + dy;
                if (qy < 0 || qy >= (ptrdiff_t)height) continue;
                for (ptrdiff_t dx = -rad; dx <= rad; ++dx) {
                    ptrdiff_t qx = (ptrdiff_t)x + dx;
                    if (qx < 0 || qx >= (ptrdiff_t)width) continue;
                    double r2 = (double)(dy * dy + dx * dx);
                    if (r2 == 0.0 || r2 > rad2) continue;
                    size_t qidx = (size_t)qy * width + (size_t)qx;
                    if (flag[qidx] != RECON_FMM_KNOWN) continue;

                    double r_len = sqrt(r2);
                    double rx = (double)((ptrdiff_t)x - qx);
                    double ry = (double)((ptrdiff_t)y - qy);
                    double dir = fabs((rx * grad_tx + ry * grad_ty) / r_len);
                    if (dir < 1e-6) dir = 1e-6;
                    double dst = 1.0 / (r2 * r_len);
                    double lev = 1.0 / (1.0 + fabs((double)T[idx] - (double)T[qidx]));
                    double wgt = dir * dst * lev;

                    /* Image gradient at q using known neighbors */
                    double gix = 0.0, giy = 0.0;
                    if (qx > 0 && qx + 1 < (ptrdiff_t)width &&
                        flag[(size_t)qy * width + (size_t)(qx - 1)] == RECON_FMM_KNOWN &&
                        flag[(size_t)qy * width + (size_t)(qx + 1)] == RECON_FMM_KNOWN) {
                        gix = 0.5 * ((double)oc[(size_t)qy * width + (size_t)(qx + 1)] -
                                     (double)oc[(size_t)qy * width + (size_t)(qx - 1)]);
                    }
                    if (qy > 0 && qy + 1 < (ptrdiff_t)height &&
                        flag[(size_t)(qy - 1) * width + (size_t)qx] == RECON_FMM_KNOWN &&
                        flag[(size_t)(qy + 1) * width + (size_t)qx] == RECON_FMM_KNOWN) {
                        giy = 0.5 * ((double)oc[(size_t)(qy + 1) * width + (size_t)qx] -
                                     (double)oc[(size_t)(qy - 1) * width + (size_t)qx]);
                    }

                    double val = (double)oc[qidx] + gix * rx + giy * ry;
                    ia_num += wgt * val;
                    w_sum += wgt;
                }
            }
            if (w_sum > 1e-12) {
                double v = ia_num / w_sum;
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                oc[idx] = (float)v;
            }
        }

        flag[idx] = RECON_FMM_KNOWN;

        /* Advance narrow band to 4-neighbors */
        for (int d = 0; d < 4; ++d) {
            ptrdiff_t ny = (ptrdiff_t)y + dy4[d];
            ptrdiff_t nx = (ptrdiff_t)x + dx4[d];
            if (ny < 0 || ny >= (ptrdiff_t)height || nx < 0 || nx >= (ptrdiff_t)width) continue;
            size_t nidx = (size_t)ny * width + (size_t)nx;
            if (flag[nidx] == RECON_FMM_KNOWN) continue;
            float new_t = recon_inpaint_fmm_distance(T, flag, height, width, (size_t)ny, (size_t)nx);
            if (flag[nidx] == RECON_FMM_UNKNOWN || new_t < T[nidx]) {
                T[nidx] = new_t;
                flag[nidx] = RECON_FMM_BAND;
                recon_inpaint_heap_push(&heap, nidx, new_t);
            }
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 2. Harmonic (order=1) & Biharmonic (order=2) PDE Inpainting               */
/* ========================================================================= */

bool rcre_recon_inpaint_harmonic(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    int order,
    size_t max_iters,
    double tol
) {
    if (!scratch || !in || !mask || !out || channels == 0 || height == 0 || width == 0) return false;
    if (order != 1 && order != 2) return false;
    if (max_iters == 0) max_iters = 400;
    if (tol <= 0.0) tol = 1e-5;

    /* Warm-start with Telea FMM for rapid PDE convergence */
    if (!rcre_recon_inpaint_telea(scratch, in, mask, out, channels, height, width, 3)) {
        return false;
    }

    size_t hw = height * width;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    double* u = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    double* v = (order == 2) ? (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64) : nullptr;
    if (!u || (order == 2 && !v)) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    const double omega = (order == 1) ? 1.75 : 1.0;

    for (size_t c = 0; c < channels; ++c) {
        float* oc = out + c * hw;
        for (size_t i = 0; i < hw; ++i) u[i] = (double)oc[i];

        if (order == 1) {
            /* Red-Black SOR for discrete Laplace equation Delta u = 0 */
            for (size_t it = 0; it < max_iters; ++it) {
                double max_diff = 0.0;
                for (int color = 0; color < 2; ++color) {
                    for (size_t y = 0; y < height; ++y) {
                        for (size_t x = (y + (size_t)color) & 1u; x < width; x += 2) {
                            size_t idx = y * width + x;
                            if (mask[idx] > 0.5f) continue;
                            double sum = 0.0;
                            int cnt = 0;
                            if (y > 0) { sum += u[idx - width]; cnt++; }
                            if (y + 1 < height) { sum += u[idx + width]; cnt++; }
                            if (x > 0) { sum += u[idx - 1]; cnt++; }
                            if (x + 1 < width) { sum += u[idx + 1]; cnt++; }
                            if (cnt == 0) continue;
                            double gs = sum / (double)cnt;
                            double next = u[idx] + omega * (gs - u[idx]);
                            double diff = fabs(next - u[idx]);
                            if (diff > max_diff) max_diff = diff;
                            u[idx] = next;
                        }
                    }
                }
                if (max_diff < tol) break;
            }
        } else {
            /* Biharmonic Delta^2 u = 0 via damped (omega = 0.5) 13-point stencil:
             * lambda_max(Delta_h^2) = 64 -> undamped Jacobi (64/20 = 3.2) diverges,
             * while omega = 0.5 gives spectral radius < 1 and monotone convergence. */
            const double biharm_omega = 0.5;
            for (size_t it = 0; it < max_iters; ++it) {
                memcpy(v, u, hw * sizeof(double));
                double max_diff = 0.0;
                for (size_t y = 0; y < height; ++y) {
                    for (size_t x = 0; x < width; ++x) {
                        size_t idx = y * width + x;
                        if (mask[idx] > 0.5f) continue;
                        if (y >= 2 && y + 2 < height && x >= 2 && x + 2 < width) {
                            double n1 = v[(y - 1) * width + x] + v[(y + 1) * width + x] +
                                        v[y * width + (x - 1)] + v[y * width + (x + 1)];
                            double d1 = v[(y - 1) * width + (x - 1)] + v[(y - 1) * width + (x + 1)] +
                                        v[(y + 1) * width + (x - 1)] + v[(y + 1) * width + (x + 1)];
                            double n2 = v[(y - 2) * width + x] + v[(y + 2) * width + x] +
                                        v[y * width + (x - 2)] + v[y * width + (x + 2)];
                            /* 20*u = 8*n1 - 2*d1 - n2 */
                            double target = (8.0 * n1 - 2.0 * d1 - n2) / 20.0;
                            double next = v[idx] + biharm_omega * (target - v[idx]);
                            double diff = fabs(next - v[idx]);
                            if (diff > max_diff) max_diff = diff;
                            u[idx] = next;
                        } else {
                            /* Fallback harmonic at 2-pixel image border */
                            double sum = 0.0;
                            int cnt = 0;
                            if (y > 0) { sum += v[idx - width]; cnt++; }
                            if (y + 1 < height) { sum += v[idx + width]; cnt++; }
                            if (x > 0) { sum += v[idx - 1]; cnt++; }
                            if (x + 1 < width) { sum += v[idx + 1]; cnt++; }
                            if (cnt > 0) u[idx] = sum / (double)cnt;
                        }
                    }
                }
                if (max_diff < tol) break;
            }
        }

        for (size_t i = 0; i < hw; ++i) {
            if (mask[i] <= 0.5f) {
                double val = u[i];
                if (val < 0.0) val = 0.0;
                if (val > 1.0) val = 1.0;
                oc[i] = (float)val;
            }
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 3. Criminisi Exemplar-Based Inpainting (2004)                             */
/* ========================================================================= */

bool rcre_recon_inpaint_criminisi(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    const RCRE_ReconCriminisiConfig* cfg_in
) {
    if (!scratch || !in || !mask || !out || channels == 0 || height == 0 || width == 0) return false;

    RCRE_ReconCriminisiConfig cfg = { .patch_rad = 3, .search_rad = 0 };
    if (cfg_in) cfg = *cfg_in;
    size_t pr = cfg.patch_rad > 0 ? cfg.patch_rad : 3;
    if (2 * pr + 1 >= height || 2 * pr + 1 >= width) {
        pr = (height < width ? height : width) / 4;
        if (pr == 0) return rcre_recon_inpaint_telea(scratch, in, mask, out, channels, height, width, 2);
    }

    size_t hw = height * width;
    if (out != in) memcpy(out, in, channels * hw * sizeof(float));

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    uint8_t* filled = (uint8_t*)rcre_arena_alloc(scratch, hw * sizeof(uint8_t), 64);
    uint8_t* valid_src = (uint8_t*)rcre_arena_alloc(scratch, hw * sizeof(uint8_t), 64);
    float* conf = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64);
    if (!filled || !valid_src || !conf) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    size_t remaining = 0;
    for (size_t i = 0; i < hw; ++i) {
        if (mask[i] > 0.5f) {
            filled[i] = 1;
            conf[i] = 1.0f;
        } else {
            filled[i] = 0;
            conf[i] = 0.0f;
            remaining++;
        }
    }
    if (remaining == 0) {
        rcre_arena_temp_end(tmp);
        return true;
    }

    /* Precompute centers of completely known source patches (never overlap initial hole) */
    memset(valid_src, 0, hw * sizeof(uint8_t));
    size_t num_valid_src = 0;
    for (size_t y = pr; y + pr < height; ++y) {
        for (size_t x = pr; x + pr < width; ++x) {
            bool ok = true;
            for (ptrdiff_t dy = -(ptrdiff_t)pr; dy <= (ptrdiff_t)pr && ok; ++dy) {
                for (ptrdiff_t dx = -(ptrdiff_t)pr; dx <= (ptrdiff_t)pr; ++dx) {
                    if (mask[(size_t)((ptrdiff_t)y + dy) * width + (size_t)((ptrdiff_t)x + dx)] <= 0.5f) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                valid_src[y * width + x] = 1;
                num_valid_src++;
            }
        }
    }
    if (num_valid_src == 0) {
        rcre_arena_temp_end(tmp);
        return rcre_recon_inpaint_telea(scratch, in, mask, out, channels, height, width, 3);
    }

    ptrdiff_t ipr = (ptrdiff_t)pr;
    double patch_area = (double)((2 * pr + 1) * (2 * pr + 1));

    while (remaining > 0) {
        /* 1. Find highest-priority boundary pixel p* = argmax C(p) * D(p) */
        bool found_front = false;
        size_t best_y = 0, best_x = 0;
        double best_prio = -1.0;
        float best_conf = 0.0f;

        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                size_t idx = y * width + x;
                if (filled[idx]) continue;
                bool on_front = (y > 0 && filled[idx - width]) ||
                                (y + 1 < height && filled[idx + width]) ||
                                (x > 0 && filled[idx - 1]) ||
                                (x + 1 < width && filled[idx + 1]);
                if (!on_front) continue;

                /* Confidence C(p) */
                double c_sum = 0.0;
                /* Normal n_p = grad(filled) */
                double nx = ((x + 1 < width ? (double)filled[idx + 1] : 1.0) -
                             (x > 0 ? (double)filled[idx - 1] : 1.0)) * 0.5;
                double ny = ((y + 1 < height ? (double)filled[idx + width] : 1.0) -
                             (y > 0 ? (double)filled[idx - width] : 1.0)) * 0.5;
                double nlen = hypot(nx, ny);
                if (nlen > 1e-8) { nx /= nlen; ny /= nlen; }

                /* Strongest isophote in known part of patch */
                double max_iso_dot = 0.01;
                for (ptrdiff_t dy = -ipr; dy <= ipr; ++dy) {
                    ptrdiff_t py = (ptrdiff_t)y + dy;
                    if (py < 0 || py >= (ptrdiff_t)height) continue;
                    for (ptrdiff_t dx = -ipr; dx <= ipr; ++dx) {
                        ptrdiff_t px = (ptrdiff_t)x + dx;
                        if (px < 0 || px >= (ptrdiff_t)width) continue;
                        size_t pidx = (size_t)py * width + (size_t)px;
                        if (!filled[pidx]) continue;
                        c_sum += (double)conf[pidx];
                        if (px > 0 && px + 1 < (ptrdiff_t)width && py > 0 && py + 1 < (ptrdiff_t)height &&
                            filled[pidx - 1] && filled[pidx + 1] && filled[pidx - width] && filled[pidx + width]) {
                            double gx = 0.0, gy = 0.0;
                            for (size_t c = 0; c < channels; ++c) {
                                const float* oc = out + c * hw;
                                gx += 0.5 * ((double)oc[pidx + 1] - (double)oc[pidx - 1]);
                                gy += 0.5 * ((double)oc[pidx + width] - (double)oc[pidx - width]);
                            }
                            gx /= (double)channels;
                            gy /= (double)channels;
                            /* Isophote = (-gy, gx) */
                            double d = fabs((-gy) * nx + gx * ny);
                            if (d > max_iso_dot) max_iso_dot = d;
                        }
                    }
                }
                double cp = c_sum / patch_area;
                double prio = cp * max_iso_dot;
                if (!found_front || prio > best_prio) {
                    found_front = true;
                    best_prio = prio;
                    best_y = y;
                    best_x = x;
                    best_conf = (float)cp;
                }
            }
        }
        if (!found_front) break;

        /* 2. Search best exemplar source patch q* minimizing SSD on known pixels */
        size_t sy0 = pr, sy1 = height - pr - 1;
        size_t sx0 = pr, sx1 = width - pr - 1;
        if (cfg.search_rad > 0) {
            size_t sr = cfg.search_rad;
            if (best_y > sr + pr) sy0 = best_y - sr;
            if (best_y + sr < sy1) sy1 = best_y + sr;
            if (best_x > sr + pr) sx0 = best_x - sr;
            if (best_x + sr < sx1) sx1 = best_x + sr;
        }

        size_t src_y = pr, src_x = pr;
        double best_ssd = 1e30;
        bool found_src = false;

        for (size_t qy = sy0; qy <= sy1; ++qy) {
            for (size_t qx = sx0; qx <= sx1; ++qx) {
                if (!valid_src[qy * width + qx]) continue;
                double ssd = 0.0;
                for (ptrdiff_t dy = -ipr; dy <= ipr; ++dy) {
                    ptrdiff_t ty = (ptrdiff_t)best_y + dy;
                    if (ty < 0 || ty >= (ptrdiff_t)height) continue;
                    size_t src_row = (size_t)((ptrdiff_t)qy + dy) * width;
                    size_t dst_row = (size_t)ty * width;
                    for (ptrdiff_t dx = -ipr; dx <= ipr; ++dx) {
                        ptrdiff_t tx = (ptrdiff_t)best_x + dx;
                        if (tx < 0 || tx >= (ptrdiff_t)width) continue;
                        size_t tidx = dst_row + (size_t)tx;
                        if (!filled[tidx]) continue;
                        size_t sidx = src_row + (size_t)((ptrdiff_t)qx + dx);
                        for (size_t c = 0; c < channels; ++c) {
                            double d = (double)out[c * hw + tidx] - (double)out[c * hw + sidx];
                            ssd += d * d;
                        }
                    }
                    if (ssd >= best_ssd) break;
                }
                if (ssd < best_ssd) {
                    best_ssd = ssd;
                    src_y = qy;
                    src_x = qx;
                    found_src = true;
                }
            }
        }
        if (!found_src) {
            /* Fall back to full scan if local search window had no fully valid source patch */
            for (size_t qy = pr; qy + pr < height; ++qy) {
                for (size_t qx = pr; qx + pr < width; ++qx) {
                    if (valid_src[qy * width + qx]) { src_y = qy; src_x = qx; found_src = true; break; }
                }
                if (found_src) break;
            }
            if (!found_src) break;
        }

        /* 3. Copy missing pixels from best source patch and update confidence */
        size_t newly_filled = 0;
        for (ptrdiff_t dy = -ipr; dy <= ipr; ++dy) {
            ptrdiff_t ty = (ptrdiff_t)best_y + dy;
            if (ty < 0 || ty >= (ptrdiff_t)height) continue;
            for (ptrdiff_t dx = -ipr; dx <= ipr; ++dx) {
                ptrdiff_t tx = (ptrdiff_t)best_x + dx;
                if (tx < 0 || tx >= (ptrdiff_t)width) continue;
                size_t tidx = (size_t)ty * width + (size_t)tx;
                if (filled[tidx]) continue;
                size_t sidx = (size_t)((ptrdiff_t)src_y + dy) * width + (size_t)((ptrdiff_t)src_x + dx);
                for (size_t c = 0; c < channels; ++c) {
                    out[c * hw + tidx] = out[c * hw + sidx];
                }
                filled[tidx] = 1;
                conf[tidx] = best_conf;
                newly_filled++;
            }
        }
        if (newly_filled == 0) break;
        remaining -= newly_filled;
    }

    rcre_arena_temp_end(tmp);
    return true;
}

/* ========================================================================= */
/* 4. Barnes et al. (2009) PatchMatch NNF & Patch-Voting Inpainting          */
/* ========================================================================= */

static float recon_inpaint_patch_ssd(
    const float* dst,
    const float* src,
    size_t channels,
    size_t h,
    size_t w,
    size_t dy0,
    size_t dx0,
    size_t sy0,
    size_t sx0,
    size_t pr
) {
    size_t hw = h * w;
    double acc = 0.0;
    size_t cnt = 0;
    ptrdiff_t ipr = (ptrdiff_t)pr;
    for (ptrdiff_t dy = -ipr; dy <= ipr; ++dy) {
        ptrdiff_t ty = (ptrdiff_t)dy0 + dy;
        ptrdiff_t sy = (ptrdiff_t)sy0 + dy;
        if (ty < 0 || ty >= (ptrdiff_t)h || sy < 0 || sy >= (ptrdiff_t)h) continue;
        for (ptrdiff_t dx = -ipr; dx <= ipr; ++dx) {
            ptrdiff_t tx = (ptrdiff_t)dx0 + dx;
            ptrdiff_t sx = (ptrdiff_t)sx0 + dx;
            if (tx < 0 || tx >= (ptrdiff_t)w || sx < 0 || sx >= (ptrdiff_t)w) continue;
            size_t ti = (size_t)ty * w + (size_t)tx;
            size_t si = (size_t)sy * w + (size_t)sx;
            for (size_t c = 0; c < channels; ++c) {
                double d = (double)dst[c * hw + ti] - (double)src[c * hw + si];
                acc += d * d;
            }
            cnt++;
        }
    }
    return cnt > 0 ? (float)(acc / (double)(cnt * channels)) : 1e30f;
}

bool rcre_recon_patchmatch_nnf(
    RCRE_Arena* scratch,
    const float* dst,
    const float* src,
    const float* src_valid_mask,
    size_t channels,
    size_t height,
    size_t width,
    size_t patch_rad,
    size_t iters,
    uint64_t seed,
    RCRE_ReconPatchMatchNNF* out_nnf
) {
    if (!scratch || !dst || !src || !out_nnf || channels == 0 || height == 0 || width == 0) return false;
    if (!out_nnf->off_y || !out_nnf->off_x || !out_nnf->dist) return false;
    if (iters == 0) iters = 4;

    size_t hw = height * width;
    out_nnf->height = height;
    out_nnf->width = width;

    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    uint8_t* valid = (uint8_t*)rcre_arena_alloc(scratch, hw * sizeof(uint8_t), 64);
    size_t* valid_list = (size_t*)rcre_arena_alloc(scratch, hw * sizeof(size_t), 64);
    if (!valid || !valid_list) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    size_t valid_count = 0;
    ptrdiff_t ipr = (ptrdiff_t)patch_rad;
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            bool ok = true;
            if (src_valid_mask) {
                for (ptrdiff_t dy = -ipr; dy <= ipr && ok; ++dy) {
                    ptrdiff_t py = (ptrdiff_t)y + dy;
                    if (py < 0 || py >= (ptrdiff_t)height) { ok = false; break; }
                    for (ptrdiff_t dx = -ipr; dx <= ipr; ++dx) {
                        ptrdiff_t px = (ptrdiff_t)x + dx;
                        if (px < 0 || px >= (ptrdiff_t)width ||
                            src_valid_mask[(size_t)py * width + (size_t)px] <= 0.5f) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            valid[y * width + x] = ok ? 1 : 0;
            if (ok) valid_list[valid_count++] = y * width + x;
        }
    }
    if (valid_count == 0) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);

    /* Random initialization from valid source candidates */
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            size_t idx = y * width + x;
            size_t pick = valid_list[rcre_rng_pcg_next_u64(&rng) % valid_count];
            size_t sy = pick / width;
            size_t sx = pick % width;
            out_nnf->off_y[idx] = (int32_t)sy;
            out_nnf->off_x[idx] = (int32_t)sx;
            out_nnf->dist[idx] = recon_inpaint_patch_ssd(dst, src, channels, height, width, y, x, sy, sx, patch_rad);
        }
    }

    size_t max_rad = height > width ? height : width;

    for (size_t it = 0; it < iters; ++it) {
        bool fwd = (it % 2) == 0;
        ptrdiff_t y_start = fwd ? 0 : (ptrdiff_t)height - 1;
        ptrdiff_t y_end   = fwd ? (ptrdiff_t)height : -1;
        ptrdiff_t y_step  = fwd ? 1 : -1;
        ptrdiff_t x_start = fwd ? 0 : (ptrdiff_t)width - 1;
        ptrdiff_t x_end   = fwd ? (ptrdiff_t)width : -1;
        ptrdiff_t x_step  = fwd ? 1 : -1;

        for (ptrdiff_t y = y_start; y != y_end; y += y_step) {
            for (ptrdiff_t x = x_start; x != x_end; x += x_step) {
                size_t idx = (size_t)y * width + (size_t)x;
                int32_t best_y = out_nnf->off_y[idx];
                int32_t best_x = out_nnf->off_x[idx];
                float best_d = out_nnf->dist[idx];

                /* 1. Spatial propagation from already-visited neighbors */
                ptrdiff_t ny = y - y_step;
                if (ny >= 0 && ny < (ptrdiff_t)height) {
                    size_t nidx = (size_t)ny * width + (size_t)x;
                    ptrdiff_t cy = (ptrdiff_t)out_nnf->off_y[nidx] + y_step;
                    ptrdiff_t cx = (ptrdiff_t)out_nnf->off_x[nidx];
                    if (cy >= 0 && cy < (ptrdiff_t)height && cx >= 0 && cx < (ptrdiff_t)width &&
                        valid[(size_t)cy * width + (size_t)cx]) {
                        float d = recon_inpaint_patch_ssd(dst, src, channels, height, width, (size_t)y, (size_t)x, (size_t)cy, (size_t)cx, patch_rad);
                        if (d < best_d) { best_d = d; best_y = (int32_t)cy; best_x = (int32_t)cx; }
                    }
                }
                ptrdiff_t nx = x - x_step;
                if (nx >= 0 && nx < (ptrdiff_t)width) {
                    size_t nidx = (size_t)y * width + (size_t)nx;
                    ptrdiff_t cy = (ptrdiff_t)out_nnf->off_y[nidx];
                    ptrdiff_t cx = (ptrdiff_t)out_nnf->off_x[nidx] + x_step;
                    if (cy >= 0 && cy < (ptrdiff_t)height && cx >= 0 && cx < (ptrdiff_t)width &&
                        valid[(size_t)cy * width + (size_t)cx]) {
                        float d = recon_inpaint_patch_ssd(dst, src, channels, height, width, (size_t)y, (size_t)x, (size_t)cy, (size_t)cx, patch_rad);
                        if (d < best_d) { best_d = d; best_y = (int32_t)cy; best_x = (int32_t)cx; }
                    }
                }

                /* 2. Exponentially decaying random search */
                for (size_t rad = max_rad; rad >= 1; rad >>= 1) {
                    ptrdiff_t ymin = (ptrdiff_t)best_y - (ptrdiff_t)rad;
                    ptrdiff_t ymax = (ptrdiff_t)best_y + (ptrdiff_t)rad;
                    ptrdiff_t xmin = (ptrdiff_t)best_x - (ptrdiff_t)rad;
                    ptrdiff_t xmax = (ptrdiff_t)best_x + (ptrdiff_t)rad;
                    if (ymin < 0) ymin = 0;
                    if (ymax >= (ptrdiff_t)height) ymax = (ptrdiff_t)height - 1;
                    if (xmin < 0) xmin = 0;
                    if (xmax >= (ptrdiff_t)width) xmax = (ptrdiff_t)width - 1;
                    size_t ry = (size_t)(ymin + (ptrdiff_t)(rcre_rng_pcg_next_u64(&rng) % (uint64_t)(ymax - ymin + 1)));
                    size_t rx = (size_t)(xmin + (ptrdiff_t)(rcre_rng_pcg_next_u64(&rng) % (uint64_t)(xmax - xmin + 1)));
                    if (valid[ry * width + rx]) {
                        float d = recon_inpaint_patch_ssd(dst, src, channels, height, width, (size_t)y, (size_t)x, ry, rx, patch_rad);
                        if (d < best_d) { best_d = d; best_y = (int32_t)ry; best_x = (int32_t)rx; }
                    }
                }

                out_nnf->off_y[idx] = best_y;
                out_nnf->off_x[idx] = best_x;
                out_nnf->dist[idx] = best_d;
            }
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}

bool rcre_recon_inpaint_patchmatch(
    RCRE_Arena* scratch,
    const float* in,
    const float* mask,
    float* out,
    size_t channels,
    size_t height,
    size_t width,
    size_t patch_rad,
    size_t outer_iters,
    size_t pm_iters,
    uint64_t seed
) {
    if (!scratch || !in || !mask || !out || channels == 0 || height == 0 || width == 0) return false;
    if (patch_rad == 0) patch_rad = 2;
    if (outer_iters == 0) outer_iters = 6;
    if (pm_iters == 0) pm_iters = 4;

    /* Warm start hole using Telea FMM */
    if (!rcre_recon_inpaint_telea(scratch, in, mask, out, channels, height, width, 3)) return false;

    size_t hw = height * width;
    RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);
    RCRE_ReconPatchMatchNNF nnf = {
        .off_y = (int32_t*)rcre_arena_alloc(scratch, hw * sizeof(int32_t), 64),
        .off_x = (int32_t*)rcre_arena_alloc(scratch, hw * sizeof(int32_t), 64),
        .dist  = (float*)rcre_arena_alloc(scratch, hw * sizeof(float), 64),
        .height = height,
        .width  = width
    };
    double* vote_num = (double*)rcre_arena_alloc(scratch, channels * hw * sizeof(double), 64);
    double* vote_den = (double*)rcre_arena_alloc(scratch, hw * sizeof(double), 64);
    if (!nnf.off_y || !nnf.off_x || !nnf.dist || !vote_num || !vote_den) {
        rcre_arena_temp_end(tmp);
        return false;
    }

    ptrdiff_t ipr = (ptrdiff_t)patch_rad;
    for (size_t iter = 0; iter < outer_iters; ++iter) {
        if (!rcre_recon_patchmatch_nnf(scratch, out, in, mask, channels, height, width,
                                       patch_rad, pm_iters, seed + iter * 1009u, &nnf)) {
            rcre_arena_temp_end(tmp);
            return false;
        }
        memset(vote_num, 0, channels * hw * sizeof(double));
        memset(vote_den, 0, hw * sizeof(double));

        /* Patch voting across all overlapping matched patches */
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                size_t idx = y * width + x;
                size_t sy = (size_t)nnf.off_y[idx];
                size_t sx = (size_t)nnf.off_x[idx];
                double wgt = 1.0 / (1e-4 + (double)nnf.dist[idx]);
                for (ptrdiff_t dy = -ipr; dy <= ipr; ++dy) {
                    ptrdiff_t ty = (ptrdiff_t)y + dy;
                    ptrdiff_t qy = (ptrdiff_t)sy + dy;
                    if (ty < 0 || ty >= (ptrdiff_t)height || qy < 0 || qy >= (ptrdiff_t)height) continue;
                    for (ptrdiff_t dx = -ipr; dx <= ipr; ++dx) {
                        ptrdiff_t tx = (ptrdiff_t)x + dx;
                        ptrdiff_t qx = (ptrdiff_t)sx + dx;
                        if (tx < 0 || tx >= (ptrdiff_t)width || qx < 0 || qx >= (ptrdiff_t)width) continue;
                        size_t ti = (size_t)ty * width + (size_t)tx;
                        if (mask[ti] > 0.5f) continue;
                        size_t qi = (size_t)qy * width + (size_t)qx;
                        vote_den[ti] += wgt;
                        for (size_t c = 0; c < channels; ++c) {
                            vote_num[c * hw + ti] += wgt * (double)in[c * hw + qi];
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < hw; ++i) {
            if (mask[i] <= 0.5f && vote_den[i] > 1e-12) {
                for (size_t c = 0; c < channels; ++c) {
                    out[c * hw + i] = (float)(vote_num[c * hw + i] / vote_den[i]);
                }
            }
        }
    }

    rcre_arena_temp_end(tmp);
    return true;
}
