/**
 * @file gbdt_internal.h
 * @brief Private shared state for RCRE-GBDT (not part of the public API).
 */
#ifndef GBDT_INTERNAL_H
#define GBDT_INTERNAL_H

#include "rcre.h"   /* RCRE public types (RCRE_TreeNode, RCRE_Arena, ...) */
#include "rcre_gbdt.h"    /* public API (uses the RCRE types above) */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define GBDT_MISSING_BIN 255
#define GBDT_MAX_CLASSES 16
#define GBDT_MAX_BINS 256
#define GBDT_BIN_SAMPLE 32768          /* quantile subsample size */
#define GBDT_HESS_FLOOR 1e-10f         /* guard for H+lambda denominators */
#define GBDT_PROB_EPS 1e-15f           /* sigmoid clamping */

typedef struct GBDTDataset {
    size_t n, d;
    float* X;        /* n x d, copied; NaN = missing */
    float* y;        /* n labels */
    uint8_t* bins;   /* n x d; 0..n_bins[f]-1 or GBDT_MISSING_BIN */
    uint8_t* n_bins; /* d: effective bin count per feature (1..GBDT_MAX_BINS) */
    float* edges;    /* d x (GBDT_MAX_BINS-1) quantile edges */
} GBDTDataset;

typedef struct {
    const GBDTDataset* ds;
    const float* g;              /* per-sample gradient   (n) */
    const float* h;              /* per-sample Hessian     (n) */
    const int32_t* feats; int nfeats;   /* selected columns this tree */
    const GBDTConfig* cfg;
    RCRE_Arena* arena;           /* per-tree temp region for row buffers */
    float* hist_g;               /* nfeats * GBDT_MAX_BINS scratch */
    float* hist_h;
    int32_t* hist_stamp;         /* lazy-zeroing stamps (same layout) */
    int32_t stamp_cur;
    uint64_t rng;
} FitCtx;

/* Histogram-based greedy split finding + tree construction.
 * rows: int32 row index array, nrows rows. Nodes are written into
 * out (capacity out_cap, index *out_idx advances). Returns 0 on
 * success. */
int gbdt_fit_tree(FitCtx* fc, const int32_t* rows, int nrows,
                 GBDTNode* out, size_t out_cap, size_t* out_idx);

/* gain of leaf mass (G,H) under L1+L2 regularization (negative leaf
 * objective contribution); used for split gain computation */
static inline float gbdt_leaf_obj(float G, float H, float lambda, float alpha) {
    float q = fabsf(G) - alpha;
    if (q <= 0.0f) return 0.0f;
    return -0.5f * q * q / (H + lambda);
}

static inline float gbdt_sigmoidf(float x) {
    if (x > 35.0f)  return 1.0f - GBDT_PROB_EPS;
    if (x < -35.0f) return GBDT_PROB_EPS;
    return 1.0f / (1.0f + expf(-x));
}

static inline float gbdt_logf_eps(float x) {
    if (x <= GBDT_PROB_EPS) x = GBDT_PROB_EPS;
    if (x >= 1.0f - GBDT_PROB_EPS) x = 1.0f - GBDT_PROB_EPS;
    return logf(x);
}

/* Per-task validation metric (lower is better) */
float gbdt_eval_metric(GBDTTask task, const float* y, const float* raw,
                      size_t n, int K);

/* Fisher-Yates prefix shuffle (deterministic via SplitMix64 — same
 * algorithm as RCRE's rcre_splitmix64; local copy so every TU sees it) */
static inline uint64_t gbdt_rand64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void gbdt_perm_prefix(int32_t* perm, int len, int take, uint64_t* rng);

#endif /* GBDT_INTERNAL_H */
