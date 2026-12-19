/**
 * @file rcre_ml.h
 * @brief RCRE Classical Machine Learning (Linear, SVM, k-Means, PCA, e-Means, DBSCAN, GBDT, RF, HNSW)
 *
 * Public FFI-clean header (C99 / C11 / C23 / C++17 compatible).
 * Part of Recep's Code Run Everywhere (RCRE).
 */

#ifndef RCRE_ML_H
#define RCRE_ML_H

#include "rcre_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Classical Machine Learning Primitives (ML-REQ-01)                         */
/* ========================================================================= */

/**
 * @brief Fits an Ordinary Least Squares (OLS) regression model: w = (X^T X)^-1 X^T y.
 * @param X Matrix of shape [N, D] (F32).
 * @param y Vector of shape [N, 1] (F32).
 * @param weights Output vector of shape [D, 1] (F32).
 */
RCRE_API RCRE_NODISCARD int rcre_ml_ols_fit(const RCRE_Tensor* X, const RCRE_Tensor* y, 
                                   RCRE_Tensor* weights, RCRE_Arena* arena);

/**
 * @brief Fits Logistic Regression via Gradient Descent with Cross-Entropy Loss.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_logistic_fit(const RCRE_Tensor* X, const RCRE_Tensor* y, 
                                        RCRE_Tensor* weights, float lr, 
                                        size_t epochs, RCRE_Arena* arena);

/**
 * @brief Fits Linear Soft-Margin SVM via Pegasos Subgradient Descent.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_pegasos_svm_fit(const RCRE_Tensor* X, const RCRE_Tensor* y, 
                                           RCRE_Tensor* weights, float lambda_reg, 
                                           size_t epochs, RCRE_Arena* arena);

/**
 * @brief Computes linear model inference: y_pred = X * weights.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_predict_linear(const RCRE_Tensor* X, const RCRE_Tensor* weights, 
                                          RCRE_Tensor* preds);

/** Fits L1+L2 ElasticNet sparse linear model via coordinate descent. */
RCRE_API RCRE_NODISCARD int rcre_ml_sparse_linear_fit(const RCRE_Tensor* X, const RCRE_Tensor* y,
                                             float l1_reg, float l2_reg, size_t max_iter,
                                             RCRE_Tensor* weights);

/* ========================================================================= */
/* Clustering & Dimensionality Reduction (ML-REQ-02)                         */
/* ========================================================================= */

typedef struct RCRE_KMeansParams {
    size_t   max_iter;    /* Maximum iterations (e.g. 100) */
    size_t   n_init;      /* Number of independent initializations (e.g. 10) */
    float    tol;         /* Centroid shift convergence tolerance (e.g. 1e-4f) */
    uint64_t seed;        /* Random seed for PRNG reproducibility */
} RCRE_KMeansParams;

/**
 * @brief Fits k-Means clustering via standard settings.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_kmeans_fit(const RCRE_Tensor* X, size_t k, size_t max_iter,
                                      RCRE_Tensor* centroids, RCRE_Tensor* labels,
                                      RCRE_Arena* arena);

/**
 * @brief Fits k-Means clustering with full control over initialization, tolerance, and multi-start.
 * @param X Matrix of shape [N, D] (F32).
 * @param k Number of clusters.
 * @param params Advanced parameters (max_iter, n_init, tol, seed).
 * @param centroids Output matrix of shape [K, D] (F32).
 * @param labels Optional output vector of shape [N, 1] (I32 or F32).
 * @param out_inertia Optional pointer to output the within-cluster sum of squared errors (WCSS).
 * @param arena Scratchpad arena for transient allocations.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_kmeans_fit_ex(const RCRE_Tensor* X, size_t k,
                                         const RCRE_KMeansParams* params,
                                         RCRE_Tensor* centroids, RCRE_Tensor* labels,
                                         float* out_inertia, RCRE_Arena* arena);

/**
 * @brief Predicts closest cluster centroid index for input samples.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_kmeans_predict(const RCRE_Tensor* X, const RCRE_Tensor* centroids,
                                          RCRE_Tensor* labels);

/* ========================================================================= */
/* e-means — mini-batch EMA k-means (ML-REQ-02, sibling of rcre_ml_kmeans_*) */
/* ========================================================================= */

/**
 * @brief e-means for RCRE — mini-batch EMA k-means with scaling-law recipes.
 *
 * Implements Algorithm 1 of "e-means: outperforming k-means (in one-tenth
 * the epochs)" (Bessa et al., arXiv 2611.09501, 2026): Euclidean, FP32
 * model state, CPU, single process. Lloyd k-means remains available as
 * `rcre_ml_kmeans_fit_ex` — the two are complementary (random-init EMA at a
 * fixed epoch budget vs k-means++ Lloyd with convergence tolerance).
 *
 * Exactness contract (projects/rcre_emeans/docs/exactness.md):
 *  - pooled runs are bit-identical run-to-run and across pool sizes (the
 *    slab partition depends only on the batch size);
 *  - the serial run (single slab) is a separately quality-guaranteed
 *    configuration: final MSE within 0.5% and >= 99% label agreement vs a
 *    pooled run at the same seed (F32 partial-sum regrouping feeds back
 *    chaotically through the EMA system — 1 ULP is NOT the contract);
 *  - batch sums: FP32, unbuffered, row order; objective and finalization
 *    sums: FP64 (documented improvement over the reference's FP32);
 *  - state machine: bit-exact port of the reference's FP32 operation order
 *    (gated against the Python oracle in projects/rcre_emeans/ref/).
 */

/** Batch-size law selector. AUTO resolves by dimension: quality for
 *  d <= 16, throughput above (the reference's "auto" behavior). */
typedef enum {
    RCRE_EM_BATCH_AUTO = 0,
    RCRE_EM_BATCH_THROUGHPUT = 1,
    RCRE_EM_BATCH_QUALITY = 2,
} RCRE_EMBatchLaw;

/**
 * Resolved training plan (the reference's "recipe"). Exposed for
 * observability: the auto-tuning is a formula, and the user can see what
 * it produced for their (n, k, T).
 */
typedef struct RCRE_EMMeansRecipe {
    size_t batch_size;       /* resolved statistical batch B            */
    float  alpha0;           /* resolved peak EMA step (FP32)           */
    double alpha0_full;      /* peak step, unrounded double (Eq. 5)     */
    float  nepochs;          /* T as requested (fractional ok)          */
    size_t epoch_rows[16];   /* rows per epoch (final is always n)      */
    size_t n_epochs;         /* number of epochs (len of epoch_rows)    */
    size_t steps_per_pass;   /* ceil(n / B)                             */
    size_t total_steps;      /* M: total EMA updates over the run       */
    float  unused_threshold; /* tau (0 = revival off)                   */
    float  split_epsilon;    /* donor-split perturbation delta (1e-4)   */
    float  init_usage;       /* N_j at init (2^-16)                     */
    int    batch_law;        /* resolved law (RCRE_EMBatchLaw or -1 = manual) */
    uint64_t seed;           /* seed used for shuffle/revival streams   */
} RCRE_EMMeansRecipe;

typedef struct RCRE_EMMeansParams {
    float    nepochs;              /* T (default 5); fractional ok, <= 16 */
    size_t   batch_size;           /* 0 = batch law (default)             */
    float    alpha0;               /* <= 0 = step law (default); NaN err  */
    int      batch_law;            /* RCRE_EMBatchLaw (default AUTO)      */
    float    unused_threshold;     /* < 0 = auto (0.1, off for d <= 2);   */
                                   /* 0 = revival off; > 0 fixed tau      */
    bool     shuffle;              /* fresh per-epoch shuffle (default true) */
    const RCRE_Tensor* init_centroids; /* [k,d] F32 or NULL = random rows */
    size_t   max_points_per_centroid;  /* 0 = no cap; else train on a     */
                                       /* random sorted subset of         */
                                       /* cap*k rows (reference parity)   */
    uint64_t seed;                 /* 0 = 1234 (reference default)        */
    bool     capture_labels;       /* fill labels with last-epoch passes  */
                                   /* (default true)                      */
} RCRE_EMMeansParams;

/**
 * @brief Returns the default parameter struct: T = 5, batch and alpha0 from
 *        the scaling laws, AUTO revival threshold (-1), shuffle on, random
 *        init, label capture on, reference seed (1234). Override what you
 *        need. (A zeroed struct means "batch law + step law + revival off";
 *        use this constructor for the reference-default behavior.)
 */
RCRE_API RCRE_EMMeansParams rcre_ml_emeans_params_default(void);

/**
 * @brief Fills the e-means training plan without running training.
 * @param X [n,d] F32 input (only n and d are needed; data may be NULL).
 * @param k Number of clusters.
 * @param params NULL = all defaults.
 * @param out Resolved recipe (batch B, alpha0, epoch rows, total steps).
 * @returns RCRE_OK or RCRE_ERR_INVALID_ARG.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_emeans_recipe(const RCRE_Tensor* X, size_t k,
                                         const RCRE_EMMeansParams* params,
                                         RCRE_EMMeansRecipe* out);

/**
 * @brief Trains e-means on X with all-default parameters (T = nepochs).
 *        Serial execution; B/alpha0 from the scaling laws.
 * @param X [n,d] F32.
 * @param k Number of clusters (1 <= k <= n).
 * @param nepochs Epoch budget T (fractional supported, > 0, <= 16).
 * @param centroids Output [k,d] F32 (last-epoch-mean finalization).
 * @param labels Output [n,1] I32: last-epoch nearest-centroid id, or NULL.
 *               Rows not visited in the final epoch (fractional T < 1) get -1.
 * @param arena Scratch arena (permutation, batch stats, labels).
 * @returns RCRE_OK or an RCRE_ERR_* code.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_emeans_fit(const RCRE_Tensor* X, size_t k, float nepochs,
                                      RCRE_Tensor* centroids, RCRE_Tensor* labels,
                                      RCRE_Arena* arena);

/**
 * @brief Trains e-means with full control (see RCRE_EMMeansParams).
 * @param X [n,d] F32 (n >= 1, d >= 1, n < 2^32).
 * @param k Number of clusters (1 <= k <= n).
 * @param params NULL = all defaults.
 * @param centroids Output [k,d] F32.
 * @param labels Output [n,1] I32 (F32 also accepted), or NULL.
 * @param out_inertia Optional: moving-pass mean squared distance of the
 *                    last epoch (FP64 internally; the exact final MSE needs
 *                    an rcre_ml_emeans_assign pass — the centroids still
 *                    move during the last epoch).
 * @param out_n_splits Optional: total dead-cluster revival splits performed.
 * @param arena Scratch arena.
 * @param pool Optional RCRE_ThreadPool (NULL = serial). Pooled runs are
 *             bit-identical across pool sizes; serial vs pooled is a
 *             quality-equivalence guarantee (see the header contract above).
 * @returns RCRE_OK or an RCRE_ERR_* code.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_emeans_fit_ex(const RCRE_Tensor* X, size_t k,
                                         const RCRE_EMMeansParams* params,
                                         RCRE_Tensor* centroids, RCRE_Tensor* labels,
                                         float* out_inertia, int* out_n_splits,
                                         RCRE_Arena* arena,
                                         RCRE_ThreadPool* pool);

/**
 * @brief Exact nearest-centroid assignment of X against trained centroids.
 *        Dual kernel: per-row true distance for k*d <= 16384, HAL GEMM
 *        above. Costs roughly one epoch of FLOPs; use training labels
 *        instead when the budget is tight (see the reference's README note).
 * @param labels Output [n,1] I32 (F32 also accepted).
 * @param out_mse Optional: mean squared distance to the assigned centroid
 *                (FP64).
 * @returns RCRE_OK or an RCRE_ERR_* code.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_emeans_assign(const RCRE_Tensor* X,
                                         const RCRE_Tensor* centroids,
                                         RCRE_Tensor* labels, float* out_mse,
                                         RCRE_Arena* arena);

typedef struct RCRE_DBSCANParams {
    float  eps;          /* Neighborhood radius distance epsilon */
    size_t min_samples;  /* Minimum points within eps to form a core point */
} RCRE_DBSCANParams;

/**
 * @brief Density-Based Spatial Clustering of Applications with Noise (DBSCAN).
 * @param X Matrix of shape [N, D] (F32).
 * @param params DBSCAN configuration (eps, min_samples).
 * @param labels Output vector of shape [N, 1] (I32 or F32). Noise outliers are assigned -1.
 * @param out_num_clusters Optional pointer to receive total number of discovered clusters.
 * @param arena Scratchpad arena for transient allocations.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_dbscan_fit(const RCRE_Tensor* X,
                                      const RCRE_DBSCANParams* params,
                                      RCRE_Tensor* labels,
                                      size_t* out_num_clusters,
                                      RCRE_Arena* arena);

/**
 * @brief Computes top K Principal Components via covariance power iteration.
 * @param X Input matrix [N, D] (F32).
 * @param components Output matrix [K, D] representing top K principal eigenvectors.
 * @param mean Output vector [D, 1] representing feature means.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_pca_fit(const RCRE_Tensor* X, size_t k, 
                                   RCRE_Tensor* components, RCRE_Tensor* mean,
                                   RCRE_Arena* arena);

/**
 * @brief Projects data onto fitted principal components: X_proj = (X - mean) * components^T.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_pca_transform(const RCRE_Tensor* X, const RCRE_Tensor* components,
                                         const RCRE_Tensor* mean, RCRE_Tensor* X_proj);

/**
 * @brief Reconstructs data from principal component projections: X_recon = X_proj * components + mean.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_pca_inverse_transform(const RCRE_Tensor* X_proj, const RCRE_Tensor* components,
                                                 const RCRE_Tensor* mean, RCRE_Tensor* X_recon);


/* ========================================================================= */
/* Modern Tabular Ensemble: Flat-Array GBDT Inference (ML-REQ-03)            */
/* ========================================================================= */

typedef struct RCRE_TreeNode {
    uint32_t feature_idx;     /* Feature index to split on */
    float    threshold;       /* Numerical split threshold */
    uint32_t left_child;      /* Node index for x <= threshold */
    uint32_t right_child;     /* Node index for x > threshold */
    float    leaf_value;      /* Prediction value if is_leaf is true */
    bool     is_leaf;
} RCRE_TreeNode;

typedef struct RCRE_GBDTModel {
    const RCRE_TreeNode* nodes;     /* Flat array of nodes for all trees */
    const size_t*        tree_roots;/* Starting node index for each tree */
    size_t               num_trees;
    size_t               num_nodes;
    float                base_score;
    bool                 is_binary_classification;
} RCRE_GBDTModel;

/**
 * @brief Fast zero-allocation GBDT ensemble inference over flat-array nodes.
 */
RCRE_API RCRE_NODISCARD int rcre_ml_gbdt_predict(const RCRE_GBDTModel* model, 
                                        const RCRE_Tensor* X, 
                                        RCRE_Tensor* preds);

typedef struct RCRE_RFNode {
    int32_t feature_idx;
    float   threshold;
    int32_t left;
    int32_t right;
    float   leaf_prob;
} RCRE_RFNode;

typedef struct RCRE_RandomForest {
    RCRE_RFNode* nodes;
    size_t*      tree_roots;
    size_t       num_trees;
    size_t       num_nodes;
    size_t       num_features;
    size_t       max_depth;
} RCRE_RandomForest;

RCRE_API RCRE_NODISCARD int rcre_ml_rf_fit(const RCRE_Tensor* X, const RCRE_Tensor* y,
                                  size_t num_trees, size_t max_depth, uint64_t seed,
                                  RCRE_Arena* arena, RCRE_RandomForest* out_rf);
RCRE_API RCRE_NODISCARD int rcre_ml_rf_predict(const RCRE_RandomForest* rf, const RCRE_Tensor* X, RCRE_Tensor* out_probs);

/* ========================================================================= */
/* Similarity & Fast Vector Search: HNSW Graph Index (ML-REQ-04)             */
/* ========================================================================= */

typedef struct RCRE_HNSWIndex RCRE_HNSWIndex;

typedef enum {
    RCRE_METRIC_L2     = 0,
    RCRE_METRIC_COSINE = 1
} RCRE_MetricType;

/**
 * @brief Allocates an HNSW vector index inside caller scratchpad arena.
 */
RCRE_API RCRE_NODISCARD RCRE_HNSWIndex* rcre_hnsw_create(size_t dim, size_t max_elements, 
                                                size_t M, size_t ef_construction, 
                                                RCRE_MetricType metric, 
                                                RCRE_Arena* arena);

/**
 * @brief Inserts a vector with an external ID into the HNSW graph.
 */
RCRE_API RCRE_NODISCARD int rcre_hnsw_insert(RCRE_HNSWIndex* index, const float* vector, size_t id, 
                                    RCRE_Arena* scratch);

/**
 * @brief Searches for k nearest neighbors to a query vector.
 */
RCRE_API RCRE_NODISCARD int rcre_hnsw_search(const RCRE_HNSWIndex* index, const float* query, 
                                    size_t k, size_t* out_ids, float* out_distances, 
                                    size_t ef_search, RCRE_Arena* scratch);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_ML_H */
