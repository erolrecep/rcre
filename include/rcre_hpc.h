/**
 * @file rcre_hpc.h
 * @brief RCRE Scientific HPC Domain Solvers (N-Body, MCMC/QMC, Streaming Stats, 2D/3D PDE, Optimization & Distributed Ops)
 *
 * Public FFI-clean header (C99 / C11 / C23 / C++17 compatible).
 * Part of Recep's Code Run Everywhere (RCRE).
 */

#ifndef RCRE_HPC_H
#define RCRE_HPC_H

#include "rcre_core.h"
#include "rcre_math.h"
#include "rcre_rng.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------- N-body Barnes-Hut (H7, 2.4.0) ------------------------ */
/*
 * 2D Newtonian gravity, Barnes-Hut quadtree (deterministic construction;
 * forces slab-parallel over bodies with a shared read-only tree —
 * bit-identical across pool sizes). theta in (0, 1): smaller = more
 * accurate. soft: Plummer softening length (0 = unsoftened).
 */

/**
 * @brief Barnes-Hut gravitational force on every body (F64, 2D).
 *        theta in (0,1), G > 0. 0 on success, -1 on bad input/OOM.
 *        fx/fy: caller-allocated n doubles.
 */
RCRE_API RCRE_NODISCARD int rcre_nb_bh_force_f64(const double* x, const double* y,
                                        const double* m, int n, double G,
                                        double theta, double soft,
                                        RCRE_ThreadPool* pool, double* fx,
                                        double* fy);

/**
 * @brief One velocity-Verlet step (symplectic): v += h/2 a^k,
 *        x += h v, a^{k+1} = BH(x^{k+1}), v += h/2 a^{k+1}.
 *        The energy-drift gate primitive (docs/hpc.md 10.4).
 */
RCRE_API RCRE_NODISCARD int rcre_nb_verlet_step_f64(double* x, double* y,
                                           double* vx, double* vy,
                                           const double* m, int n, double G,
                                           double theta, double soft,
                                           double h, RCRE_ThreadPool* pool);

/**
 * @brief EXACT O(n^2) total energy (1/2 sum m v^2 - sum_{i<j} G m_i m_j /
 *        sqrt(r^2 + soft^2)) — the deterministic drift diagnostic
 *        (not the tree approximation).
 */
RCRE_API RCRE_NODISCARD double rcre_nb_energy_f64(const double* x, const double* y,
                                         const double* vx, const double* vy,
                                         const double* m, int n, double G,
                                         double soft);

/* ------------------- MCMC (H7, 2.4.0) ------------------------------------ */
/*
 * Metropolis-Hastings, HMC, NUTS (Hoffman & Gelman 2014; dual-averaging
 * adaptation, log-uniform slice, divergence counter), the ESS estimator
 * (Geyer initial monotone sequence), and box integrators (plain /
 * antithetic / stratified / Sobol' / Halton — H1 quasi-rng).
 *
 * Determinism: all randomness flows through ONE PCG64 stream (H1) in a
 * fixed consumption order — a chain with a fixed seed is bit-identical
 * across runs and machines. Chains are sequential (no pool argument);
 * independent chains = different seeds, parallelizable by the caller.
 *
 * out: caller-allocated n_samples x d, row-major.
 * out_accept: optional single double — mean acceptance (0..1) after the run.
 */
typedef struct RCRE_NUTSReport {
    int accept;     /* iterations whose best node beat the root */
    int divergent;  /* iterations with a |H - H0| > 1000 transition */
    double final_eps; /* adapted step size after the adaptation phase */
} RCRE_NUTSReport;

/**
 * @brief Random-walk Metropolis-Hastings (Gaussian proposal, symmetric).
 *        Works with the log-pdf alone (no gradient needed).
 */
RCRE_API RCRE_NODISCARD int rcre_mcmc_mh_sample_f64(int d, const double* x0,
                                           double (*logpdf)(const double* x,
                                                            int d, void* user),
                                           void* user, uint64_t seed,
                                           double proposal_sd, int n_samples,
                                           double* out, double* out_accept);

/**
 * @brief Fixed-trajectory HMC: fresh momentum each iteration, L
 *        leapfrog steps of size eps, exact slice-HMC acceptance.
 */
RCRE_API RCRE_NODISCARD int rcre_mcmc_hmc_sample_f64(int d, const double* x0,
                                            double (*logpdf)(const double* x,
                                                             int d, void* user),
                                            void (*grad)(const double* x, int d,
                                                         double* g, void* user),
                                            void* user, uint64_t seed,
                                            double eps, int L, int n_samples,
                                            double* out, double* out_accept);

/**
 * @brief NUTS (H-G 2014): dual-averaging adaptation (target 0.65),
 *        slice sampling, max_tree-bounded binary tree, divergence
 *        counter (|H - H0| > 1000). eps0 <= 0 starts from 0.1.
 */
RCRE_API RCRE_NODISCARD int rcre_mcmc_nuts_sample_f64(int d, const double* x0,
                                             double (*logpdf)(const double* x,
                                                              int d, void* user),
                                             void (*grad)(const double* x, int d,
                                                          double* g, void* user),
                                             void* user, uint64_t seed,
                                             int n_adapt, int n_samples,
                                             double eps0, int max_tree,
                                             double* out, double* out_accept,
                                             RCRE_NUTSReport* report);

/**
 * @brief Effective sample size (Geyer 1992 initial monotone sequence)
 *        of a (correlated) sample series y[0..n).
 */
RCRE_API RCRE_NODISCARD double rcre_mcmc_ess_f64(const double* y, int n, int lag_max);

/**
 * @brief Integrate f over the box [lo,hi]^d. Methods: 0 = plain MC
 *        (PCG64), 1 = antithetic (n must be even), 2 = stratified
 *        (uses the nearest perfect d-th power n = s^d, reported in
 *        out_n_used), 3 = Sobol' (d <= 20), 4 = Halton (d <= 3).
 *        QMC methods ignore `seed` (low-discrepancy sequences are
 *        deterministic by index). out_stderr: MC standard error.
 */
RCRE_API RCRE_NODISCARD int rcre_mcmc_integrate_f64(int d,
                                           double (*f)(const double* x,
                                                       void* user),
                                           void* user, const double* lo,
                                           const double* hi, int method,
                                           int n, uint64_t seed,
                                           double* out_value,
                                           double* out_stderr,
                                           int* out_n_used);

/* ------------------- Streaming statistics (H7, 2.4.0) ------------------- */
/*
 * Welford moments (Chan et al. parallel merge — the slab pattern:
 * per-worker states merged in fixed order), Greenwald-Khanna
 * epsilon-quantile stream (plan named t-digest/KLL; GK ships because
 * its rank guarantee is the classically verifiable one — docs/hpc.md),
 * and ordinary / moving-block bootstrap on PCG64 substreams.
 */
typedef struct RCRE_StreamStats {
    int64_t n;
    double mean;
    double m2; /* sum of squared deviations (pop. var = m2/n) */
    double m3;
    double m4;
} RCRE_StreamStats;

RCRE_API void rcre_stream_stats_init(RCRE_StreamStats* s);
RCRE_API void rcre_stream_stats_push(RCRE_StreamStats* s, double x);
RCRE_API RCRE_NODISCARD double rcre_stream_stats_mean(const RCRE_StreamStats* s);
/** @brief Sample variance (n-1). */
RCRE_API RCRE_NODISCARD double rcre_stream_stats_var(const RCRE_StreamStats* s);
RCRE_API RCRE_NODISCARD double rcre_stream_stats_std(const RCRE_StreamStats* s);
/** @brief Bias-corrected (Fisher) sample skewness. */
RCRE_API RCRE_NODISCARD double rcre_stream_stats_skew(const RCRE_StreamStats* s);
/** @brief Bias-corrected sample excess kurtosis. */
RCRE_API RCRE_NODISCARD double rcre_stream_stats_kurtosis(const RCRE_StreamStats* s);
/** @brief Merge b into a (parallel/ slab pattern). */
RCRE_API void rcre_stream_stats_merge(RCRE_StreamStats* a, const RCRE_StreamStats* b);

typedef struct RCRE_P2Quantile {
    double p;    /* target quantile in (0,1) */
    int64_t n;   /* count */
    int init_count;
    double v[5];  /* marker heights */
    double npos[5]; /* marker positions (1-based, fractional) */
    double np[5]; /* expected marker positions */
    double dnp[5];/* expected-position increments */
} RCRE_P2Quantile;

/**
 * @brief Create a P^2 (Jain & Chlamtac 1985) online quantile for
 *        quantile p in (0,1). 5 markers; O(1) per item, O(1) memory.
 *        The plan named t-digest/KLL; P^2 ships after a measured
 *        retirement of the Greenwald-Khanna draft (docs/hpc.md 10.5).
 */
RCRE_API RCRE_NODISCARD RCRE_P2Quantile* rcre_p2_create(double p);
RCRE_API void rcre_p2_destroy(RCRE_P2Quantile* q);
RCRE_API RCRE_NODISCARD int64_t rcre_p2_count(const RCRE_P2Quantile* q);
RCRE_API void rcre_p2_add(RCRE_P2Quantile* q, double x);
/** @brief Current estimate of the p-quantile. */
RCRE_API RCRE_NODISCARD double rcre_p2_value(const RCRE_P2Quantile* q);

/**
 * @brief Bootstrap a statistic of x[0..n): n_boot resamples via
 *        (seed, resample_id) PCG64 substreams. block = 1: ordinary;
 *        block > 1: moving block (with wraparound).
 */
RCRE_API RCRE_NODISCARD int rcre_bootstrap_f64(const double* x, int n, uint64_t seed,
                                      int resample_id, int n_boot, int block,
                                      double (*stat)(const double* y, int n,
                                                    void* user),
                                      void* user, double* out_stats);

/* ------------------- PDE domain layer (H7, 2.4.0) ------------------------ */
/*
 * Structured-grid solvers on the F64 substrate (docs/hpc.md 10).
 * LAYOUT (shared with H4 multigrid): interior point (i, j) has 0 <= i < nx
 * (x / column), 0 <= j < ny (y / row), flat index c = j*nx + i.
 * Determinism: every parallel stage is an independent row/point or a
 * fixed-order combine — results are bit-identical across pool sizes
 * (pool == NULL means serial). State is caller-owned (arena-friendly).
 * h = 1 grids unless documented otherwise.
 */

/**
 * @brief 5-point Dirichlet stencil (h=1), F64: v = A u with zero
 *        boundary (caller folds boundary data into the RHS).
 *        Row-slab parallel. 0 on success, -1 on bad input.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_stencil5_f64(size_t nx, size_t ny,
                                         const double* u, double* v,
                                         RCRE_ThreadPool* pool);
/** F32 twin of rcre_pde_stencil5_f64. */
RCRE_API RCRE_NODISCARD int rcre_pde_stencil5_f32(size_t nx, size_t ny,
                                         const float* u, float* v,
                                         RCRE_ThreadPool* pool);

/**
 * @brief 2D Poisson (Dirichlet, 5-point, h=1) via the 2D DST (H2 FFT).
 *        Spectral: |rel err| is at the roundoff floor of the FFT.
 *        MG layout: b/u are 0-indexed, c = j*nx + i.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_poisson2d_fft_f64(size_t nx, size_t ny,
                                              const double* b, double* u,
                                              RCRE_ThreadPool* pool);

/**
 * @brief Poisson AUTO driver: spectral when nx*ny <= 4M cells, else the
 *        H4 multigrid V-cycle (tol 1e-12, 400 cycles). auto_mode = 0
 *        forces spectral. The choice is a pure function of the shape.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_poisson2d_solve_f64(size_t nx, size_t ny,
                                                const double* b, double* u,
                                                RCRE_ThreadPool* pool,
                                                int auto_mode);

/**
 * @brief Heat 2D explicit FTCS step (zero Dirichlet boundary):
 *        u1 = u + (dt/h^2)(lap4 u). Stability gate: returns -1 (no
 *        partial step) when dt/h^2 > 1/2.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_heat2d_step_f64(size_t nx, size_t ny,
                                            const double* u, double* u1,
                                            double dt, double h,
                                            RCRE_ThreadPool* pool);

/**
 * @brief Scalar Burgers 1D (u_t + (1/2 u^2)_x = 0, periodic): one
 *        conservative MUSCL-upwind (minmod reconstruction + Roe-split
 *        upwind face flux) step — 2nd order, TVD, stable for CFL <= 1.
 *        Mass conserved to roundoff.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_burgers1d_step_f64(const double* u, double* u1,
                                               int n, double dt, double dx);
/**
 * @brief Shu-Osher piston + oscillation initial data on [0, L).
 *        The classic benchmark profile (the scalar-Burgers
 *        simplification of the gas-dynamics benchmark — see
 *        docs/hpc.md 10.5).
 */
RCRE_API RCRE_NODISCARD int rcre_pde_burgers_shu_oshers_init(double* u, int n,
                                                    double L);
/**
 * @brief Hopf-Lax exact solution of u_t + (1/2 u^2)_x = 0 with periodic
 *        data (verification tool, O(n^2)): u(x,T) = (x - xi*)/T where
 *        xi* (over periodic replicas) minimizes v0(xi) + (x-xi)^2/(2T),
 *        v0(xi) = integral of u0 (trapezoidal). The maximum principle
 *        (min u0 <= u <= max u0) holds for the result.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_burgers_hopf_lax_f64(const double* u0, int n,
                                                 double L, double T,
                                                 double* out);

/**
 * @brief Wave 1D (u_tt = c^2 u_xx, periodic): one leapfrog step, DDK
 *        (drift, then kick at the NEW position; v is the half-step
 *        velocity). 2nd order in time, symplectic. CFL gate c dt/dx <= 1.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_wave1d_step_f64(const double* u, const double* v,
                                            double* u1, double* v1, int n,
                                            double c, double dt, double dx);
/** Consistent start for u_t^0 = 0: v^{1/2} = (c^2 dt/2) lap(u). */
RCRE_API RCRE_NODISCARD int rcre_pde_wave1d_start_f64(const double* u, double* v, int n,
                                             double c, double dt, double dx);
/** Discrete energy 1/2 sum v^2 + (c^2/2 dx^2) sum (u_{i+1}-u_i)^2. */
RCRE_API RCRE_NODISCARD double rcre_pde_wave1d_energy_f64(const double* u,
                                                 const double* v, int n,
                                                 double c, double dx);

/* ------------------- Optimization (H8, 2.5.0) --------------------------- */
/*
 * L-BFGS / FISTA / coordinate-descent LASSO / SPSA (docs/hpc.md 11).
 * All F64, all sequential and deterministic (SPSA under a fixed seed).
 * Stopping tests are the scipy L-BFGS-B definitions where applicable,
 * so the measured iteration bars against scipy are interpretable.
 * Telemetry is via report structs — no callbacks in the numerics path
 * (the H4 lesson). 0 on success, -1 on bad input.
 */

typedef struct RCRE_LbfgsOptions {
    int max_iter; /* 0 -> 1000*n */
    double ftol;  /* 0 -> 1e-7 (scipy default) */
    double gtol;  /* 0 -> 1e-5 (scipy default), infinity-norm gradient */
    double xtol;  /* 0 = disabled (scipy L-BFGS-B has no xtol; default 1e-9) */
    int history;  /* m; 0 -> 10 */
    int bounded;  /* 0/1 */
    const double* lo; /* bounded: lower bounds (n) */
    const double* hi; /* bounded: upper bounds (n) */
} RCRE_LbfgsOptions;

RCRE_API void rcre_lbfgs_options_default(RCRE_LbfgsOptions* o);

typedef struct RCRE_OptReport {
    int iter;    /* outer iterations (accepted L-BFGS steps / FISTA k) */
    int f_evals; /* objective evaluations */
    int g_evals; /* gradient evaluations (0 where N/A) */
    int status;  /* 0 = converged, 1 = stopped by max_iter/stall */
} RCRE_OptReport;

/**
 * @brief Two-loop L-BFGS (Nocedal-Wright) with Armijo backtracking.
 *        x_out receives the minimizer; out_f its value. Box-bounded
 *        variant = projected trials (documented heuristic, not BLP).
 */
RCRE_API RCRE_NODISCARD int rcre_lbfgs_f64(int n,
                                  double (*fun)(const double* x, void* user),
                                  void (*grad)(const double* x, double* g,
                                               void* user),
                                  void* user, const double* x0, double* x_out,
                                  const RCRE_LbfgsOptions* opt,
                                  double* out_f, RCRE_OptReport* report);

/**
 * @brief FISTA (Beck-Teboulle) for min f(x) + g(x): user supplies the
 *        smooth f (value + gradient) and the prox of g
 *        prox(z, step, out). L <= 0 enables backtracking L estimation.
 *        out_f is the smooth value f(x) at the result (not f+g).
 */
RCRE_API RCRE_NODISCARD int rcre_fista_f64(int n,
                                  double (*fun)(const double* x, void* user),
                                  void (*fgrad)(const double* x, double* g,
                                                void* user),
                                  void (*prox)(const double* z, double step,
                                              double* out, void* user),
                                  void* user, const double* x0, double* x_out,
                                  double L, int max_iter, double rtol,
                                  double* out_f, RCRE_OptReport* report);

/**
 * @brief Cyclic coordinate descent for LASSO:
 *        min 1/2||Ax-b||^2 + lambda||x||_1 (A: n x d row-major).
 *        Exact soft-threshold coordinate updates; tol on the relative
 *        coordinate change per full pass; out_obj = full objective.
 */
RCRE_API RCRE_NODISCARD int rcre_cd_lasso_f64(const double* A, int n, int d,
                                     const double* b, double lambda,
                                     const double* x0, double* x_out,
                                     int max_iter, double tol,
                                     double* out_obj, RCRE_OptReport* report);

/**
 * @brief SPSA (Spall) zeroth-order. four_point: 0 = 2-point estimate
 *        (f(x+cD)-f(x))/(cD), 1 = 4-point sign estimate
 *        (f(x+cD)-f(x-cD))/(2cD). Steps a_k = a0/(k+1)^gamma,
 *        perturbations from PCG64 (fixed seed -> bit-identical run).
 */
RCRE_API RCRE_NODISCARD int rcre_spsa_f64(int n,
                                 double (*fun)(const double* x, void* user),
                                 void* user, const double* x0, double* x_out,
                                 uint64_t seed, double c0, double a0,
                                 double gamma, int max_iter, int four_point,
                                 double* out_f, RCRE_OptReport* report);

/* ------------------- 3-D PDE domain layer (H9, 2.6.0) -------------------- */
/*
 * Structured-grid 3-D solvers on the F64 substrate (docs/hpc.md 12).
 * LAYOUT (the H4/H7 2-D layout extended): point (i, j, k) with
 * 0 <= i < nx (x), 0 <= j < ny (y), 0 <= k < nz (z), flat index
 * c = j*nz*nx + k*nx + i. Zero-boundary convention (the caller folds
 * boundary data into b). Determinism: bit-identical across pool sizes
 * (pool == NULL means serial).
 */

/* ------------------- H9 distributed operators (2.6.0) ------------------- */
/*
 * First distributed ops on the 12-fn MPI shim (include/extras/
 * rcre_mpi.h). Determinism: ctx == NULL is the serial oracle path;
 * the owned-row arithmetic is value- and order-identical to the core
 * ops, so distributed and serial results are BIT-IDENTICAL
 * (docs/hpc.md 12.2). ctx is opaque here (the shim header defines
 * RCRE_MpiCtx).
 */

/**
 * @brief Distributed SpMV: each rank computes its owned y-block
 *        [r0, r1) from the owned CSR rows (row_ptr/col_idx/values for
 *        the full matrix; rows r0..r1-1). x is FULL on every rank
 *        (caller bcasts it). ctx == NULL: compute all rows. 0 on
 *        success, -1 on bad input.
 */
typedef struct RCRE_MpiCtx RCRE_MpiCtx; /* forward (full type: extras/rcre_mpi.h) */

RCRE_API RCRE_NODISCARD int rcre_dist_spmv_rows_f64(RCRE_MpiCtx* ctx,
                                           const size_t* row_ptr,
                                           const size_t* col_idx,
                                           const double* values, int rows,
                                           int r0, int r1, const double* x,
                                           double* y_local);

/**
 * @brief Exchange owned y-blocks so every rank holds the full y
 *        (all-to-all via isend/irecv, ascending-rank order). ctx ==
 *        NULL: plain copy of the owned block into y_full.
 */
RCRE_API RCRE_NODISCARD int rcre_dist_gather_rows_f64(RCRE_MpiCtx* ctx, int n, int r0,
                                             int r1, const double* y_local,
                                             double* y_full);

/**
 * @brief Distributed 5-point stencil with halo exchange (H7 2-D
 *        layout). ctx owns a row slab (deterministic partition of ny
 *        over the ranks); u_local/v_local are (j1-j0) x nx. ctx ==
 *        NULL: serial oracle — the core expression over all rows.
 *        0 on success, -1 bad input, -2 communication failure.
 */
RCRE_API RCRE_NODISCARD int rcre_dist_stencil5_f64(RCRE_MpiCtx* ctx, size_t nx,
                                          size_t ny, const double* u_local,
                                          double* v_local);

/**
 * @brief 7-point Dirichlet stencil (h=1), F64: v = A u with zero
 *        boundary. Line-slab parallel. 0 on success, -1 on bad input.
 */
RCRE_API RCRE_NODISCARD int rcre_pde_stencil7_f64(size_t nx, size_t ny, size_t nz,
                                         const double* u, double* v,
                                         RCRE_ThreadPool* pool);

/**
 * @brief 3-D Poisson (Dirichlet, 7-point, h=1): u = A^{-1} b via the
 *        separable 1-D DST-I spectral solver (3 forward + 3 inverse
 *        strided-line DST stages, eigenvalue divide). O(n^3 log n).
 */
RCRE_API RCRE_NODISCARD int rcre_pde_poisson3d_fft_f64(size_t nx, size_t ny, size_t nz,
                                              const double* b, double* u,
                                              RCRE_ThreadPool* pool);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_HPC_H */
