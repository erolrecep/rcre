/* RCRE H7 MCMC — Metropolis-Hastings, HMC, NUTS + QMC integrators (2.4.0)
 *
 * Design (docs/hpc.md 10.3):
 *   - f64 throughout; targets are user-supplied log-pdf (+ gradient for
 *     HMC/NUTS; MH works with the log-pdf alone).
 *   - All randomness flows through ONE PCG64 stream (H1) in a fixed
 *     consumption order -> a chain with a fixed seed is bit-identical
 *     across runs and machines. Chains are sequential by nature; this
 *     module adds no threading (independent chains are the caller's
 *     job — run with different seeds).
 *   - HMC/NUTS acceptance is the EXACT slice-HMC test (Neal 2011, as
 *     simplified by Hoffman & Gelman 2014): with slice z = log u,
 *     u ~ U(0,1), a trajectory node (q, rq) is accepted when
 *         A(q) = logp(q) - 1/2 ||rq||^2  >  A0 + z,   A0 = lp0 - 1/2||r0||^2
 *     which is the joint-distribution Metropolis test for the extended
 *     target p(q,r) ∝ p(q) exp(-1/2||r||^2) — leapfrog is exact
 *     symplectic, so no HMC error is introduced by the trajectory.
 *     (H-G's "S(q) = logp(q) - 1/2||q||^2" shorthand is their
 *     reparametrization of the same test; we keep the direct form —
 *     it is what is verified against the Gaussian-moment gate.)
 *   - NUTS tree growth follows H-G 2014 Algorithm 1: at level j extend
 *     by 2^j leapfrog steps in a randomly chosen direction, track
 *     A_min/A_max (stop when either falls below A0 + z), keep the
 *     best-A node; divergence when |H(q,rq) - H0| > 1000.
 *   - Dual-averaging step-size adaptation is the Stan form of H-G §4.1
 *     (alpha 0.05, gamma 0.05, t0 10, target 0.65). Window adaptation
 *     (Wand et al.) is NOT implemented — documented simplification;
 *     the bars are on acceptance + ESS + target moments.
 *   - ESS: initial-monotone-sequence autocorrelation estimator
 *     (Geyer 1992) — the statistical-gate primitive.
 *   - Integrators: plain MC (PCG64), antithetic (paired), stratified
 *     (base-d digit assignment — pure function of the index), Sobol'
 *     and Halton (H1 quasi-rng, stateless random access).
 */
#include "rcre.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* target function types                                              */
/* ------------------------------------------------------------------ */

typedef double (*rcre_mcmc_logpdf_t)(const double* x, int d, void* user);
typedef void (*rcre_mcmc_grad_t)(const double* x, int d, double* g, void* user);

static inline double mcmc_dot2(const double* a, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += a[i] * a[i];
    return s;
}

/* deterministic standard normal from the PCG64 stream (Box-Muller;
 * fixed consumption order — two uniforms per draw, u1 mirrored into
 * (0,1] so log is finite; PCG64 f64 is [0,1)) */
static double pcg_normal(RCRE_RNG* r) {
    const double u1 = 1.0 - rcre_rng_pcg_next_f64(r);
    const double u2 = rcre_rng_pcg_next_f64(r);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* one leapfrog step: (x, r) -> (x1, r1); g is scratch (d) */
static void mcmc_leapfrog_one(const double* x, const double* r, double eps,
                              int dir, rcre_mcmc_grad_t grad, void* user,
                              int d, double* g, double* x1, double* r1) {
    memcpy(x1, x, (size_t)d * sizeof(double));
    memcpy(r1, r, (size_t)d * sizeof(double));
    grad(x1, d, g, user);
    for (int i = 0; i < d; ++i) r1[i] += 0.5 * eps * dir * g[i];
    for (int i = 0; i < d; ++i) x1[i] += eps * dir * r1[i];
    grad(x1, d, g, user);
    for (int i = 0; i < d; ++i) r1[i] += 0.5 * eps * dir * g[i];
}

/* ------------------------------------------------------------------ */
/* Metropolis-Hastings (random-walk, Gaussian proposal)               */
/* ------------------------------------------------------------------ */

RCRE_NODISCARD int rcre_mcmc_mh_sample_f64(int d, const double* x0,
                                           rcre_mcmc_logpdf_t logpdf,
                                           void* user, uint64_t seed,
                                           double proposal_sd,
                                           int n_samples, double* out,
                                           double* out_accept) {
    if (d < 1 || !x0 || !logpdf || !out || n_samples < 1 ||
        proposal_sd <= 0.0)
        return -1;
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);
    double* x = (double*)malloc((size_t)d * sizeof(double));
    double* q = (double*)malloc((size_t)d * sizeof(double));
    if (!x || !q) {
        free(x);
        free(q);
        return -1;
    }
    memcpy(x, x0, (size_t)d * sizeof(double));
    double lp = logpdf(x, d, user);
    int n_acc = 0;
    for (int k = 0; k < n_samples; ++k) {
        for (int i = 0; i < d; ++i)
            q[i] = x[i] + proposal_sd * pcg_normal(&rng);
        const double lq = logpdf(q, d, user);
        const double du = rcre_rng_pcg_next_f64(&rng);
        const int acc = (lq >= lp) ||
                        (isfinite(lq) && du < exp(lq - lp));
        if (acc) {
            memcpy(x, q, (size_t)d * sizeof(double));
            lp = lq;
            ++n_acc;
        }
        memcpy(&out[(size_t)k * d], x, (size_t)d * sizeof(double));
    }
    if (out_accept) *out_accept = (double)n_acc / (double)n_samples;
    free(x);
    free(q);
    return 0;
}

/* ------------------------------------------------------------------ */
/* HMC (fixed trajectory length L, fixed step eps)                    */
/* ------------------------------------------------------------------ */

RCRE_NODISCARD int rcre_mcmc_hmc_sample_f64(int d, const double* x0,
                                            rcre_mcmc_logpdf_t logpdf,
                                            rcre_mcmc_grad_t grad,
                                            void* user, uint64_t seed,
                                            double eps, int L,
                                            int n_samples, double* out,
                                            double* out_accept) {
    if (d < 1 || !x0 || !logpdf || !grad || !out || n_samples < 1 ||
        eps <= 0.0 || L < 1)
        return -1;
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);
    double* x  = (double*)malloc((size_t)d * sizeof(double));
    double* r  = (double*)malloc((size_t)d * sizeof(double));
    double* xn = (double*)malloc((size_t)d * sizeof(double));
    double* rn = (double*)malloc((size_t)d * sizeof(double));
    double* g  = (double*)malloc((size_t)d * sizeof(double));
    if (!x || !r || !xn || !rn || !g) {
        free(x); free(r); free(xn); free(rn); free(g);
        return -1;
    }
    memcpy(x, x0, (size_t)d * sizeof(double));
    int n_acc = 0;
    for (int k = 0; k < n_samples; ++k) {
        /* fresh momentum every iteration (standard; no carryover) */
        for (int i = 0; i < d; ++i) r[i] = pcg_normal(&rng);
        const double lp0 = logpdf(x, d, user);
        const double A0 = lp0 - 0.5 * mcmc_dot2(r, d);
        memcpy(xn, x, (size_t)d * sizeof(double));
        memcpy(rn, r, (size_t)d * sizeof(double));
        for (int s = 0; s < L; ++s)
            mcmc_leapfrog_one(xn, rn, eps, +1, grad, user, d, g, xn, rn);
        const double lp1 = logpdf(xn, d, user);
        const double A1 = lp1 - 0.5 * mcmc_dot2(rn, d);
        const double du = rcre_rng_pcg_next_f64(&rng);
        const double dA = A1 - A0;
        const int acc = (dA >= 0.0) ||
                        (isfinite(dA) && du < exp(dA < -745.0 ? -745.0 : dA));
        if (acc) memcpy(x, xn, (size_t)d * sizeof(double));
        memcpy(&out[(size_t)k * d], x, (size_t)d * sizeof(double));
        if (acc) ++n_acc;
    }
    if (out_accept) *out_accept = (double)n_acc / (double)n_samples;
    free(x); free(r); free(xn); free(rn); free(g);
    return 0;
}

/* ------------------------------------------------------------------ */
/* NUTS (Hoffman & Gelman 2014, Algorithm 3 + Algorithm 6 dual avg.)  */
/* ------------------------------------------------------------------ */

#define RCRE_NUTS_DIVERGENCE_TOL 1000.0
#define RCRE_NUTS_TARGET_ACCEPT  0.80
#define RCRE_NUTS_EPS_MIN        1e-3
#define RCRE_NUTS_EPS_MAX        5.0

static int nuts_no_uturn(const double* xm, const double* xp,
                         const double* rm, const double* rp, int d) {
    double dm = 0.0, dp = 0.0;
    for (int i = 0; i < d; ++i) {
        const double dx = xp[i] - xm[i];
        dm += dx * rm[i];
        dp += dx * rp[i];
    }
    return (dm >= 0.0) && (dp >= 0.0);
}

typedef struct {
    int d;
    rcre_mcmc_logpdf_t logpdf;
    rcre_mcmc_grad_t grad;
    void* user;
    RCRE_RNG* rng;
    double eps;
    double A0;
    double H0;
    double log_u;
    double* g;
    double* xn;
    double* rn;
    /* per-depth alias-free scratch: (max_tree + 1) * 6 * d */
    double* depth_buf;
} RCRE_NutsCtx;

typedef struct {
    int n;
    int s;
    int diverged;
    double alpha_sum;
    int n_alpha;
} RCRE_NutsTreeRes;

/* Hoffman & Gelman (2014) Algorithm 3 recursive BuildTree (exact slice
 * NUTS with symmetric two-endpoint doubling and subtree U-turn checks).
 * out_xm/rm/xp/rp/q must not alias q_in/p_in. */
static RCRE_NutsTreeRes nuts_build_tree(RCRE_NutsCtx* ctx, int depth,
                                        const double* q_in, const double* p_in,
                                        int v, int j,
                                        double* out_xm, double* out_rm,
                                        double* out_xp, double* out_rp,
                                        double* out_q) {
    const int d = ctx->d;
    const size_t bytes = (size_t)d * sizeof(double);
    RCRE_NutsTreeRes res = {0, 0, 0, 0.0, 0};

    if (j == 0) {
        mcmc_leapfrog_one(q_in, p_in, ctx->eps, v, ctx->grad, ctx->user,
                          d, ctx->g, ctx->xn, ctx->rn);
        const double lpn = ctx->logpdf(ctx->xn, d, ctx->user);
        const double An = lpn - 0.5 * mcmc_dot2(ctx->rn, d);
        memcpy(out_xm, ctx->xn, bytes);
        memcpy(out_rm, ctx->rn, bytes);
        memcpy(out_xp, ctx->xn, bytes);
        memcpy(out_rp, ctx->rn, bytes);
        memcpy(out_q, ctx->xn, bytes);
        res.n_alpha = 1;
        if (!isfinite(An) || fabs(-An - ctx->H0) > RCRE_NUTS_DIVERGENCE_TOL) {
            res.diverged = 1;
            res.s = 0;
            res.n = 0;
            res.alpha_sum = 0.0;
            return res;
        }
        res.n = (ctx->log_u <= An) ? 1 : 0;
        res.s = (ctx->log_u < RCRE_NUTS_DIVERGENCE_TOL + An) ? 1 : 0;
        const double dA = An - ctx->A0;
        res.alpha_sum = (dA >= 0.0) ? 1.0 : exp(dA < -745.0 ? -745.0 : dA);
        return res;
    }

    double* slot = ctx->depth_buf + (size_t)depth * 6u * (size_t)d;
    double* q_start = slot;
    double* p_start = slot + d;
    double* dx = slot + 2 * d;
    double* dr = slot + 3 * d;
    double* q1 = slot + 4 * d;
    double* q2 = slot + 5 * d;

    res = nuts_build_tree(ctx, depth + 1, q_in, p_in, v, j - 1,
                          out_xm, out_rm, out_xp, out_rp, q1);
    memcpy(out_q, q1, bytes);
    if (res.s == 1) {
        RCRE_NutsTreeRes r2;
        if (v == -1) {
            memcpy(q_start, out_xm, bytes);
            memcpy(p_start, out_rm, bytes);
            r2 = nuts_build_tree(ctx, depth + 1, q_start, p_start, -1, j - 1,
                                 out_xm, out_rm, dx, dr, q2);
        } else {
            memcpy(q_start, out_xp, bytes);
            memcpy(p_start, out_rp, bytes);
            r2 = nuts_build_tree(ctx, depth + 1, q_start, p_start, +1, j - 1,
                                 dx, dr, out_xp, out_rp, q2);
        }
        const int n_tot = res.n + r2.n;
        if (n_tot > 0) {
            const double u = rcre_rng_pcg_next_f64(ctx->rng);
            if (u * (double)n_tot < (double)r2.n) memcpy(out_q, q2, bytes);
        }
        res.alpha_sum += r2.alpha_sum;
        res.n_alpha += r2.n_alpha;
        res.diverged |= r2.diverged;
        res.s = r2.s && nuts_no_uturn(out_xm, out_xp, out_rm, out_rp, d);
        res.n = n_tot;
    }
    return res;
}

RCRE_NODISCARD int rcre_mcmc_nuts_sample_f64(int d, const double* x0,
                                             rcre_mcmc_logpdf_t logpdf,
                                             rcre_mcmc_grad_t grad,
                                             void* user, uint64_t seed,
                                             int n_adapt, int n_samples,
                                             double eps0, int max_tree,
                                             double* out, double* out_accept,
                                             RCRE_NUTSReport* report) {
    if (d < 1 || !x0 || !logpdf || !grad || !out || n_samples < 1 ||
        max_tree < 1)
        return -1;
    if (max_tree > 20) max_tree = 20;

    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);

    const size_t bytes = (size_t)d * sizeof(double);
    double* x  = (double*)malloc(bytes);
    double* r  = (double*)malloc(bytes);
    double* xm = (double*)malloc(bytes);
    double* rm = (double*)malloc(bytes);
    double* xp = (double*)malloc(bytes);
    double* rp = (double*)malloc(bytes);
    double* xn = (double*)malloc(bytes);
    double* rn = (double*)malloc(bytes);
    double* g  = (double*)malloc(bytes);
    double* q_start = (double*)malloc(bytes);
    double* p_start = (double*)malloc(bytes);
    double* q_prop  = (double*)malloc(bytes);
    double* dx = (double*)malloc(bytes);
    double* dr = (double*)malloc(bytes);
    double* depth_buf = (double*)malloc((size_t)(max_tree + 1) * 6u * bytes);
    if (!x || !r || !xm || !rm || !xp || !rp || !xn || !rn || !g ||
        !q_start || !p_start || !q_prop || !dx || !dr || !depth_buf) {
        free(x); free(r); free(xm); free(rm); free(xp); free(rp);
        free(xn); free(rn); free(g); free(q_start); free(p_start);
        free(q_prop); free(dx); free(dr); free(depth_buf);
        return -1;
    }
    memcpy(x, x0, bytes);
    const double lp0start = logpdf(x, d, user);
    if (!isfinite(lp0start)) {
        free(x); free(r); free(xm); free(rm); free(xp); free(rp);
        free(xn); free(rn); free(g); free(q_start); free(p_start);
        free(q_prop); free(dx); free(dr); free(depth_buf);
        return -1; /* infeasible start */
    }

    double eps = (eps0 > 0.0) ? eps0 : 0.1;
    if (eps < RCRE_NUTS_EPS_MIN) eps = RCRE_NUTS_EPS_MIN;
    if (eps > RCRE_NUTS_EPS_MAX) eps = RCRE_NUTS_EPS_MAX;

    /* Hoffman & Gelman (2014) Algorithm 6 dual averaging state */
    const double mu = log(10.0 * eps);
    const double da_gamma = 0.05;
    const double da_t0 = 10.0;
    const double da_kappa = 0.75;
    double log_eps_bar = log(eps);
    double Hbar = 0.0;

    int sample_acc = 0;   /* non-root moves in the sampling phase */
    int divergent_count = 0;
    int iters = n_adapt + n_samples;

    for (int k = 0; k < iters; ++k) {
        for (int i = 0; i < d; ++i) r[i] = pcg_normal(&rng);
        const double lp = logpdf(x, d, user);
        const double A0 = lp - 0.5 * mcmc_dot2(r, d);
        const double H0 = -A0;
        const double log_u = A0 + log(1.0 - rcre_rng_pcg_next_f64(&rng));

        memcpy(xm, x, bytes);
        memcpy(rm, r, bytes);
        memcpy(xp, x, bytes);
        memcpy(rp, r, bytes);

        RCRE_NutsCtx ctx = {
            d, logpdf, grad, user, &rng, eps, A0, H0, log_u,
            g, xn, rn, depth_buf
        };

        int n = 1;
        int s = 1;
        int j = 0;
        int moved = 0;
        int diverged = 0;
        double alpha_sum = 0.0;
        int n_alpha = 0;

        while (s == 1 && j < max_tree) {
            const int v = (rcre_rng_pcg_next_f64(&rng) < 0.5) ? -1 : +1;
            RCRE_NutsTreeRes tr;
            if (v == -1) {
                memcpy(q_start, xm, bytes);
                memcpy(p_start, rm, bytes);
                tr = nuts_build_tree(&ctx, 0, q_start, p_start, -1, j,
                                     xm, rm, dx, dr, q_prop);
            } else {
                memcpy(q_start, xp, bytes);
                memcpy(p_start, rp, bytes);
                tr = nuts_build_tree(&ctx, 0, q_start, p_start, +1, j,
                                     dx, dr, xp, rp, q_prop);
            }
            if (tr.s == 1 && n > 0) {
                const double acc_prob = (tr.n < n)
                                            ? (double)tr.n / (double)n
                                            : 1.0;
                if (rcre_rng_pcg_next_f64(&rng) < acc_prob) {
                    memcpy(x, q_prop, bytes);
                    moved = 1;
                }
            }
            n += tr.n;
            diverged |= tr.diverged;
            alpha_sum += tr.alpha_sum;
            n_alpha += tr.n_alpha;
            s = tr.s && nuts_no_uturn(xm, xp, rm, rp, d);
            ++j;
        }
        if (diverged) ++divergent_count;

        if (k >= n_adapt) {
            const int di = k - n_adapt;
            memcpy(&out[(size_t)di * (size_t)d], x, bytes);
            if (moved) ++sample_acc;
        } else {
            const double m = (double)(k + 1);
            const double alpha_stat = (n_alpha > 0)
                                          ? (alpha_sum / (double)n_alpha)
                                          : 0.0;
            const double w = 1.0 / (m + da_t0);
            Hbar = (1.0 - w) * Hbar + w * (RCRE_NUTS_TARGET_ACCEPT - alpha_stat);
            double log_eps = mu - (sqrt(m) / da_gamma) * Hbar;
            if (log_eps < log(RCRE_NUTS_EPS_MIN)) log_eps = log(RCRE_NUTS_EPS_MIN);
            if (log_eps > log(RCRE_NUTS_EPS_MAX)) log_eps = log(RCRE_NUTS_EPS_MAX);
            eps = exp(log_eps);
            const double eta = pow(m, -da_kappa);
            log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar;
            if (k + 1 == n_adapt) {
                double le = log_eps_bar;
                if (le < log(RCRE_NUTS_EPS_MIN)) le = log(RCRE_NUTS_EPS_MIN);
                if (le > log(RCRE_NUTS_EPS_MAX)) le = log(RCRE_NUTS_EPS_MAX);
                eps = exp(le);
            }
        }
    }

    if (report) {
        report->accept = sample_acc;
        report->divergent = divergent_count;
        report->final_eps = eps;
    }
    if (out_accept)
        *out_accept = (n_samples > 0)
                          ? (double)sample_acc / (double)n_samples
                          : 0.0;
    free(x); free(r); free(xm); free(rm); free(xp); free(rp);
    free(xn); free(rn); free(g); free(q_start); free(p_start);
    free(q_prop); free(dx); free(dr); free(depth_buf);
    return 0;
}

/* ------------------------------------------------------------------ */
/* ESS — initial monotone sequence (Geyer 1992)                       */
/* ------------------------------------------------------------------ */

RCRE_NODISCARD double rcre_mcmc_ess_f64(const double* y, int n, int lag_max) {
    if (!y || n < 4) return (double)n;
    if (lag_max <= 0 || lag_max > n / 2) lag_max = n / 2;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += y[i];
    mean /= (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double dv = y[i] - mean;
        var += dv * dv;
    }
    var /= (double)n;
    if (var <= 0.0) return (double)n;
    /* ACF at even+odd pairs, stop at first negative cumulative */
    double sum = 0.0; /* running tau = 2*sum(rho pairs) - 1 */
    double base = (double)n;
    for (int lag = 1; lag <= lag_max; lag += 2) {
        double c0 = 0.0, c1 = 0.0;
        for (int i = 0; i + lag < n; ++i)
            c0 += (y[i] - mean) * (y[i + lag] - mean);
        if (lag + 1 < n)
            for (int i = 0; i + lag + 1 < n; ++i)
                c1 += (y[i] - mean) * (y[i + lag + 1] - mean);
        const double pair = (c0 + c1) / (base * var);
        sum += pair;
        if (sum < 0.0) break; /* monotone-sequence truncation */
        if (c0 <= 0.0 && c1 <= 0.0) break; /* tail is noise */
    }
    double tau = 2.0 * sum - 1.0;
    if (tau < 1.0) tau = 1.0;
    return base / tau;
}

/* ------------------------------------------------------------------ */
/* Box integrator: plain / antithetic / stratified / Sobol' / Halton  */
/* ------------------------------------------------------------------ */

RCRE_NODISCARD int rcre_mcmc_integrate_f64(int d,
                                           double (*f)(const double* x,
                                                       void* user),
                                           void* user,
                                           const double* lo,
                                           const double* hi, int method,
                                           int n, uint64_t seed,
                                           double* out_value,
                                           double* out_stderr,
                                           int* out_n_used) {
    if (d < 1 || d > RCRE_QRNG_SOBOL_DIM || !f || !lo || !hi ||
        !out_value || n < 1)
        return -1;
    for (int i = 0; i < d; ++i)
        if (hi[i] <= lo[i]) return -1;
    if (method == 1 && n % 2 != 0) return -1; /* antithetic: pairs */
    if (method < 0 || method > 4) return -1;

    double* pt = (double*)malloc((size_t)d * sizeof(double));
    double* uvec = (double*)malloc((size_t)d * sizeof(double));
    if (!pt || !uvec) {
        free(pt);
        free(uvec);
        return -1;
    }
    RCRE_RNG rng;
    rcre_rng_pcg_init(&rng, seed);

    /* stratified: use the nearest perfect d-th power n = s^d (>= 4) */
    int nused = n;
    int s = 1;
    if (method == 2) {
        double sd = pow((double)n, 1.0 / (double)d);
        s = (int)(sd + 0.5);
        if (s < 2) s = 2;
        nused = 1;
        for (int i = 0; i < d; ++i) nused *= s;
    }
    if (method == 1) nused = n;

    double ssum = 0.0, ssum2 = 0.0;
    double vol = 1.0;
    for (int i = 0; i < d; ++i) vol *= hi[i] - lo[i];

    for (int i = 0; i < nused; ++i) {
        if (method == 0) {
            for (int j = 0; j < d; ++j)
                pt[j] = rcre_rng_pcg_next_f64(&rng);
        } else if (method == 1) {
            /* antithetic pair: point i and i+1 share one uniform vector
             * u ~ U[0,1)^d and evaluate f(u), f(1-u). The raw uniforms
             * live in uvec (pt gets destroyed by the box mapping). */
            if (i % 2 == 0) {
                for (int j = 0; j < d; ++j) {
                    uvec[j] = rcre_rng_pcg_next_f64(&rng);
                    pt[j] = uvec[j];
                }
            } else {
                for (int j = 0; j < d; ++j) pt[j] = 1.0 - uvec[j];
            }
        } else if (method == 2) {
            /* stratified: stratum cell = base-s digits of i, jitter
             * uniform inside the cell (PCG64, fixed order) */
            long long rem = i;
            for (int j = 0; j < d; ++j) {
                const long long digit = rem % s;
                rem /= s;
                pt[j] = ((double)digit + rcre_rng_pcg_next_f64(&rng)) /
                        (double)s;
            }
        } else if (method == 3) {
            rcre_qrng_sobol_at((uint64_t)i, d, pt);
        } else { /* method 4 */
            if (d > RCRE_QRNG_HALTON_DIM) {
                free(pt);
                free(uvec);
                return -1;
            }
            rcre_qrng_halton_at((uint64_t)i, d, pt);
        }
        for (int j = 0; j < d; ++j)
            pt[j] = lo[j] + pt[j] * (hi[j] - lo[j]);
        const double val = f(pt, user) * vol;
        ssum += val;
        ssum2 += val * val;
    }

    *out_value = ssum / (double)nused;
    if (out_n_used) *out_n_used = nused;
    double se = 0.0;
    if (nused > 1) {
        const double m = ssum / (double)nused;
        double vv = ssum2 / (double)nused - m * m;
        if (vv < 0.0) vv = 0.0;
        se = sqrt(vv / (double)nused);
    }
    if (out_stderr) *out_stderr = se;
    free(pt);
    free(uvec);
    return 0;
}
