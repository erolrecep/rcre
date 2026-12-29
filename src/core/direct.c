/**
 * @file direct.c
 * @brief Direct factorizations and symmetric eigendecomposition, F64 (H3)
 *
 * Dense direct factorization building blocks for the HPC scientific stack:
 *
 *  - LU with partial pivoting (dgetrf/dgetrs-class): factor + solve.
 *  - Cholesky (dpotrf/dpotrs-class) for symmetric positive-definite.
 *  - Householder QR (dgeqrf-class): factor, explicit Q, least squares.
 *  - Symmetric eigendecomposition (dsyev-class): Householder reduction
 *    to tridiagonal form + Wilkinson-shift implicit QL iteration on the
 *    tridiagonal, eigenvalues always, eigenvectors optional.
 *
 * Conventions: row-major throughout (RCRE), F64, deterministic plain
 * sequential (fixed loop order). Householder reflectors use the scaled
 * storage form H = I - tau*u*u^T with u[0] = 1 and
 *
 *     tau = 2 / (u^T u)              (the exact Householder coefficient
 *                                     for the unnormalized scaled vector;
 *                                     note: NOT 2/(1 + u^T u) — that
 *                                     variant is wrong for m = 1 and
 *                                     was caught by the Q-orthogonality
 *                                     audit during H3 development).
 *
 * The tridiagonal trailing update is the exact 3-term HAH form
 * A' = A - tau (u (A u)^T + (A u) u^T) + tau^2 (u^T A u) u u^T
 * (verified against an explicit full-matrix HAH oracle to ~1e-16).
 */

#include "rcre.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* LU with partial pivoting                                                  */
/* ========================================================================= */

int rcre_linalg_lu_factor_f64(double* A, size_t lda, size_t n, size_t* piv) {
    for (size_t k = 0; k < n; ++k) {
        size_t p = k;
        double best = fabs(A[k * lda + k]);
        for (size_t i = k + 1; i < n; ++i) {
            const double m = fabs(A[i * lda + k]);
            if (m > best) { best = m; p = i; }
        }
        piv[k] = p;
        if (p != k) {
            /* swap the ENTIRE row, including the L multipliers in
             * columns 0..k-1 — skipping them breaks the P consistency
             * (PA = LU) — caught by the n = 3 audit. */
            for (size_t j = 0; j < n; ++j) {
                const double t = A[k * lda + j];
                A[k * lda + j] = A[p * lda + j];
                A[p * lda + j] = t;
            }
        }
        if (best == 0.0) return -1;
        const double inv = 1.0 / A[k * lda + k];
        for (size_t i = k + 1; i < n; ++i) {
            const double m = A[i * lda + k] * inv;
            A[i * lda + k] = m;
            double* a_i = A + i * lda;
            const double* a_k = A + k * lda;
            for (size_t j = k + 1; j < n; ++j)
                a_i[j] -= m * a_k[j];
        }
    }
    return 0;
}

int rcre_linalg_lu_solve_f64(const double* A, size_t lda, const size_t* piv,
                             size_t n, double* B, size_t ldx, size_t nrhs) {
    for (size_t k = 0; k < n; ++k) {
        const size_t p = piv[k];
        if (p != k)
            for (size_t r = 0; r < nrhs; ++r) {
                const double t = B[k * ldx + r];
                B[k * ldx + r] = B[p * ldx + r];
                B[p * ldx + r] = t;
            }
    }
    for (size_t i = 1; i < n; ++i)
        for (size_t r = 0; r < nrhs; ++r) {
            double s = B[i * ldx + r];
            const double* a_i = A + i * lda;
            for (size_t k = 0; k < i; ++k)
                s -= a_i[k] * B[k * ldx + r];
            B[i * ldx + r] = s;
        }
    for (size_t i = n; i-- > 0;) {
        const size_t ii = i;
        for (size_t r = 0; r < nrhs; ++r) {
            double s = B[ii * ldx + r];
            const double* a_i = A + ii * lda;
            for (size_t k = ii + 1; k < n; ++k)
                s -= a_i[k] * B[k * ldx + r];
            B[ii * ldx + r] = s / a_i[ii];
        }
    }
    return 0;
}

int rcre_linalg_solve_f64(const double* A, size_t lda, size_t n,
                          double* B, size_t ldx, size_t nrhs) {
    if (lda != n) return -1; /* square packed input only */
    double* work = (double*)malloc(n * n * sizeof(double));
    size_t* piv = (size_t*)malloc(n * sizeof(size_t));
    memcpy(work, A, n * n * sizeof(double));
    int rc = rcre_linalg_lu_factor_f64(work, n, n, piv);
    if (rc == 0) rc = rcre_linalg_lu_solve_f64(work, n, piv, n, B, ldx, nrhs);
    free(work);
    free(piv);
    return rc;
}

/* ========================================================================= */
/* Cholesky (SPD)                                                            */
/* ========================================================================= */

int rcre_linalg_cholesky_f64(double* A, size_t lda, size_t n, int lower) {
    if (lower) {
        for (size_t j = 0; j < n; ++j)
            for (size_t i = j; i < n; ++i) {
                double s = A[i * lda + j];
                for (size_t k = 0; k < j; ++k)
                    s -= A[i * lda + k] * A[j * lda + k];
                if (i == j) {
                    if (s <= 0.0) return -1;
                    A[i * lda + j] = sqrt(s);
                } else {
                    A[i * lda + j] = s / A[j * lda + j];
                }
            }
    } else {
        for (size_t j = 0; j < n; ++j)
            for (size_t i = j; i < n; ++i) {
                double s = A[i * lda + j];
                for (size_t k = 0; k < j; ++k)
                    s -= A[k * lda + i] * A[k * lda + j];
                if (i == j) {
                    if (s <= 0.0) return -1;
                    A[i * lda + j] = sqrt(s);
                } else {
                    A[i * lda + j] = s / A[j * lda + j];
                }
            }
    }
    return 0;
}

/**
 * @brief Solve A X = B from a Cholesky factor (row-major, multi-RHS).
 * Lower-packed L: L y = B (forward) then L^T x = y (lower, transposed).
 * Upper-packed L^T: (L^T) y = B (upper) then L x = y (upper, transposed).
 * Uses the H2 trsm primitive.
 */
int rcre_linalg_cholesky_solve_f64(const double* F, size_t lda, size_t n,
                                   double* B, size_t ldx, size_t nrhs, int lower) {
    if (lower) {
        if (rcre_linalg_trsm_f64(0, 0, 0, 1.0, F, lda, B, ldx, n, nrhs) != 0)
            return -1;
        if (rcre_linalg_trsm_f64(0, 1, 0, 1.0, F, lda, B, ldx, n, nrhs) != 0)
            return -1;
    } else {
        if (rcre_linalg_trsm_f64(1, 0, 0, 1.0, F, lda, B, ldx, n, nrhs) != 0)
            return -1;
        if (rcre_linalg_trsm_f64(1, 1, 0, 1.0, F, lda, B, ldx, n, nrhs) != 0)
            return -1;
    }
    return 0;
}

/* ========================================================================= */
/* Householder QR                                                            */
/* ========================================================================= */

int rcre_linalg_qr_factor_f64(double* A, size_t lda, size_t m, size_t n,
                              double* tau) {
    const size_t kmax = (m < n) ? m : n;
    for (size_t k = 0; k < kmax; ++k) {
        double norm = 0.0;
        for (size_t i = k; i < m; ++i) {
            const double v = A[i * lda + k];
            norm += v * v;
        }
        norm = sqrt(norm);
        if (norm == 0.0) { tau[k] = 0.0; continue; }
        const double x0 = A[k * lda + k];
        double beta = (x0 >= 0.0) ? -norm : norm;
        if (x0 == 0.0) beta = -norm;
        const double v0 = x0 - beta;
        A[k * lda + k] = beta;
        for (size_t i = k + 1; i < m; ++i)
            A[i * lda + k] /= v0;
        /* tau = 2 / (u^T u), u[0] = 1 (scaled storage) */
        double uu = 1.0;
        for (size_t i = k + 1; i < m; ++i) {
            const double v = A[i * lda + k];
            uu += v * v;
        }
        tau[k] = 2.0 / uu;
        for (size_t j = k + 1; j < n; ++j) {
            double dot = A[k * lda + j]; /* u[0] = 1 term */
            for (size_t i = k + 1; i < m; ++i)
                dot += A[i * lda + k] * A[i * lda + j];
            dot *= tau[k];
            A[k * lda + j] -= dot;
            for (size_t i = k + 1; i < m; ++i)
                A[i * lda + j] -= dot * A[i * lda + k];
        }
    }
    return 0;
}

/**
 * @brief Explicit Q (m×m row-major) from a packed QR factorization.
 * The factorization computes R = H_{kmax-1} ... H_0 A (left application
 * in increasing k), so A = Q R with Q = H_0 H_1 ... H_{kmax-1} — the
 * REVERSE product. We therefore accumulate Q <- Q * H_k (right
 * multiplication, applied in increasing k): (Q H_k)[i,j] = Q[i,j] -
 * tau * u_j * (Q[i, k:] u), j >= k. NOTE the row loop is outer: each
 * row's dot product is computed before that row's entries change.
 */
void rcre_linalg_qr_q_f64(const double* A, size_t lda, size_t m, size_t n,
                          const double* tau, double* Q, size_t ldq) {
    const size_t kmax = (m < n) ? m : n;
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < m; ++j)
            Q[i * ldq + j] = (i == j) ? 1.0 : 0.0;
    for (size_t k = 0; k < kmax; ++k) {
        if (tau[k] == 0.0) continue;
        for (size_t i = 0; i < m; ++i) {
            double dot = Q[i * ldq + k]; /* u[0] = 1 term */
            for (size_t l = k + 1; l < m; ++l)
                dot += Q[i * ldq + l] * A[l * lda + k];
            dot *= tau[k];
            Q[i * ldq + k] -= dot;
            for (size_t j = k + 1; j < m; ++j)
                Q[i * ldq + j] -= dot * A[j * lda + k];
        }
    }
}

int rcre_linalg_qr_lsolve_f64(const double* A, size_t lda, size_t m, size_t n,
                              const double* tau, double* B, size_t ldx, size_t nrhs) {
    const size_t kmax = (m < n) ? m : n;
    for (size_t k = 0; k < kmax; ++k) {
        if (tau[k] == 0.0) continue;
        for (size_t r = 0; r < nrhs; ++r) {
            double dot = B[k * ldx + r];
            for (size_t i = k + 1; i < m; ++i)
                dot += A[i * lda + k] * B[i * ldx + r];
            dot *= tau[k];
            B[k * ldx + r] -= dot;
            for (size_t i = k + 1; i < m; ++i)
                B[i * ldx + r] -= dot * A[i * lda + k];
        }
    }
    for (size_t i = n; i-- > 0;) {
        const size_t ii = i;
        for (size_t r = 0; r < nrhs; ++r) {
            double s = B[ii * ldx + r];
            const double* a_i = A + ii * lda;
            for (size_t k = ii + 1; k < n; ++k)
                s -= a_i[k] * B[k * ldx + r];
            B[ii * ldx + r] = (a_i[ii] == 0.0) ? s : s / a_i[ii];
        }
    }
    return 0;
}

/* ========================================================================= */
/* Symmetric eigendecomposition                                              */
/* ========================================================================= */

/**
 * @brief Householder reduction to tridiagonal (internal).
 * A (n×n row-major, in) — the trailing blocks are overwritten by the
 * reduction; d (n, out) = diagonal, e (n-1, out) = first off-diagonal
 * (e[n-1] set to 0 if the array has length n). Q (n×n row-major, in/out)
 * accumulates the reflector product Q = H_{n-2} ... H_0 so that
 * Q * A0 * Q^T = tridiag(d, e); if Q is NULL the vectors are discarded.
 */
static int sytrd_f64(double* A, size_t lda, size_t n, double* d, double* e,
                     double* Q, size_t ldq) {
    if (Q != NULL) {
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                Q[i * ldq + j] = (i == j) ? 1.0 : 0.0;
    }
    for (size_t k = 0; k + 1 < n; ++k) {
        const size_t m = n - k - 1;
        double nn = 0.0;
        for (size_t i = k + 1; i < n; ++i) {
            const double v = A[i * lda + k];
            nn += v * v;
        }
        nn = sqrt(nn);
        const double x0 = A[(k + 1) * lda + k];
        d[k] = A[k * lda + k]; /* unchanged by the reduction */
        if (nn == 0.0) { e[k] = 0.0; continue; }
        double sigma = (x0 >= 0.0) ? -nn : nn;
        if (x0 == 0.0) sigma = -nn;
        const double v0 = x0 - sigma;
        /* store the scaled Householder vector in the sub-diagonal:
         * A[k+1, k] := u[0] = 1, A[k+2:, k] := x[i]/v0.
         * (FORGETTING to write A[k+1,k] = 1 leaves x0 there, corrupting
         * uu, W, and the Q accumulation — caught by the n = 2 audit.) */
        A[(k + 1) * lda + k] = 1.0;
        for (size_t i = k + 2; i < n; ++i)
            A[i * lda + k] /= v0;
        /* uu = u^T u over the WHOLE stored vector (u[0] = 1 is A[k+1,k]) */
        double uu = 0.0;
        for (size_t i = k + 1; i < n; ++i) {
            const double v = A[i * lda + k];
            uu += v * v;
        }
        const double tau = 2.0 / uu;
        /* e[k] = (H A H)[k, k+1] = A[k,k+1] - tau * (row_k · u).
         * u = (1, x[v0-scaled]): the first term uses the ORIGINAL
         * A[k,k+1] (u[0] = 1); the rest read the now-scaled column.
         * rowk = A[k,k+1] + sum_{l>k+1} A[k,l] * (A[l,k]/v0) */
        double rowk = A[k * lda + k + 1];
        for (size_t l = k + 2; l < n; ++l)
            rowk += A[k * lda + l] * A[l * lda + k];
        e[k] = A[k * lda + k + 1] - tau * rowk;
        /* trailing: W = (trailing A) u; A' = A - tau(Wu^T + uW^T)
         *          + tau^2 (u^T W) u u^T  (exact HAH) */
        double* W = (double*)malloc(m * sizeof(double));
        for (size_t j = 0; j < m; ++j) {
            double s = 0.0;
            for (size_t l = 0; l < m; ++l)
                s += A[(k + 1 + j) * lda + (k + 1 + l)] * A[(k + 1 + l) * lda + k];
            W[j] = s;
        }
        double uW = 0.0;
        for (size_t i = 0; i < m; ++i)
            uW += A[(k + 1 + i) * lda + k] * W[i];
        for (size_t i = 0; i < m; ++i) {
            const double ui = A[(k + 1 + i) * lda + k];
            for (size_t j = i; j < m; ++j) {
                const double uj = A[(k + 1 + j) * lda + k];
                const double v = A[(k + 1 + i) * lda + (k + 1 + j)]
                               - tau * (W[i] * uj + ui * W[j])
                               + tau * tau * uW * ui * uj;
                A[(k + 1 + i) * lda + (k + 1 + j)] = v;
                A[(k + 1 + j) * lda + (k + 1 + i)] = v;
            }
        }
        free(W);
        /* Q <- Q * H_k (RIGHT multiplication, increasing k):
         * on return Q = H_0 H_1 ... H_{n-2} = L^T, so that with the
         * QL eigenvector V_T: A = (L^T V_T) D (L^T V_T)^T. Each row i:
         * q[i, k:m] <- q[i, k:m] - tau * u * (q[i, k:m] . u), u in the
         * stored column k (u[0] = 1 implicit). */
        if (Q != NULL) {
            for (size_t i = 0; i < n; ++i) {
                double dot = Q[i * ldq + k + 1]; /* u[0] = 1 term */
                for (size_t l = k + 2; l < n; ++l)
                    dot += Q[i * ldq + l] * A[l * lda + k];
                dot *= tau;
                Q[i * ldq + k + 1] -= dot;
                for (size_t j = k + 2; j < n; ++j)
                    Q[i * ldq + j] -= dot * A[j * lda + k];
            }
        }
    }
    d[n - 1] = A[(n - 1) * lda + (n - 1)];
    if (n > 0) e[n - 1] = 0.0;
    return 0;
}

/**
 * @brief Wilkinson-shift implicit QL bulge-chasing iteration on a
 * symmetric tridiagonal matrix (d, e in/out, length n; e[n-1] unused).
 *
 * Standard implicit QL tridiagonal eigensolver (tql2/dsteqr):
 *  - Zero scratch heap allocations (O(1) stack state).
 *  - O(n^2) total work for eigenvalues, O(n^3) with eigenvectors.
 *  - Overflow/underflow-safe Givens rotations via hypot().
 *  - Exact similarity accumulation S <- S * G_i on row-major S (ldv)
 *    seeded with sytrd's Householder Q so A*S = S*diag(w) on return.
 *
 * Returns 0 on convergence, -1 if any eigenvalue exceeds 60 iterations.
 */
static int steqr_f64(double* d, double* e, size_t n,
                     double* S, size_t ldv, int compute_vectors) {
    if (n <= 1) return 0;
    const double EPS = 2.220446049250313e-16;
    const int max_iter = 60;
    e[n - 1] = 0.0;
    for (size_t l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            /* Find smallest m in [l, n-1] with negligible e[m]. */
            size_t m = l;
            while (m + 1 < n) {
                const double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= EPS * dd) {
                    e[m] = 0.0;
                    break;
                }
                ++m;
            }
            if (m == l) break;
            if (++iter > max_iter) return -1;
            /* Wilkinson shift from leading 2x2 (d[l], e[l]; e[l], d[l+1]). */
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            /* Implicit QL bulge chase from m-1 down to l. */
            double s = 1.0, c = 1.0, p = 0.0;
            int underflow = 0;
            for (size_t i = m; i-- > l;) {
                const double f = s * e[i];
                const double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if (compute_vectors && S != NULL) {
                    for (size_t k = 0; k < n; ++k) {
                        const double z_i   = S[k * ldv + i];
                        const double z_ip1 = S[k * ldv + (i + 1)];
                        S[k * ldv + (i + 1)] = s * z_i + c * z_ip1;
                        S[k * ldv + i]       = c * z_i - s * z_ip1;
                    }
                }
            }
            if (underflow) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    return 0;
}

int rcre_linalg_syev_f64(double* A, size_t lda, size_t n, int compute_vectors,
                         double* w, double* V, size_t ldv) {
    if (n == 0) return 0;
    double* e = (double*)malloc((n > 1 ? n : 1) * sizeof(double));
    int rc;
    if (compute_vectors) {
        /* S starts as S0 = Q_trd (T = S0^T A S0) and is updated
         * S <- S*Q_k per QL sweep. When T is finally diagonal,
         * S = S0*Q_1 ... Q_k is the eigenvector matrix:
         * A*S = S*diag(w). */
        double* S = (double*)malloc(n * n * sizeof(double));
        rc = sytrd_f64(A, lda, n, w, e, S, n);
        if (rc == 0) rc = steqr_f64(w, e, n, S, n, 1);
        if (rc == 0 && V != NULL)
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    V[i * ldv + j] = S[i * n + j];
        free(S);
    } else {
        rc = sytrd_f64(A, lda, n, w, e, NULL, 0);
        if (rc == 0) rc = steqr_f64(w, e, n, NULL, 0, 0);
    }
    free(e);
    if (rc != 0) return rc;
    /* ascending sort, transporting eigenvector columns */
    for (size_t i = 0; i + 1 < n; ++i) {
        size_t p = i;
        for (size_t j = i + 1; j < n; ++j)
            if (w[j] < w[p]) p = j;
        if (p != i) {
            const double t = w[i];
            w[i] = w[p];
            w[p] = t;
            if (compute_vectors && V != NULL)
                for (size_t r = 0; r < n; ++r) {
                    const double t2 = V[r * ldv + i];
                    V[r * ldv + i] = V[r * ldv + p];
                    V[r * ldv + p] = t2;
                }
        }
    }
    return 0;
}
