/* RCRE H9 — 3-D structured-grid PDE (2.6.0).
 *
 *   - 7-point Dirichlet stencil (h=1), F64, slab-parallel.
 *   - 3-D Poisson spectral solver: the 7-point operator
 *         A = T_x (x) I (x) I + I (x) T_y (x) I + I (x) I (x) T_z,
 *         T = tridiag(-1, 2, -1)
 *     is diagonalized by the product of 1-D DST-I eigenvectors (the
 *     H7 2-D spectral solver, extended to 3 axes with a strided-line
 *     driver — no transposes).
 *
 * LAYOUT (the H4/H7 2-D layout, extended): point (i, j, k) with
 *   0 <= i < nx (x), 0 <= j < ny (y), 0 <= k < nz (z),
 *   flat index c = j*nz*nx + k*nx + i  (row-major, k fastest).
 *
 * Determinism: every parallel stage is an independent transform line
 * or an element-wise pass with a fixed per-element expression —
 * results are BIT-IDENTICAL across pool sizes (pool == NULL means
 * serial). Task scratch is per-line (the H7 slab contract).
 *
 * Eigenvalues (DST-I mode p = 1..n on an axis of length n):
 *   lam_p = 2 - 2*cos(pi*p/(n+1))
 *   lambda_{i,j,k} = lam_x[i] + lam_y[j] + lam_z[k]   (1-indexed modes)
 */
#include "rcre.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ========================================================================= */
/* 7-point stencil (h=1), F64                                                */
/* ========================================================================= */

typedef struct {
    const double* u;
    double* v;
    size_t nx, ny, nz;
} RCRE_Stencil7Ctx;

/*
 * (A u)_{i,j,k} = 6 u_{i,j,k}
 *                - u_{i-1,j,k} - u_{i+1,j,k}
 *                - u_{i,j-1,k} - u_{i,j+1,k}
 *                - u_{i,j,k-1} - u_{i,j,k+1}
 * Zero-boundary convention (the caller folds boundary data into b).
 * One task = one (j, k) plane-pair line over i (the fastest axis).
 */
static void stencil7_line(const RCRE_Stencil7Ctx* s, size_t line) {
    const size_t nx = s->nx, nz = s->nz;
    const size_t j = line / nz;
    const size_t k = line % nz;
    const double* up = s->u + (line * nx) + 0;
    double* vline = s->v + line * nx;
    for (size_t i = 0; i < nx; ++i) {
        const size_t c = line * nx + i;
        double acc = 6.0 * s->u[c];
        if (i > 0) acc -= s->u[c - 1];
        if (i + 1 < nx) acc -= s->u[c + 1];
        if (j > 0) acc -= s->u[c - nz * nx];
        if (j + 1 < s->ny) acc -= s->u[c + nz * nx];
        if (k > 0) acc -= s->u[c - nx];
        if (k + 1 < nz) acc -= s->u[c + nx];
        vline[i] = acc;
    }
    (void)up;
}

static void stencil7_task(void* arg, size_t line) {
    stencil7_line((const RCRE_Stencil7Ctx*)arg, line);
}

RCRE_NODISCARD int rcre_pde_stencil7_f64(size_t nx, size_t ny, size_t nz,
                                         const double* u, double* v,
                                         RCRE_ThreadPool* pool) {
    if (!u || !v || nx == 0 || ny == 0 || nz == 0) return -1;
    RCRE_Stencil7Ctx s = {u, v, nx, ny, nz};
    const size_t lines = ny * nz;
    if (pool)
        rcre_threadpool_parallel_for(pool, lines, stencil7_task, &s);
    else
        for (size_t l = 0; l < lines; ++l) stencil7_task(&s, l);
    return 0;
}

/* ========================================================================= */
/* strided-line 1-D DST-I stage (3 axes, in-place)                           */
/* ========================================================================= */
/*
 * For each of `lines` lines, transform the length-`n` line in place:
 *   axis 0 (x): line (j,k) id = j*nz+k, base = (j*nz+k)*nx,   stride 1
 *   axis 1 (y): line (i,k) id = i*nz+k, base = i + k*nx,     stride nz*nx
 *   axis 2 (z): line (i,j) id = i*ny+j, base = j*nz*nx + i,  stride nx
 *
 * A read-only per-stage 1-D FFT plan is precomputed ONCE before the
 * parallel loop (zero malloc and zero cos/sin per line). When
 * N = 2*(n+1) is a power of two, a cached radix-2 DIT FFT runs on N.
 * Otherwise N = 2*q (q = n+1) is factored once via radix-2 and the two
 * real length-q sub-transforms are packed into a single complex
 * Bluestein-q FFT of length M = next_pow2(2*q - 1) (for 256^3,
 * q = 257 -> M = 1024, one cached FFT per line instead of 393,216
 * per-line Bluestein allocations).
 *
 * Determinism: read-only plan + slab-local scratch + fixed per-line
 * arithmetic -> bit-identical across pool sizes and slab counts.
 */

typedef struct {
    int n;        /* line length */
    int q;        /* n + 1 */
    int N;        /* 2 * (n + 1) */
    int is_pow2;  /* (N & (N - 1)) == 0 */
    size_t M;     /* FFT length: N if is_pow2, else next_pow2(2*q - 1) */
    double inv_M;
    size_t* bitrev; /* length M */
    double* tw_re;  /* length M, forward twiddles at [half + t] for stage m=2*half */
    double* tw_im;
    /* Bluestein-q tables (only when !is_pow2) */
    double* ch_re;  /* length q */
    double* ch_im;
    double* B_re;   /* length M, forward-FFT'd conjugate mirrored chirp */
    double* B_im;
    double* w2_re;  /* length q, exp(-2*pi*i*k/N) for k = 1..n */
    double* w2_im;
} RCRE_D3DFftPlan;

static void d3d_pow2_fft(const RCRE_D3DFftPlan* p, double* re, double* im,
                         int invert) {
    const size_t M = p->M;
    const size_t* br = p->bitrev;
    for (size_t i = 0; i < M; ++i) {
        const size_t j = br[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double* tw_re = p->tw_re;
    const double* tw_im = p->tw_im;
    if (!invert) {
        for (size_t m = 2; m <= M; m <<= 1) {
            const size_t half = m >> 1;
            const double* wrp = tw_re + half;
            const double* wip = tw_im + half;
            for (size_t k2 = 0; k2 < M; k2 += m) {
                for (size_t t = 0; t < half; ++t) {
                    const double wr = wrp[t], wi = wip[t];
                    const size_t a = k2 + t;
                    const size_t b = a + half;
                    const double brv = re[b], biv = im[b];
                    const double xr = wr * brv - wi * biv;
                    const double xi = wr * biv + wi * brv;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
        }
    } else {
        for (size_t m = 2; m <= M; m <<= 1) {
            const size_t half = m >> 1;
            const double* wrp = tw_re + half;
            const double* wip = tw_im + half;
            for (size_t k2 = 0; k2 < M; k2 += m) {
                for (size_t t = 0; t < half; ++t) {
                    const double wr = wrp[t], wi = -wip[t];
                    const size_t a = k2 + t;
                    const size_t b = a + half;
                    const double brv = re[b], biv = im[b];
                    const double xr = wr * brv - wi * biv;
                    const double xi = wr * biv + wi * brv;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
        }
    }
}

static void d3d_plan_free(RCRE_D3DFftPlan* p) {
    free(p->bitrev);
    free(p->tw_re);
    free(p->tw_im);
    free(p->ch_re);
    free(p->ch_im);
    free(p->B_re);
    free(p->B_im);
    free(p->w2_re);
    free(p->w2_im);
    memset(p, 0, sizeof(*p));
}

static int d3d_plan_init(RCRE_D3DFftPlan* p, int n) {
    memset(p, 0, sizeof(*p));
    const int q = n + 1;
    const int N = 2 * q;
    const int is_pow2 = (N & (N - 1)) == 0;
    size_t M = (size_t)N;
    if (!is_pow2) {
        M = 1;
        const size_t need = (size_t)(2 * q - 1);
        while (M < need) M <<= 1;
    }
    p->n = n;
    p->q = q;
    p->N = N;
    p->is_pow2 = is_pow2;
    p->M = M;
    p->inv_M = 1.0 / (double)M;

    p->bitrev = (size_t*)malloc(M * sizeof(size_t));
    p->tw_re = (double*)malloc(M * sizeof(double));
    p->tw_im = (double*)malloc(M * sizeof(double));
    if (!p->bitrev || !p->tw_re || !p->tw_im) {
        d3d_plan_free(p);
        return -1;
    }
    size_t logM = 0;
    for (size_t tmp = M; tmp > 1; tmp >>= 1) ++logM;
    for (size_t i = 0; i < M; ++i) {
        size_t r = 0, x = i;
        for (size_t b = 0; b < logM; ++b) {
            r = (r << 1) | (x & 1u);
            x >>= 1;
        }
        p->bitrev[i] = r;
    }
    p->tw_re[0] = 0.0;
    p->tw_im[0] = 0.0;
    for (size_t m = 2; m <= M; m <<= 1) {
        const size_t half = m >> 1;
        const double ang_step = -2.0 * M_PI / (double)m;
        for (size_t t = 0; t < half; ++t) {
            const double ang = ang_step * (double)t;
            p->tw_re[half + t] = cos(ang);
            p->tw_im[half + t] = sin(ang);
        }
    }

    if (!is_pow2) {
        const size_t qs = (size_t)q;
        p->ch_re = (double*)malloc(qs * sizeof(double));
        p->ch_im = (double*)malloc(qs * sizeof(double));
        p->B_re = (double*)calloc(M, sizeof(double));
        p->B_im = (double*)calloc(M, sizeof(double));
        p->w2_re = (double*)malloc(qs * sizeof(double));
        p->w2_im = (double*)malloc(qs * sizeof(double));
        if (!p->ch_re || !p->ch_im || !p->B_re || !p->B_im ||
            !p->w2_re || !p->w2_im) {
            d3d_plan_free(p);
            return -1;
        }
        const unsigned __int128 mod2q = (unsigned __int128)(2 * qs);
        for (size_t j = 0; j < qs; ++j) {
            const size_t r = (size_t)(((unsigned __int128)j * j) % mod2q);
            const double ang = -2.0 * M_PI * (double)r / (2.0 * (double)qs);
            const double cr = cos(ang), ci = sin(ang);
            p->ch_re[j] = cr;
            p->ch_im[j] = ci;
            p->B_re[j] = cr;
            p->B_im[j] = -ci;
        }
        for (size_t j = 1; j < qs; ++j) {
            p->B_re[M - j] = p->B_re[j];
            p->B_im[M - j] = p->B_im[j];
        }
        d3d_pow2_fft(p, p->B_re, p->B_im, 0);

        p->w2_re[0] = 1.0;
        p->w2_im[0] = 0.0;
        for (int k = 1; k <= n; ++k) {
            const double ang = -2.0 * M_PI * (double)k / (double)N;
            p->w2_re[k] = cos(ang);
            p->w2_im[k] = sin(ang);
        }
    }
    return 0;
}

typedef struct {
    double* data;
    size_t nx, ny, nz;
    int axis;
    int n;         /* line length */
    size_t stride;
    size_t l0, l1; /* slab: line range [l0, l1) */
    const RCRE_D3DFftPlan* plan;
    double* re;    /* slab-local, length plan->M */
    double* im;    /* slab-local, length plan->M */
    double* zr;    /* slab-local, length plan->q (only when !is_pow2) */
    double* zi;    /* slab-local, length plan->q (only when !is_pow2) */
} RCRE_D3DSlab;

static size_t d3d_line_base(const RCRE_D3DSlab* t, size_t id) {
    const size_t nx = t->nx, ny = t->ny, nz = t->nz;
    if (t->axis == 0) return id * nx; /* (j,k): id = j*nz + k */
    if (t->axis == 1) {
        /* (i,k): id = i*nz + k; line over j: c = j*nz*nx + k*nx + i,
         * base = i + k*nx, stride = nz*nx */
        const size_t i = id / nz;
        const size_t k = id % nz;
        return i + k * nx;
    }
    const size_t i = id / ny; /* axis 2: (i,j): id = i*ny + j */
    const size_t j = id % ny;
    return j * nz * nx + i; /* line over k: base = j*nz*nx + i, stride nx */
}

/* The per-line expression (the H7 DST-I, precomputed plan). */
static void d3d_line(const RCRE_D3DSlab* s, size_t id) {
    const RCRE_D3DFftPlan* p = s->plan;
    const int n = p->n;
    const int N = p->N;
    const size_t M = p->M;
    const size_t stride = s->stride;
    const size_t base = d3d_line_base(s, id);
    double* re = s->re;
    double* im = s->im;

    if (p->is_pow2) {
        memset(re, 0, M * sizeof(double));
        memset(im, 0, M * sizeof(double));
        for (int j = 1; j <= n; ++j) {
            const double x = s->data[base + (size_t)(j - 1) * stride];
            re[j] = x;
            re[N - j] = -x;
        }
        d3d_pow2_fft(p, re, im, 0);
        for (int k2 = 1; k2 <= n; ++k2)
            s->data[base + (size_t)(k2 - 1) * stride] = -im[k2];
        return;
    }

    /* Non-power-of-two N = 2*q: pack real even/odd length-q sub-signals
     * into z[t] = x[2t] + i*x[2t+1] and run one cached Bluestein-q FFT. */
    const int q = p->q;
    const size_t qs = (size_t)q;
    for (int t = 0; t < q; ++t) {
        const int m0 = 2 * t;
        const int m1 = m0 + 1;
        double e = 0.0, o = 0.0;
        if (m0 >= 1 && m0 <= n)
            e = s->data[base + (size_t)(m0 - 1) * stride];
        else if (m0 > q)
            e = -s->data[base + (size_t)(N - m0 - 1) * stride];
        if (m1 >= 1 && m1 <= n)
            o = s->data[base + (size_t)(m1 - 1) * stride];
        else if (m1 > q)
            o = -s->data[base + (size_t)(N - m1 - 1) * stride];
        const double cr = p->ch_re[t], ci = p->ch_im[t];
        re[t] = e * cr - o * ci;
        im[t] = e * ci + o * cr;
    }
    memset(re + qs, 0, (M - qs) * sizeof(double));
    memset(im + qs, 0, (M - qs) * sizeof(double));

    d3d_pow2_fft(p, re, im, 0);
    const double* Bre = p->B_re;
    const double* Bim = p->B_im;
    for (size_t k = 0; k < M; ++k) {
        const double pr = re[k] * Bre[k] - im[k] * Bim[k];
        const double pi = re[k] * Bim[k] + im[k] * Bre[k];
        re[k] = pr;
        im[k] = pi;
    }
    d3d_pow2_fft(p, re, im, 1);

    const double inv_M = p->inv_M;
    double* zr = s->zr;
    double* zi = s->zi;
    for (int k = 1; k <= n; ++k) {
        const double yr = re[k] * inv_M, yi = im[k] * inv_M;
        const double cr = p->ch_re[k], ci = p->ch_im[k];
        zr[k] = yr * cr - yi * ci;
        zi[k] = yr * ci + yi * cr;
    }
    for (int k = 1; k <= n; ++k) {
        const int mk = q - k; /* in [1, n] */
        const double zkr = zr[k], zki = zi[k];
        const double zmr = zr[mk], zmi = zi[mk];
        const double f0i = 0.5 * (zki - zmi);
        const double f1r = 0.5 * (zki + zmi);
        const double f1i = 0.5 * (zmr - zkr);
        const double xki = f0i + p->w2_re[k] * f1i + p->w2_im[k] * f1r;
        s->data[base + (size_t)(k - 1) * stride] = -xki;
    }
}

/*
 * One task = one slab of lines, with SLAB-LOCAL scratch (the H7 slab
 * contract at 3-D scale: 65536 per-line mallocs cost minutes; a fixed
 * slab count with per-slab scratch is the same determinism with
 * O(slabs) memory). Slab boundaries never change the per-line
 * arithmetic -> bit-identical across pool sizes and slab counts.
 */
static void d3d_slab_task(void* arg, size_t sid) {
    RCRE_D3DSlab* s = &((RCRE_D3DSlab*)arg)[sid];
    for (size_t l = s->l0; l < s->l1; ++l) d3d_line(s, l);
}

static int d3d_stage(double* data, size_t nx, size_t ny, size_t nz, int axis,
                     RCRE_ThreadPool* pool) {
    const int n = (axis == 0) ? (int)nx : (axis == 1) ? (int)ny : (int)nz;
    const size_t lines =
        (axis == 0) ? ny * nz : (axis == 1) ? nx * nz : nx * ny;
    RCRE_D3DFftPlan plan;
    if (d3d_plan_init(&plan, n) != 0) return -1;
    const size_t per = plan.M * sizeof(double);
    const size_t qper = (size_t)plan.q * sizeof(double);

    /* serial path: one scratch, plain loop (the oracle) */
    if (!pool) {
        double* re = (double*)malloc(per);
        double* im = (double*)malloc(per);
        double* zr = plan.is_pow2 ? NULL : (double*)malloc(qper);
        double* zi = plan.is_pow2 ? NULL : (double*)malloc(qper);
        if (!re || !im || (!plan.is_pow2 && (!zr || !zi))) {
            free(re);
            free(im);
            free(zr);
            free(zi);
            d3d_plan_free(&plan);
            return -1;
        }
        RCRE_D3DSlab s = {data, nx, ny, nz, axis, n,
                          (axis == 0) ? 1 : (axis == 1 ? nx * nz : nx), 0,
                          lines, &plan, re, im, zr, zi};
        for (size_t l = 0; l < lines; ++l) d3d_line(&s, l);
        free(re);
        free(im);
        free(zr);
        free(zi);
        d3d_plan_free(&plan);
        return 0;
    }

    /* parallel path: slab partition. Slab count: one slab per line
     * for small grids, otherwise 4x the core count (granularity
     * heuristic; the count never affects the result) */
    long nproc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nproc < 1) nproc = 1;
    size_t ns = (size_t)(4 * nproc);
    if (ns > lines) ns = lines;
    if (ns < 1) ns = 1;
    RCRE_D3DSlab* sl = (RCRE_D3DSlab*)calloc(ns, sizeof(RCRE_D3DSlab));
    if (!sl) {
        d3d_plan_free(&plan);
        return -1;
    }
    int rc = 0;
    const size_t base = lines / ns, rem = lines % ns;
    for (size_t i = 0; i < ns; ++i) {
        sl[i].data = data;
        sl[i].nx = nx;
        sl[i].ny = ny;
        sl[i].nz = nz;
        sl[i].axis = axis;
        sl[i].n = n;
        sl[i].stride = (axis == 0) ? 1 : (axis == 1 ? nx * nz : nx);
        sl[i].l0 = i * base + (i < rem ? i : rem);
        sl[i].l1 = sl[i].l0 + base + (i < rem ? 1 : 0);
        sl[i].plan = &plan;
        sl[i].re = (double*)malloc(per);
        sl[i].im = (double*)malloc(per);
        sl[i].zr = plan.is_pow2 ? NULL : (double*)malloc(qper);
        sl[i].zi = plan.is_pow2 ? NULL : (double*)malloc(qper);
        if (!sl[i].re || !sl[i].im ||
            (!plan.is_pow2 && (!sl[i].zr || !sl[i].zi)))
            rc = -1;
    }
    if (rc == 0) rcre_threadpool_parallel_for(pool, ns, d3d_slab_task, sl);
    for (size_t i = 0; i < ns; ++i) {
        free(sl[i].re);
        free(sl[i].im);
        free(sl[i].zr);
        free(sl[i].zi);
    }
    free(sl);
    d3d_plan_free(&plan);
    return rc;
}

/* ========================================================================= */
/* 3-D Poisson — spectral (DST) solver                                       */
/* ========================================================================= */

RCRE_NODISCARD int rcre_pde_poisson3d_fft_f64(size_t nx, size_t ny, size_t nz,
                                              const double* b, double* u,
                                              RCRE_ThreadPool* pool) {
    if (!b || !u || nx < 2 || ny < 2 || nz < 2) return -1;
    rcre_hal_init();
    const size_t n3 = nx * ny * nz;
    if (u != b) memcpy(u, b, n3 * sizeof(double));
    int rc = 0;
    /* forward: x, y, z (in-place on u; no extra n3 work buffer) */
    rc = d3d_stage(u, nx, ny, nz, 0, pool);
    if (rc == 0) rc = d3d_stage(u, nx, ny, nz, 1, pool);
    if (rc == 0) rc = d3d_stage(u, nx, ny, nz, 2, pool);
    if (rc == 0) {
        /* eigenvalue divide: lambda_{i,j,k} = lx[i] + ly[j] + lz[k]
         * (precomputed per-axis tables; one division per cell, fixed
         * order per element -> bit-identical across pool sizes) */
        double* lx = (double*)malloc((nx + 1) * sizeof(double));
        double* ly = (double*)malloc((ny + 1) * sizeof(double));
        double* lz = (double*)malloc((nz + 1) * sizeof(double));
        if (!lx || !ly || !lz) rc = -1;
        if (rc == 0) {
            for (size_t i = 1; i <= nx; ++i)
                lx[i] = 2.0 - 2.0 * cos(M_PI * (double)i / (double)(nx + 1));
            for (size_t j = 1; j <= ny; ++j)
                ly[j] = 2.0 - 2.0 * cos(M_PI * (double)j / (double)(ny + 1));
            for (size_t k = 1; k <= nz; ++k)
                lz[k] = 2.0 - 2.0 * cos(M_PI * (double)k / (double)(nz + 1));
            for (size_t j = 0; j < ny; ++j)
                for (size_t k = 0; k < nz; ++k)
                    for (size_t i = 0; i < nx; ++i) {
                        const double lam = lx[i + 1] + ly[j + 1] + lz[k + 1];
                        u[(j * nz + k) * nx + i] /= lam;
                    }
        }
        free(lx);
        free(ly);
        free(lz);
    }
    /* inverse: z, y, x (DST-I is self-inverse up to the per-axis
     * 2/(n+1) scale, applied once at the end) */
    if (rc == 0) rc = d3d_stage(u, nx, ny, nz, 2, pool);
    if (rc == 0) rc = d3d_stage(u, nx, ny, nz, 1, pool);
    if (rc == 0) rc = d3d_stage(u, nx, ny, nz, 0, pool);
    if (rc == 0) {
        /* the no-half writeback makes each stage 2x the DST, so the
         * six stages contribute 2^6 = 64x; divide the scale by 64 */
        const double scale = (1.0 / 64.0) * (2.0 / (double)(nx + 1))
                           * (2.0 / (double)(ny + 1))
                           * (2.0 / (double)(nz + 1));
        for (size_t c = 0; c < n3; ++c) u[c] *= scale;
    }
    return rc;
}
