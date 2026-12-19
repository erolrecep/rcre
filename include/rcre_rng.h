/**
 * @file rcre_rng.h
 * @brief RCRE Reproducible Random & Quasi-Random Streams (PCG64, SplitMix64, Sobol', Halton, Philox)
 *
 * Public FFI-clean header (C99 / C11 / C23 / C++17 compatible).
 * Part of Recep's Code Run Everywhere (RCRE).
 */

#ifndef RCRE_RNG_H
#define RCRE_RNG_H

#include "rcre_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* H1 (2.2.0) — Reproducible Random & Quasi-Random Streams                  */
/* =========================================================================
 *
 * Design (docs/hpc.md):
 *  - PCG64 is the counter-based workhorse: 128-bit LCG state, stream is a
 *    pure function of its seed; bit-exact conformance with numpy PCG64
 *    (the MIT-licensed reference) is checked in tests/rng_fixtures/.
 *  - Substreams follow the slab determinism contract: worker i derives
 *    its stream from (base, i), so pooled runs are bit-identical across
 *    pool sizes and machines.
 *  - Sobol' (d = 1..20, new Joe-Kuo direction numbers) and Halton
 *    (bases 2,3,5) are the quasi-Monte Carlo paths; both are stateless
 *    random-access (point n is a pure function of n), which is what
 *    out-of-core and slab-parallel code needs.
 */

/* PCG64 state (128-bit state + 128-bit odd increment). */
typedef struct RCRE_RNG {
    uint64_t s_hi, s_lo;   /* 128-bit LCG state: hi << 64 | lo */
    uint64_t i_hi, i_lo;   /* 128-bit increment (odd): hi << 64 | lo */
} RCRE_RNG;

/**
 * @brief Seed from four 64-bit parts — numpy-compatible.
 *
 * With s0..s3 = SeedSequence(seed).generate_state(4), this produces the
 * exact state/inc of np.random.PCG64(seed); the raw stream is bit-identical
 * to random_raw. See tests/rng_fixtures/ for the checked-in oracle.
 */
RCRE_API void rcre_rng_pcg_init_parts(RCRE_RNG* r,
                             uint64_t s0, uint64_t s1,
                             uint64_t s2, uint64_t s3);

/** @brief Seed from a single 64-bit seed (RCRE-native derivation, splitmix64). */
RCRE_API void rcre_rng_pcg_init(RCRE_RNG* r, uint64_t seed);

/** @brief Next raw 64-bit output (step + XSL-RR output). */
RCRE_API uint64_t rcre_rng_pcg_next_u64(RCRE_RNG* r);
/** @brief Next 32 bits (top word of a raw draw). */
RCRE_API uint32_t rcre_rng_pcg_next_u32(RCRE_RNG* r);
/** @brief Next uniform double in [0,1): (u >> 11) * 2^-53 (numpy mapping). */
RCRE_API double rcre_rng_pcg_next_f64(RCRE_RNG* r);
/** @brief Next uniform float in [0,1): top 24 bits. */
RCRE_API float rcre_rng_pcg_next_f32(RCRE_RNG* r);

/**
 * @brief Deterministic substream for worker `id` of base RNG.
 *
 * Slab determinism contract: the substream depends only on (base,
 * id) — never on pool size or core count — so pooled results are
 * bit-identical across machines. Distinct ids give statistically
 * independent streams (chi-square gated in tests).
 */
RCRE_API void rcre_rng_pcg_substream(const RCRE_RNG* base, uint64_t id, RCRE_RNG* out);

/** @brief Fast-forward the state by n steps (O(popcount(n)) via the jump table). */
RCRE_API void rcre_rng_pcg_skip(RCRE_RNG* r, uint64_t n);

/* Quasi-random (low-discrepancy) state — point counters for the
 * stateless-at API; stateless code should call *_at directly. */
typedef struct RCRE_QRNG {
    uint64_t n;   /* number of points already emitted (0-based next index) */
    int      d;   /* active dimension count (clamped per sequence) */
} RCRE_QRNG;

#define RCRE_QRNG_SOBOL_DIM  20   /* shipped Joe-Kuo direction numbers */
#define RCRE_QRNG_HALTON_DIM 3    /* bases 2, 3, 5 */

/** @brief Sobol' point x_n (n >= 0, x_0 = 0), d components, bit-exact
 *  scipy 1.18.1 qmc.Sobol(scramble=False) for n < 2^20 (shipped depth). */
RCRE_API void rcre_qrng_sobol_at(uint64_t n, int d, double* out);
/** @brief Stateful iteration: init, then point() advances n. */
RCRE_API void rcre_qrng_sobol_init(RCRE_QRNG* q, int d);
RCRE_API void rcre_qrng_sobol_point(RCRE_QRNG* q, double* out);

/** @brief Halton point (n is 0-based; point n+1), k components. */
RCRE_API void rcre_qrng_halton_at(uint64_t n, int k, double* out);
RCRE_API void rcre_qrng_halton_init(RCRE_QRNG* q, int k);
RCRE_API void rcre_qrng_halton_point(RCRE_QRNG* q, double* out);

/* ---- Philox-4x32-10 (H6, 2.3.0) — the GPU-portable counter RNG ----------- */

/**
 * @brief One-shot Philox-4x32-10: four 32-bit words, a PURE function of
 *        (counter, key). Bit-compatible with NVIDIA curand
 *        curand_Philox4x32_10(c, k) (CUDA 13.3 reference, verified on
 *        dlbox: RTX 5060 Ti, sm_120).
 *
 * Mapping used by RCRE: the 64-bit counter is (c.x = low32, c.y = high32,
 * c.z = c.w = 0); the 64-bit key is (k.x = low32, k.y = high32).
 *
 * Why this exists: counter-based generation with a per-element counter
 * (word j comes from counter j/4, word j%4) is reproducible BY
 * CONSTRUCTION on any parallel machine — a GPU fill kernel and the CPU
 * reference produce bit-identical streams at the same counters, with no
 * shared state, no RNG carry between blocks, and zero synchronization.
 * This is the documented H6 determinism bar for GPU RNG.
 */
RCRE_API void rcre_rng_philox4x32(uint64_t counter, uint64_t key,
                         uint32_t out[4]);

/**
 * @brief Fill n uint32 words: word j = philox4x32(counter0 + j/4, key)[j%4].
 *        Stateless and deterministic; `out` must hold n words.
 */
RCRE_API RCRE_NODISCARD int rcre_rng_philox4x32_fill(uint32_t* out, size_t n,
                                            uint64_t counter0, uint64_t key);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_RNG_H */
