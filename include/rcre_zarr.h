/**
 * @file rcre_zarr.h
 * @brief RCRE Out-of-Core Chunked Arrays (Zarr v3) & IEEE 754 Binary16 Helpers
 *
 * Public FFI-clean header (C99 / C11 / C23 / C++17 compatible).
 * Part of Recep's Code Run Everywhere (RCRE).
 */

#ifndef RCRE_ZARR_H
#define RCRE_ZARR_H

#include "rcre_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------- Zarr v3 chunked arrays (H5, 2.2.0) ------------------- */

/**
 * @file section Out-of-Core Chunked Arrays (H5, 2.2.0)
 * @brief Zarr v3 chunked ND arrays on the POSIX file store, zero-dependency
 *        core (identity "bytes" codec always available; the "zstd" codec is
 *        an opt-in translation unit, src/core/zarr_zstd.c, built when
 *        RCRE_WITH_ZSTD is defined and libzstd is present — the D1 bridge /
 *        extras pattern, infrastructure-immune).
 *
 * Format conformance: layout-identical to zarr-python 3.x (verified by
 * `make conformance-zarr`, which round-trips 12 fixed arrays bit-identically
 * in both directions and skips cleanly without a zarr venv). Store layout:
 *   <root>/<name>/zarr.json          (array metadata, v3)
 *   <root>/<name>/c/<i>/<j>/...      (chunk files, no extension, keys joined
 *                                     with "/" per the v3 default encoding)
 *   <root>/zarr.json                 (optional group root)
 * A missing chunk file reads as the fill value (v3 semantics).
 *
 * Threading: array-level and chunk-iteration operations take an optional
 * RCRE_ThreadPool (NULL = serial). The slab partition over the chunk grid
 * depends only on the chunk count and the pool size; per-chunk work writes
 * to disjoint buffer regions, so pooled runs are bit-identical to serial
 * and to each other (the library-wide slab determinism contract).
 */

typedef enum {
    RCRE_ZARR_F64  = 0,  /* float64  */
    RCRE_ZARR_F32  = 1,  /* float32  */
    RCRE_ZARR_F16  = 2,  /* float16  */
    RCRE_ZARR_I64  = 3,  /* int64    */
    RCRE_ZARR_I32  = 4,  /* int32    */
    RCRE_ZARR_I16  = 5,  /* int16    */
    RCRE_ZARR_I8   = 6,  /* int8     */
    RCRE_ZARR_U64  = 7,  /* uint64   */
    RCRE_ZARR_U32  = 8,  /* uint32   */
    RCRE_ZARR_U16  = 9,  /* uint16   */
    RCRE_ZARR_U8   = 10, /* uint8    */
    RCRE_ZARR_BOOL = 11  /* bool (1 byte, 0/1) */
} RCRE_ZarrDType;

/** Creation options for rcre_zarr_create. */
typedef struct {
    size_t         ndim;
    const size_t*  shape;        /* logical shape (required, ndim values)   */
    const size_t*  chunk_shape;  /* chunk grid (required, ndim values)      */
    RCRE_ZarrDType dtype;
    double         fill_f64;     /* fill value for float dtypes (NaN/inf ok)*/
    int64_t        fill_int;     /* fill value for integer dtypes           */
    uint8_t        fill_bool;    /* fill value for bool                     */
    int            zstd_level;   /* 0 = identity codec; 1..22 = zstd (needs
                                     the zstd codec TU, see above)          */
} RCRE_ZarrCreate;

/** Opaque handle: a Zarr v3 array on a POSIX file store. */
typedef struct RCRE_ZarrArray RCRE_ZarrArray;

/** @brief Creates the group-root zarr.json ("node_type": "group") so the
 *  root directory is a valid v3 store for zarr.open(). Returns RCRE_OK. */
RCRE_API RCRE_NODISCARD int rcre_zarr_create_group_root(const char* root_dir);

/**
 * @brief Creates a new Zarr v3 array under <root_dir>/<name> (writes
 *        zarr.json; no chunk files until the first write_chunk).
 * @return handle on success, NULL on error.
 */
RCRE_API RCRE_NODISCARD RCRE_ZarrArray* rcre_zarr_create(const char* root_dir,
                                                const char* name,
                                                const RCRE_ZarrCreate* opt);

/** @brief Opens an existing array read/write (metadata must parse; codecs
 *  must be available in this build). Returns NULL on error. */
RCRE_API RCRE_NODISCARD RCRE_ZarrArray* rcre_zarr_open(const char* root_dir,
                                              const char* name);
RCRE_API void rcre_zarr_close(RCRE_ZarrArray* arr);

/* ---- metadata accessors -------------------------------------------------- */
RCRE_API int            rcre_zarr_ndim(const RCRE_ZarrArray* arr);
RCRE_API RCRE_NODISCARD int rcre_zarr_shape(const RCRE_ZarrArray* arr, size_t* out);
RCRE_API RCRE_NODISCARD int rcre_zarr_chunk_shape(const RCRE_ZarrArray* arr, size_t* out);
RCRE_API RCRE_ZarrDType rcre_zarr_dtype(const RCRE_ZarrArray* arr);
RCRE_API size_t         rcre_zarr_itemsize(const RCRE_ZarrArray* arr);
/** Per-dimension chunk counts (ceil(shape_d / chunk_d)). */
RCRE_API RCRE_NODISCARD int rcre_zarr_nchunks(const RCRE_ZarrArray* arr, size_t* out);
/** Full fill value, interpreted per dtype (out pointer may be any of the
 *  1/2/4/8-byte scalar types matching the dtype). */
RCRE_API RCRE_NODISCARD int rcre_zarr_fill_value(const RCRE_ZarrArray* arr, void* out);
/** 1 if the named codec ("bytes"/"zstd") is available in this build. */
RCRE_API RCRE_NODISCARD int rcre_zarr_codec_available(const char* name);

/**
 * @brief Registers (or re-registers) a codec in the pipeline table.
 *  encode receives the recorded level for level-aware codecs (zstd) and 0
 *  otherwise. Used by the opt-in zstd TU; user codecs may use it too.
 */
RCRE_API RCRE_NODISCARD int rcre_zarr_register_codec(
    const char* name,
    int (*decode)(const uint8_t*, size_t, uint8_t*, size_t),
    int (*encode)(const uint8_t*, size_t, int, uint8_t**, size_t*));

/**
 * @brief Ensures the opt-in zstd codec (src/core/zarr_zstd.c) is
 *  registered. No-op in builds without the zstd TU (the codec is then
 *  reported unavailable by rcre_zarr_codec_available). Called
 *  automatically by rcre_zarr_open/rcre_zarr_create.
 */
RCRE_API void rcre_zarr_zstd_ensure_registered(void);
/**
 * @brief Internal: installs the zstd ensure implementation (the opt-in
 *  TU calls this from a C constructor). User code should not call it;
 *  it exists so the public ensure function stays a single definition in
 *  chunked.c regardless of link order (link-order-immune registration).
 */
RCRE_API void rcre_zarr_zstd_set_ensure_hook(void (*fn)(void));

/* ---- chunk I/O (raw chunk buffers, native-endian dtype bytes) ------------ */
/** Reads chunk cidx into out (full chunk, edge included). A missing chunk
 *  file returns the fill value for the whole chunk (v3 semantics). */
RCRE_API RCRE_NODISCARD int rcre_zarr_read_chunk(const RCRE_ZarrArray* arr,
                                        const size_t* cidx, void* out);
/** Writes the full chunk (edge included) to cidx. The file is written
 *  atomically (temp + rename). */
RCRE_API RCRE_NODISCARD int rcre_zarr_write_chunk(const RCRE_ZarrArray* arr,
                                         const size_t* cidx, const void* in);
/** 1 if the chunk file exists, 0 if not, -1 on error. */
RCRE_API RCRE_NODISCARD int rcre_zarr_chunk_exists(const RCRE_ZarrArray* arr,
                                          const size_t* cidx);

/* ---- array I/O (row-major whole array; slab-parallel) --------------------- */
/** Reads the full logical array (fill semantics for missing chunks). */
RCRE_API RCRE_NODISCARD int rcre_zarr_read_array(const RCRE_ZarrArray* arr, void* out,
                                        RCRE_ThreadPool* pool);
/** Writes the full logical array (read-modify-write on edge chunks). */
RCRE_API RCRE_NODISCARD int rcre_zarr_write_array(const RCRE_ZarrArray* arr,
                                         const void* in, RCRE_ThreadPool* pool);

/**
 * @brief Writes a dense sub-block: logical indices lo..hi (per dim, hi
 *        exclusive).
 * @param in        Points at the START of the source array (element 0,0,...),
 *                  not at the block: the block is located inside it via
 *                  lo/hi. `in` + lo must be valid, i.e. the caller passes a
 *                  full-array-shaped buffer (or at least one covering lo..hi).
 * @param in_stride0 First-dimension stride of `in` in ELEMENTS; 0 = tight
 *                  (the block's last-dim extent). Higher dims are always
 *                  tight over the block extents.
 * @note Read-modify-write semantics on touched edge chunks. Out-of-core
 *        users typically load one tile of `in`, write_block it, free it.
 */
RCRE_API RCRE_NODISCARD int rcre_zarr_write_block(const RCRE_ZarrArray* arr,
                                         const size_t* lo, const size_t* hi,
                                         const void* in, size_t in_stride0,
                                         RCRE_ThreadPool* pool);

/**
 * @brief Invokes fn(cidx, chunk_buf, user) once per chunk with the decoded
 *  chunk (fill semantics for missing chunks). With a pool, chunks are
 *  processed in slab order but callback invocations may interleave — fn must
 *  be idempotent and must not accumulate a cross-chunk order-dependent
 *  reduction (use rcre_zarr_reduce_sum for that). Returns the first
 *  non-zero fn result (stops the dispatch) or RCRE_OK. */
typedef int (*RCRE_ZarrChunkFn)(const size_t* cidx, void* chunk_buf, void* user);
RCRE_API RCRE_NODISCARD int rcre_zarr_for_each_chunk(const RCRE_ZarrArray* arr,
                                            RCRE_ZarrChunkFn fn, void* user,
                                            RCRE_ThreadPool* pool);

/**
 * @brief Slab-parallel total sum of all logical values.
 *  Each slab sums Neumaier-compensatedly (F64/F32) or exactly (integer /
 *  bool), partials combine in fixed slab order — bit-identical across pool
 *  sizes and machines (the H0 slab-reduction contract). out is 1, 2, 4, or
 *  8 bytes per dtype class (float dtypes -> double, int -> int64, bool ->
 *  int64 count). */
RCRE_API RCRE_NODISCARD int rcre_zarr_reduce_sum(const RCRE_ZarrArray* arr, void* out,
                                        RCRE_ThreadPool* pool);

/* ---- IEEE 754 binary16 (shared with the Zarr float16 path) --------------- */

/**
 * @brief Decode a binary16 bit pattern to double (exact).
 */
RCRE_API RCRE_NODISCARD double rcre_f16_to_f64(uint16_t bits);
/**
 * @brief Encode a double to binary16 bits (correctly rounded, RN;
 *        overflow -> inf, matching numpy astype(np.float16)).
 */
RCRE_API RCRE_NODISCARD uint16_t rcre_f16_from_f64(double v);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_ZARR_H */
