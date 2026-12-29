/**
 * @file safetensors_loader.h
 * @brief Multi-Shard Zero-Copy SafeTensors Loader + Direct-NVMe Engram Streamer
 *        for RCRE Qwen4-35B-A3B Inference Engine (Pure ISO C23).
 */

#ifndef RCRE_INFER_SAFETENSORS_H
#define RCRE_INFER_SAFETENSORS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ST_DTYPE_F32  = 0,
    ST_DTYPE_F16  = 1,
    ST_DTYPE_BF16 = 2,
    ST_DTYPE_U32  = 3,
    ST_DTYPE_I64  = 4,
    ST_DTYPE_U8   = 5,
    ST_DTYPE_UNKNOWN = 99
} ST_DType;

typedef struct {
    char*    name;
    uint32_t shard_idx;
    ST_DType dtype;
    uint32_t n_dims;
    uint64_t shape[4];
    uint64_t file_offset; /* Absolute byte offset from start of shard file */
    uint64_t nbytes;
} ST_TensorInfo;

typedef struct {
    char*    path;
    int      fd_mmap;
    int      fd_nocache;  /* Opened with F_NOCACHE for zero-RAM NVMe Engram reads */
    uint8_t* mmap_base;
    size_t   file_size;
} ST_Shard;

typedef struct {
    ST_Shard*      shards;
    size_t         n_shards;
    ST_TensorInfo* tensors;
    size_t         n_tensors;
    size_t         cap_tensors;
    /* Open-addressing hash table: slot -> index+1 (0 = empty) */
    uint32_t*      hash_slots;
    size_t         hash_cap;
} ST_Model;

/** Resolved group-64 affine quantized linear/embedding weight triplet. */
typedef struct {
    const ST_TensorInfo* weight; /* U32 packed nibbles/bytes */
    const ST_TensorInfo* scales; /* BF16 scales per group_size */
    const ST_TensorInfo* biases; /* BF16 biases per group_size */
    uint32_t             bits;       /* 4 or 8 */
    uint32_t             group_size; /* 64 */
    uint32_t             out_dim;    /* rows (or experts * rows for 3D) */
    uint32_t             in_dim;     /* cols */
    uint32_t             n_experts;  /* 1 for 2D, 256 for 3D switch_mlp */
} ST_QWeight;

/** Direct-NVMe / mmap 128-shard Engram (PLE) N-gram table handle. */
typedef struct {
    const ST_Model*      model;
    bool                 use_nvme_nocache; /* true = pread(F_NOCACHE) zero-RAM; false = mmap */
    int64_t              multipliers[3];
    int64_t              head_offsets[16];
    int64_t              head_vocab_sizes[16];
    int64_t              eos_token_id;
    size_t               n_shards;         /* 128 */
    uint64_t             shard_offsets[129];
    ST_QWeight           shards[128];
    /* Rolling 2-token context history across decode steps */
    int64_t              prev_tokens[2];
    /* Telemetry */
    uint64_t             total_rows_read;
    uint64_t             total_bytes_read;
    double               total_read_ms;
} ST_EngramTable;

int  st_model_open_dir(const char* model_dir, ST_Model* out_model);
void st_model_close(ST_Model* model);

const ST_TensorInfo* st_find(const ST_Model* model, const char* name);
const void*          st_data_ptr(const ST_Model* model, const ST_TensorInfo* ti);

/** Resolves `<prefix>.weight`, `<prefix>.scales`, `<prefix>.biases` and infers bits/group_size. */
bool st_resolve_qweight(const ST_Model* model, const char* prefix, ST_QWeight* out_qw);

/** Copies a BF16/F16/F32 tensor to newly malloc'd float32 array. */
float* st_load_f32(const ST_Model* model, const char* name, size_t* out_numel);

/** Copies an I64 tensor to newly malloc'd int64_t array. */
int64_t* st_load_i64(const ST_Model* model, const char* name, size_t* out_numel);

/** Dequantizes a single row of a 2D group-64 affine quantized tensor (e.g. embed_tokens). */
void st_dequant_row_f32(const ST_Model* model, const ST_QWeight* qw, uint64_t row, float* dst);

/* --- Direct-NVMe / mmap Engram (PLE) N-gram Table --- */
int  st_engram_init(const ST_Model* model, bool use_nvme_nocache, ST_EngramTable* out_tbl);
void st_engram_reset(ST_EngramTable* tbl);

/**
 * Looks up and dequantizes the 2048-dim PLE Engram embedding for each token in `token_ids[0..seq_len-1]`.
 * Updates rolling 2-token context inside `tbl`.
 * `out_emb` must hold `seq_len * 2048` floats.
 */
int st_engram_lookup(ST_EngramTable* tbl, const int32_t* token_ids, size_t seq_len, float* out_emb);

#ifdef __cplusplus
}
#endif

#endif /* RCRE_INFER_SAFETENSORS_H */
