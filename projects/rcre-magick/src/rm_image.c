/**
 * @file rm_image.c
 * @brief Core 64-byte-aligned RGBA F32 image allocation, tensor bridge & edge conversions.
 */

#include "rcre_magick.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

const char* rm_strerror(RM_Status st) {
    switch (st) {
    case RM_OK:              return "ok";
    case RM_ERR_ARG:         return "invalid argument";
    case RM_ERR_MEMORY:      return "out of memory";
    case RM_ERR_IO:          return "I/O error";
    case RM_ERR_FORMAT:      return "unrecognized or corrupt image format";
    case RM_ERR_UNSUPPORTED: return "unsupported operation or format";
    case RM_ERR_DELEGATE:    return "delegate codec library unavailable or failed";
    default:                 return "unknown error";
    }
}

static inline float clamp01f(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static bool valid_dims(uint32_t w, uint32_t h, uint32_t channels) {
    if (w == 0 || h == 0) return false;
    if (channels != 1 && channels != 3 && channels != 4) return false;
    size_t npx = (size_t)w * (size_t)h;
    if (h != 0 && npx / h != w) return false;
    if (npx > SIZE_MAX / (4 * sizeof(float))) return false;
    return true;
}

static float* alloc_aligned64(size_t bytes) {
    size_t alloc_bytes = ((bytes + 63U) / 64U) * 64U;
    if (alloc_bytes == 0) alloc_bytes = 64U;
#if defined(_WIN32)
    return (float*)_aligned_malloc(alloc_bytes, 64);
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__APPLE__)
    return (float*)aligned_alloc(64, alloc_bytes);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, alloc_bytes) != 0) return nullptr;
    return (float*)ptr;
#endif
}

RM_Status rm_image_create(RM_Image* out, uint32_t w, uint32_t h,
                          uint32_t channels, uint32_t bit_depth) {
    if (!out || !valid_dims(w, h, channels)) return RM_ERR_ARG;
    if (bit_depth != 8 && bit_depth != 16) bit_depth = 8;

    size_t bytes = (size_t)w * (size_t)h * 4U * sizeof(float);
    float* data = alloc_aligned64(bytes);
    if (!data) return RM_ERR_MEMORY;
    memset(data, 0, bytes);

    out->data         = data;
    out->w            = w;
    out->h            = h;
    out->channels     = channels;
    out->bit_depth    = bit_depth;
    out->colorspace   = (channels == 1) ? RM_CS_GRAY : RM_CS_SRGB;
    out->arena_backed = false;
    return RM_OK;
}

RM_Status rm_image_create_arena(RM_Image* out, uint32_t w, uint32_t h,
                                uint32_t channels, uint32_t bit_depth,
                                RCRE_Arena* arena) {
    if (!arena) return rm_image_create(out, w, h, channels, bit_depth);
    if (!out || !valid_dims(w, h, channels)) return RM_ERR_ARG;
    if (bit_depth != 8 && bit_depth != 16) bit_depth = 8;

    size_t bytes = (size_t)w * (size_t)h * 4U * sizeof(float);
    float* data = (float*)rcre_arena_alloc(arena, bytes, 64);
    if (!data) return RM_ERR_MEMORY;
    memset(data, 0, bytes);

    out->data         = data;
    out->w            = w;
    out->h            = h;
    out->channels     = channels;
    out->bit_depth    = bit_depth;
    out->colorspace   = (channels == 1) ? RM_CS_GRAY : RM_CS_SRGB;
    out->arena_backed = true;
    return RM_OK;
}

RM_Status rm_image_clone(const RM_Image* src, RM_Image* dst) {
    if (!src || !src->data || !dst) return RM_ERR_ARG;
    RM_Status st = rm_image_create(dst, src->w, src->h, src->channels, src->bit_depth);
    if (st != RM_OK) return st;
    dst->colorspace = src->colorspace;
    size_t bytes = (size_t)src->w * (size_t)src->h * 4U * sizeof(float);
    memcpy(dst->data, src->data, bytes);
    return RM_OK;
}

void rm_image_destroy(RM_Image* img) {
    if (!img) return;
    if (img->data && !img->arena_backed) {
#if defined(_WIN32)
        _aligned_free(img->data);
#else
        free(img->data);
#endif
    }
    memset(img, 0, sizeof(*img));
}

RCRE_Tensor rm_image_as_tensor(const RM_Image* img) {
    RCRE_Tensor t;
    memset(&t, 0, sizeof(t));
    if (!img || !img->data) return t;
    t.data     = img->data;
    t.dtype    = RCRE_DTYPE_F32;
    t.layout   = RCRE_LAYOUT_HWC;
    t.ndim     = 3;
    t.shape[0] = img->h;
    t.shape[1] = img->w;
    t.shape[2] = 4;
    t.strides[2] = 1;
    t.strides[1] = 4;
    t.strides[0] = (int64_t)img->w * 4;
    t.numel      = (size_t)img->h * (size_t)img->w * 4U;
    t.is_view    = true;
    return t;
}

RM_Status rm_image_from_u8(RM_Image* out, const uint8_t* src,
                           uint32_t w, uint32_t h, uint32_t src_ch) {
    if (!out || !src || (src_ch != 1 && src_ch != 2 && src_ch != 3 && src_ch != 4)) {
        return RM_ERR_ARG;
    }
    uint32_t logical_ch = (src_ch == 2) ? 4 : src_ch;
    RM_Status st = rm_image_create(out, w, h, logical_ch, 8);
    if (st != RM_OK) return st;
    if (src_ch == 1 || src_ch == 2) out->colorspace = RM_CS_GRAY;

    const size_t npx = (size_t)w * (size_t)h;
    const float inv255 = 1.0f / 255.0f;
    float* d = out->data;
    if (src_ch == 4) {
        for (size_t i = 0; i < npx; ++i) {
            d[i * 4 + 0] = (float)src[i * 4 + 0] * inv255;
            d[i * 4 + 1] = (float)src[i * 4 + 1] * inv255;
            d[i * 4 + 2] = (float)src[i * 4 + 2] * inv255;
            d[i * 4 + 3] = (float)src[i * 4 + 3] * inv255;
        }
    } else if (src_ch == 3) {
        for (size_t i = 0; i < npx; ++i) {
            d[i * 4 + 0] = (float)src[i * 3 + 0] * inv255;
            d[i * 4 + 1] = (float)src[i * 3 + 1] * inv255;
            d[i * 4 + 2] = (float)src[i * 3 + 2] * inv255;
            d[i * 4 + 3] = 1.0f;
        }
    } else if (src_ch == 2) {
        for (size_t i = 0; i < npx; ++i) {
            float g = (float)src[i * 2 + 0] * inv255;
            d[i * 4 + 0] = g;
            d[i * 4 + 1] = g;
            d[i * 4 + 2] = g;
            d[i * 4 + 3] = (float)src[i * 2 + 1] * inv255;
        }
    } else {
        for (size_t i = 0; i < npx; ++i) {
            float g = (float)src[i] * inv255;
            d[i * 4 + 0] = g;
            d[i * 4 + 1] = g;
            d[i * 4 + 2] = g;
            d[i * 4 + 3] = 1.0f;
        }
    }
    return RM_OK;
}

RM_Status rm_image_to_u8(const RM_Image* src, uint8_t* dst, uint32_t dst_ch) {
    if (!src || !src->data || !dst || (dst_ch != 1 && dst_ch != 3 && dst_ch != 4)) {
        return RM_ERR_ARG;
    }
    const size_t npx = (size_t)src->w * (size_t)src->h;
    const float* s = src->data;
    if (dst_ch == 4) {
        for (size_t i = 0; i < npx; ++i) {
            dst[i * 4 + 0] = (uint8_t)floorf(clamp01f(s[i * 4 + 0]) * 255.0f + 0.5f);
            dst[i * 4 + 1] = (uint8_t)floorf(clamp01f(s[i * 4 + 1]) * 255.0f + 0.5f);
            dst[i * 4 + 2] = (uint8_t)floorf(clamp01f(s[i * 4 + 2]) * 255.0f + 0.5f);
            dst[i * 4 + 3] = (uint8_t)floorf(clamp01f(s[i * 4 + 3]) * 255.0f + 0.5f);
        }
    } else if (dst_ch == 3) {
        for (size_t i = 0; i < npx; ++i) {
            dst[i * 3 + 0] = (uint8_t)floorf(clamp01f(s[i * 4 + 0]) * 255.0f + 0.5f);
            dst[i * 3 + 1] = (uint8_t)floorf(clamp01f(s[i * 4 + 1]) * 255.0f + 0.5f);
            dst[i * 3 + 2] = (uint8_t)floorf(clamp01f(s[i * 4 + 2]) * 255.0f + 0.5f);
        }
    } else {
        for (size_t i = 0; i < npx; ++i) {
            float g = (src->colorspace == RM_CS_GRAY)
                ? s[i * 4 + 0]
                : (0.2126f * s[i * 4 + 0] + 0.7152f * s[i * 4 + 1] + 0.0722f * s[i * 4 + 2]);
            dst[i] = (uint8_t)floorf(clamp01f(g) * 255.0f + 0.5f);
        }
    }
    return RM_OK;
}

RM_Status rm_image_from_u16(RM_Image* out, const uint16_t* src,
                            uint32_t w, uint32_t h, uint32_t src_ch) {
    if (!out || !src || (src_ch != 1 && src_ch != 2 && src_ch != 3 && src_ch != 4)) {
        return RM_ERR_ARG;
    }
    uint32_t logical_ch = (src_ch == 2) ? 4 : src_ch;
    RM_Status st = rm_image_create(out, w, h, logical_ch, 16);
    if (st != RM_OK) return st;
    if (src_ch == 1 || src_ch == 2) out->colorspace = RM_CS_GRAY;

    const size_t npx = (size_t)w * (size_t)h;
    const float inv65535 = 1.0f / 65535.0f;
    float* d = out->data;
    if (src_ch == 4) {
        for (size_t i = 0; i < npx; ++i) {
            d[i * 4 + 0] = (float)src[i * 4 + 0] * inv65535;
            d[i * 4 + 1] = (float)src[i * 4 + 1] * inv65535;
            d[i * 4 + 2] = (float)src[i * 4 + 2] * inv65535;
            d[i * 4 + 3] = (float)src[i * 4 + 3] * inv65535;
        }
    } else if (src_ch == 3) {
        for (size_t i = 0; i < npx; ++i) {
            d[i * 4 + 0] = (float)src[i * 3 + 0] * inv65535;
            d[i * 4 + 1] = (float)src[i * 3 + 1] * inv65535;
            d[i * 4 + 2] = (float)src[i * 3 + 2] * inv65535;
            d[i * 4 + 3] = 1.0f;
        }
    } else if (src_ch == 2) {
        for (size_t i = 0; i < npx; ++i) {
            float g = (float)src[i * 2 + 0] * inv65535;
            d[i * 4 + 0] = g;
            d[i * 4 + 1] = g;
            d[i * 4 + 2] = g;
            d[i * 4 + 3] = (float)src[i * 2 + 1] * inv65535;
        }
    } else {
        for (size_t i = 0; i < npx; ++i) {
            float g = (float)src[i] * inv65535;
            d[i * 4 + 0] = g;
            d[i * 4 + 1] = g;
            d[i * 4 + 2] = g;
            d[i * 4 + 3] = 1.0f;
        }
    }
    return RM_OK;
}

RM_Status rm_image_to_u16(const RM_Image* src, uint16_t* dst, uint32_t dst_ch) {
    if (!src || !src->data || !dst || (dst_ch != 1 && dst_ch != 3 && dst_ch != 4)) {
        return RM_ERR_ARG;
    }
    const size_t npx = (size_t)src->w * (size_t)src->h;
    const float* s = src->data;
    if (dst_ch == 4) {
        for (size_t i = 0; i < npx; ++i) {
            dst[i * 4 + 0] = (uint16_t)floorf(clamp01f(s[i * 4 + 0]) * 65535.0f + 0.5f);
            dst[i * 4 + 1] = (uint16_t)floorf(clamp01f(s[i * 4 + 1]) * 65535.0f + 0.5f);
            dst[i * 4 + 2] = (uint16_t)floorf(clamp01f(s[i * 4 + 2]) * 65535.0f + 0.5f);
            dst[i * 4 + 3] = (uint16_t)floorf(clamp01f(s[i * 4 + 3]) * 65535.0f + 0.5f);
        }
    } else if (dst_ch == 3) {
        for (size_t i = 0; i < npx; ++i) {
            dst[i * 3 + 0] = (uint16_t)floorf(clamp01f(s[i * 4 + 0]) * 65535.0f + 0.5f);
            dst[i * 3 + 1] = (uint16_t)floorf(clamp01f(s[i * 4 + 1]) * 65535.0f + 0.5f);
            dst[i * 3 + 2] = (uint16_t)floorf(clamp01f(s[i * 4 + 2]) * 65535.0f + 0.5f);
        }
    } else {
        for (size_t i = 0; i < npx; ++i) {
            float g = (src->colorspace == RM_CS_GRAY)
                ? s[i * 4 + 0]
                : (0.2126f * s[i * 4 + 0] + 0.7152f * s[i * 4 + 1] + 0.0722f * s[i * 4 + 2]);
            dst[i] = (uint16_t)floorf(clamp01f(g) * 65535.0f + 0.5f);
        }
    }
    return RM_OK;
}

static inline float srgb_to_lin_scalar(float c) {
    c = clamp01f(c);
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

static inline float lin_to_srgb_scalar(float c) {
    c = clamp01f(c);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

typedef struct {
    float*   data;
    uint32_t w;
    bool     to_linear;
} TransferCtx;

static void transfer_task(void* arg, size_t task_id) {
    TransferCtx* ctx = (TransferCtx*)arg;
    float* row = ctx->data + task_id * (size_t)ctx->w * 4U;
    if (ctx->to_linear) {
        for (uint32_t x = 0; x < ctx->w; ++x) {
            row[x * 4 + 0] = srgb_to_lin_scalar(row[x * 4 + 0]);
            row[x * 4 + 1] = srgb_to_lin_scalar(row[x * 4 + 1]);
            row[x * 4 + 2] = srgb_to_lin_scalar(row[x * 4 + 2]);
        }
    } else {
        for (uint32_t x = 0; x < ctx->w; ++x) {
            row[x * 4 + 0] = lin_to_srgb_scalar(row[x * 4 + 0]);
            row[x * 4 + 1] = lin_to_srgb_scalar(row[x * 4 + 1]);
            row[x * 4 + 2] = lin_to_srgb_scalar(row[x * 4 + 2]);
        }
    }
}

void rm_image_to_linear(RM_Image* img, RCRE_ThreadPool* pool) {
    if (!img || !img->data || img->colorspace == RM_CS_LINEAR) return;
    TransferCtx ctx = { .data = img->data, .w = img->w, .to_linear = true };
    rm_parallel_for(pool, img->h, transfer_task, &ctx);
    img->colorspace = RM_CS_LINEAR;
}

void rm_image_to_srgb(RM_Image* img, RCRE_ThreadPool* pool) {
    if (!img || !img->data || img->colorspace == RM_CS_SRGB) return;
    TransferCtx ctx = { .data = img->data, .w = img->w, .to_linear = false };
    rm_parallel_for(pool, img->h, transfer_task, &ctx);
    img->colorspace = RM_CS_SRGB;
}

void rm_parallel_for(RCRE_ThreadPool* pool, size_t count, rcre_task_fn fn, void* arg) {
    if (!fn || count == 0) return;
#ifdef __EMSCRIPTEN__
    (void)pool;
    for (size_t i = 0; i < count; ++i) fn(arg, i);
#else
    if (!pool || count < 2) {
        for (size_t i = 0; i < count; ++i) fn(arg, i);
    } else {
        rcre_threadpool_parallel_for(pool, count, fn, arg);
    }
#endif
}
