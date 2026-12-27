/**
 * @file onnx_subset.c
 * @brief Zero-Dependency ONNX Protobuf Parser & Graph Inference Engine (ISO C23)
 *
 * Supports MLP, CNN, and full U-Net / segmentation / restoration graphs:
 *   Conv, ConvTranspose, MaxPool, AveragePool, GlobalAveragePool,
 *   Resize (nearest/linear, half_pixel/align_corners/asymmetric), Upsample,
 *   Concat, GroupNormalization (opset-18 [G] & opset-21/PyTorch [C]),
 *   BatchNormalization, InstanceNormalization, Relu, LeakyRelu, Sigmoid, Silu,
 *   Tanh, Clip, Add, Sub, Mul, Div, Softmax, Gemm, MatMul, Slice, Pad,
 *   Constant, Identity, Cast.
 */

#include "rcre_codec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

typedef struct {
    const uint8_t* p;
    size_t         len;
    size_t         pos;
} RCRE_PBCursor;

static float onnx_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1U;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1FU;
    uint32_t mant = (uint32_t)(h & 0x3FFU);
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFU;
            f = (sign << 31) | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000U | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static bool onnx_read_varint(RCRE_PBCursor* c, uint64_t* out) {
    uint64_t v = 0;
    int shift = 0;
    while (c->pos < c->len && shift < 64) {
        uint8_t b = c->p[c->pos++];
        v |= ((uint64_t)(b & 0x7FU) << shift);
        if ((b & 0x80U) == 0) {
            *out = v;
            return true;
        }
        shift += 7;
    }
    return false;
}

static bool onnx_skip_field(RCRE_PBCursor* c, uint32_t wire_type) {
    uint64_t v = 0;
    switch (wire_type) {
        case 0: return onnx_read_varint(c, &v);
        case 1: if (c->len - c->pos < 8) return false; c->pos += 8; return true;
        case 2:
            if (!onnx_read_varint(c, &v) || v > (uint64_t)(c->len - c->pos)) return false;
            c->pos += (size_t)v;
            return true;
        case 5: if (c->len - c->pos < 4) return false; c->pos += 4; return true;
        default: return false;
    }
}

static bool onnx_op_eq(const char* s, size_t len, const char* lit) {
    size_t l = strlen(lit);
    return (len == l && memcmp(s, lit, l) == 0);
}

static RCRE_ONNXOpType onnx_parse_op(const char* s, size_t len) {
    if (onnx_op_eq(s, len, "Relu"))                   return RCRE_ONNX_OP_RELU;
    if (onnx_op_eq(s, len, "Gemm"))                   return RCRE_ONNX_OP_GEMM;
    if (onnx_op_eq(s, len, "MatMul"))                 return RCRE_ONNX_OP_MATMUL;
    if (onnx_op_eq(s, len, "Add"))                    return RCRE_ONNX_OP_ADD;
    if (onnx_op_eq(s, len, "Sub"))                    return RCRE_ONNX_OP_SUB;
    if (onnx_op_eq(s, len, "Mul"))                    return RCRE_ONNX_OP_MUL;
    if (onnx_op_eq(s, len, "Div"))                    return RCRE_ONNX_OP_DIV;
    if (onnx_op_eq(s, len, "Softmax"))                return RCRE_ONNX_OP_SOFTMAX;
    if (onnx_op_eq(s, len, "Conv"))                   return RCRE_ONNX_OP_CONV;
    if (onnx_op_eq(s, len, "ConvTranspose"))          return RCRE_ONNX_OP_CONV_TRANSPOSE;
    if (onnx_op_eq(s, len, "MaxPool"))                return RCRE_ONNX_OP_MAXPOOL;
    if (onnx_op_eq(s, len, "AveragePool"))            return RCRE_ONNX_OP_AVGPOOL;
    if (onnx_op_eq(s, len, "GlobalAveragePool"))      return RCRE_ONNX_OP_GLOBAL_AVG_POOL;
    if (onnx_op_eq(s, len, "Resize"))                 return RCRE_ONNX_OP_RESIZE;
    if (onnx_op_eq(s, len, "Upsample"))               return RCRE_ONNX_OP_RESIZE;
    if (onnx_op_eq(s, len, "Concat"))                 return RCRE_ONNX_OP_CONCAT;
    if (onnx_op_eq(s, len, "GroupNormalization"))     return RCRE_ONNX_OP_GROUP_NORM;
    if (onnx_op_eq(s, len, "BatchNormalization"))     return RCRE_ONNX_OP_BATCH_NORM;
    if (onnx_op_eq(s, len, "InstanceNormalization"))  return RCRE_ONNX_OP_INSTANCE_NORM;
    if (onnx_op_eq(s, len, "Sigmoid"))                return RCRE_ONNX_OP_SIGMOID;
    if (onnx_op_eq(s, len, "LeakyRelu"))              return RCRE_ONNX_OP_LEAKY_RELU;
    if (onnx_op_eq(s, len, "Silu"))                   return RCRE_ONNX_OP_SILU;
    if (onnx_op_eq(s, len, "Tanh"))                   return RCRE_ONNX_OP_TANH;
    if (onnx_op_eq(s, len, "Clip"))                   return RCRE_ONNX_OP_CLIP;
    if (onnx_op_eq(s, len, "Slice"))                  return RCRE_ONNX_OP_SLICE;
    if (onnx_op_eq(s, len, "Pad"))                    return RCRE_ONNX_OP_PAD;
    if (onnx_op_eq(s, len, "Constant"))               return RCRE_ONNX_OP_CONSTANT;
    if (onnx_op_eq(s, len, "Identity"))               return RCRE_ONNX_OP_IDENTITY;
    if (onnx_op_eq(s, len, "Cast"))                   return RCRE_ONNX_OP_CAST;
    return RCRE_ONNX_OP_UNKNOWN;
}

static void onnx_copy_str(char* dst, size_t cap, const uint8_t* s, size_t len) {
    if (cap == 0) return;
    size_t n = (len < cap - 1U) ? len : (cap - 1U);
    if (n > 0) memcpy(dst, s, n);
    dst[n] = '\0';
}

static void onnx_free_tensor(RCRE_ONNXTensor* t) {
    if (!t) return;
    free(t->name);
    free(t->data);
    free(t->i64_data);
    memset(t, 0, sizeof(*t));
}

static bool onnx_parse_tensor_proto(const uint8_t* buf, size_t len, RCRE_ONNXTensor* out) {
    memset(out, 0, sizeof(*out));
    out->data_type = 1; /* FLOAT default if unspecified */
    RCRE_PBCursor c = { buf, len, 0 };
    const uint8_t* raw_data = nullptr;
    size_t raw_len = 0;
    size_t float_cap = 0, float_n = 0;
    float* float_arr = nullptr;
    size_t i64_cap = 0, i64_n = 0;
    int64_t* i64_arr = nullptr;

    while (c.pos < c.len) {
        uint64_t tag = 0;
        if (!onnx_read_varint(&c, &tag)) { free(float_arr); free(i64_arr); free(out->name); out->name = nullptr; return false; }
        uint32_t field = (uint32_t)(tag >> 3);
        uint32_t wire  = (uint32_t)(tag & 7U);

        if (field == 1 && wire == 0) { /* dims */
            uint64_t d = 0;
            if (!onnx_read_varint(&c, &d)) { goto fail; }
            if (out->ndim < 4) out->dims[out->ndim++] = (size_t)d;
        } else if (field == 1 && wire == 2) { /* packed dims */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) { goto fail; }
            RCRE_PBCursor sub = { c.p + c.pos, (size_t)blen, 0 };
            c.pos += (size_t)blen;
            while (sub.pos < sub.len) {
                uint64_t d = 0;
                if (!onnx_read_varint(&sub, &d)) break;
                if (out->ndim < 4) out->dims[out->ndim++] = (size_t)d;
            }
        } else if (field == 2 && wire == 0) { /* data_type */
            uint64_t dt = 0;
            if (!onnx_read_varint(&c, &dt)) { goto fail; }
            out->data_type = (int)dt;
        } else if (field == 4 && wire == 5) { /* float_data single */
            if (c.len - c.pos < 4) { goto fail; }
            float v = 0.0f;
            memcpy(&v, c.p + c.pos, 4);
            c.pos += 4;
            if (float_n >= float_cap) {
                float_cap = float_cap ? float_cap * 2U : 16U;
                float* nb = (float*)realloc(float_arr, float_cap * sizeof(float));
                if (!nb) { goto fail; }
                float_arr = nb;
            }
            float_arr[float_n++] = v;
        } else if (field == 4 && wire == 2) { /* packed float_data */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) { goto fail; }
            size_t cnt = (size_t)blen / 4U;
            if (cnt > 0) {
                float* nb = (float*)realloc(float_arr, (float_n + cnt) * sizeof(float));
                if (!nb) { goto fail; }
                float_arr = nb;
                memcpy(float_arr + float_n, c.p + c.pos, cnt * 4U);
                float_n += cnt;
            }
            c.pos += (size_t)blen;
        } else if (field == 7 && wire == 0) { /* int64_data single */
            uint64_t v = 0;
            if (!onnx_read_varint(&c, &v)) { goto fail; }
            if (i64_n >= i64_cap) {
                i64_cap = i64_cap ? i64_cap * 2U : 8U;
                int64_t* nb = (int64_t*)realloc(i64_arr, i64_cap * sizeof(int64_t));
                if (!nb) { goto fail; }
                i64_arr = nb;
            }
            i64_arr[i64_n++] = (int64_t)v;
        } else if (field == 7 && wire == 2) { /* packed int64_data */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) { goto fail; }
            RCRE_PBCursor sub = { c.p + c.pos, (size_t)blen, 0 };
            c.pos += (size_t)blen;
            while (sub.pos < sub.len) {
                uint64_t v = 0;
                if (!onnx_read_varint(&sub, &v)) break;
                if (i64_n >= i64_cap) {
                    i64_cap = i64_cap ? i64_cap * 2U : 8U;
                    int64_t* nb = (int64_t*)realloc(i64_arr, i64_cap * sizeof(int64_t));
                    if (!nb) { goto fail; }
                    i64_arr = nb;
                }
                i64_arr[i64_n++] = (int64_t)v;
            }
        } else if (field == 8 && wire == 2) { /* name */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) { goto fail; }
            free(out->name);
            out->name = (char*)malloc((size_t)blen + 1U);
            if (!out->name) { goto fail; }
            onnx_copy_str(out->name, (size_t)blen + 1U, c.p + c.pos, (size_t)blen);
            c.pos += (size_t)blen;
        } else if (field == 9 && wire == 2) { /* raw_data */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) { goto fail; }
            raw_data = c.p + c.pos;
            raw_len  = (size_t)blen;
            c.pos   += (size_t)blen;
        } else {
            if (!onnx_skip_field(&c, wire)) { goto fail; }
        }
    }

    size_t numel = (out->ndim > 0) ? 1 : 0;
    for (uint8_t d = 0; d < out->ndim; ++d) {
        if (out->dims[d] > 0 && numel > SIZE_MAX / out->dims[d]) { goto fail; }
        numel *= out->dims[d];
    }
    /* Scalar tensor (ndim == 0) has 1 element if raw/float/i64 payload exists */
    if (out->ndim == 0) {
        if ((out->data_type == 1 && (raw_len >= 4 || float_n == 1)) ||
            (out->data_type == 7 && (raw_len >= 8 || i64_n == 1)) ||
            (out->data_type == 10 && raw_len >= 2)) {
            numel = 1;
        }
    }
    out->numel = numel;

    if (out->data_type == 7) { /* INT64 */
        free(float_arr);
        if (raw_data && raw_len >= numel * 8U && numel > 0) {
            free(i64_arr);
            out->i64_data = (int64_t*)malloc(numel * sizeof(int64_t));
            if (!out->i64_data) { free(out->name); out->name = nullptr; return false; }
            memcpy(out->i64_data, raw_data, numel * 8U);
        } else if (i64_arr && i64_n > 0) {
            out->i64_data = i64_arr;
            if (out->numel == 0) {
                out->numel = i64_n;
                out->ndim = 1;
                out->dims[0] = i64_n;
            }
        } else {
            free(i64_arr);
        }
    } else if (out->data_type == 10) { /* FLOAT16 -> F32 */
        free(float_arr);
        free(i64_arr);
        if (raw_data && raw_len >= numel * 2U && numel > 0) {
            out->data = (float*)malloc(numel * sizeof(float));
            if (!out->data) { free(out->name); out->name = nullptr; return false; }
            for (size_t i = 0; i < numel; ++i) {
                uint16_t h;
                memcpy(&h, raw_data + i * 2U, 2U);
                out->data[i] = onnx_f16_to_f32(h);
            }
        }
    } else { /* FLOAT (1) or fallback */
        free(i64_arr);
        if (raw_data && raw_len >= numel * 4U && numel > 0) {
            free(float_arr);
            out->data = (float*)malloc(numel * sizeof(float));
            if (!out->data) { free(out->name); out->name = nullptr; return false; }
            memcpy(out->data, raw_data, numel * 4U);
        } else if (float_arr && float_n > 0) {
            out->data = float_arr;
            if (out->numel == 0) {
                out->numel = float_n;
                out->ndim = 1;
                out->dims[0] = float_n;
            }
        } else {
            free(float_arr);
        }
    }
    return true;

fail:
    free(float_arr);
    free(i64_arr);
    free(out->name);
    out->name = nullptr;
    return false;
}

static bool onnx_parse_node_proto(const uint8_t* buf, size_t len, RCRE_ONNXNode* out) {
    memset(out, 0, sizeof(*out));
    out->stride = 1; out->stride_h = 1; out->stride_w = 1;
    out->kernel = 1; out->kernel_h = 1; out->kernel_w = 1;
    out->trans_b = 0;
    out->axis = 1;
    out->num_groups = 1;
    out->eps = 1e-5f;
    out->alpha = 0.01f;
    snprintf(out->mode, sizeof(out->mode), "nearest");
    snprintf(out->coord_mode, sizeof(out->coord_mode), "half_pixel");

    RCRE_PBCursor c = { buf, len, 0 };
    while (c.pos < c.len) {
        uint64_t tag = 0;
        if (!onnx_read_varint(&c, &tag)) return false;
        uint32_t field = (uint32_t)(tag >> 3);
        uint32_t wire  = (uint32_t)(tag & 7U);

        if (field == 1 && wire == 2) { /* input repeated string */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            if (out->n_inputs < RCRE_ONNX_MAX_INPUTS) {
                onnx_copy_str(out->inputs[out->n_inputs++], RCRE_ONNX_MAX_NAME, c.p + c.pos, (size_t)blen);
            }
            c.pos += (size_t)blen;
        } else if (field == 2 && wire == 2) { /* output repeated string */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            if (out->output[0] == '\0') {
                onnx_copy_str(out->output, RCRE_ONNX_MAX_NAME, c.p + c.pos, (size_t)blen);
            }
            c.pos += (size_t)blen;
        } else if (field == 4 && wire == 2) { /* op_type */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            out->op = onnx_parse_op((const char*)(c.p + c.pos), (size_t)blen);
            c.pos += (size_t)blen;
        } else if (field == 5 && wire == 2) { /* AttributeProto */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            RCRE_PBCursor ac = { c.p + c.pos, (size_t)blen, 0 };
            c.pos += (size_t)blen;
            char aname[64] = {0};
            char sval[64] = {0};
            int64_t ival = 0;
            float fval = 0.0f;
            bool has_f = false;
            int64_t ints[8] = {0};
            size_t n_ints = 0;
            while (ac.pos < ac.len) {
                uint64_t atag = 0;
                if (!onnx_read_varint(&ac, &atag)) break;
                uint32_t af = (uint32_t)(atag >> 3), aw = (uint32_t)(atag & 7U);
                if (af == 1 && aw == 2) { /* name */
                    uint64_t sl = 0;
                    if (onnx_read_varint(&ac, &sl) && sl <= ac.len - ac.pos) {
                        onnx_copy_str(aname, sizeof(aname), ac.p + ac.pos, (size_t)sl);
                        ac.pos += (size_t)sl;
                    }
                } else if (af == 2 && aw == 5) { /* f */
                    if (ac.len - ac.pos >= 4) {
                        memcpy(&fval, ac.p + ac.pos, 4);
                        has_f = true;
                        ac.pos += 4;
                    }
                } else if (af == 3 && aw == 0) { /* i */
                    uint64_t u = 0;
                    (void)onnx_read_varint(&ac, &u);
                    ival = (int64_t)u;
                } else if (af == 4 && aw == 2) { /* s */
                    uint64_t sl = 0;
                    if (onnx_read_varint(&ac, &sl) && sl <= ac.len - ac.pos) {
                        onnx_copy_str(sval, sizeof(sval), ac.p + ac.pos, (size_t)sl);
                        ac.pos += (size_t)sl;
                    }
                } else if (af == 5 && aw == 2) { /* t (TensorProto for Constant) */
                    uint64_t tl = 0;
                    if (onnx_read_varint(&ac, &tl) && tl <= ac.len - ac.pos) {
                        if (onnx_parse_tensor_proto(ac.p + ac.pos, (size_t)tl, &out->const_val)) {
                            out->has_const_val = true;
                        }
                        ac.pos += (size_t)tl;
                    }
                } else if (af == 8 && aw == 0) { /* ints single (AttributeProto.ints = field 8) */
                    uint64_t u = 0;
                    (void)onnx_read_varint(&ac, &u);
                    if (n_ints < 8) ints[n_ints++] = (int64_t)u;
                } else if (af == 8 && aw == 2) { /* ints packed */
                    uint64_t tl = 0;
                    if (onnx_read_varint(&ac, &tl) && tl <= ac.len - ac.pos) {
                        RCRE_PBCursor sub = { ac.p + ac.pos, (size_t)tl, 0 };
                        ac.pos += (size_t)tl;
                        while (sub.pos < sub.len && n_ints < 8) {
                            uint64_t u = 0;
                            if (!onnx_read_varint(&sub, &u)) break;
                            ints[n_ints++] = (int64_t)u;
                        }
                    }
                } else {
                    if (!onnx_skip_field(&ac, aw)) break;
                }
            }
            if (strcmp(aname, "transB") == 0) {
                out->trans_b = (int)ival;
            } else if (strcmp(aname, "axis") == 0) {
                out->axis = (int)ival;
            } else if (strcmp(aname, "num_groups") == 0) {
                out->num_groups = (int)ival;
            } else if (strcmp(aname, "epsilon") == 0 && has_f) {
                out->eps = fval;
            } else if (strcmp(aname, "alpha") == 0 && has_f) {
                out->alpha = fval;
            } else if (strcmp(aname, "mode") == 0 && sval[0]) {
                snprintf(out->mode, sizeof(out->mode), "%s", sval);
            } else if (strcmp(aname, "coordinate_transformation_mode") == 0 && sval[0]) {
                snprintf(out->coord_mode, sizeof(out->coord_mode), "%s", sval);
            } else if (strcmp(aname, "strides") == 0 && n_ints >= 1) {
                out->stride_h = (int)ints[0];
                out->stride_w = (n_ints >= 2) ? (int)ints[1] : (int)ints[0];
                out->stride = out->stride_h;
            } else if (strcmp(aname, "kernel_shape") == 0 && n_ints >= 1) {
                out->kernel_h = (int)ints[0];
                out->kernel_w = (n_ints >= 2) ? (int)ints[1] : (int)ints[0];
                out->kernel = out->kernel_h;
            } else if (strcmp(aname, "pads") == 0 && n_ints >= 1) {
                if (n_ints >= 4) {
                    out->pad_top    = (int)ints[0];
                    out->pad_left   = (int)ints[1];
                    out->pad_bottom = (int)ints[2];
                    out->pad_right  = (int)ints[3];
                } else if (n_ints == 2) {
                    out->pad_top = out->pad_bottom = (int)ints[0];
                    out->pad_left = out->pad_right = (int)ints[1];
                } else {
                    out->pad_top = out->pad_bottom = out->pad_left = out->pad_right = (int)ints[0];
                }
                out->pad = out->pad_top;
            } else if (strcmp(aname, "output_padding") == 0 && n_ints >= 1) {
                out->out_pad_h = (int)ints[0];
                out->out_pad_w = (n_ints >= 2) ? (int)ints[1] : (int)ints[0];
            }
        } else {
            if (!onnx_skip_field(&c, wire)) return false;
        }
    }
    return true;
}

static bool onnx_push_node(RCRE_ONNXModel* m, const RCRE_ONNXNode* nd) {
    if (m->n_nodes >= RCRE_ONNX_MAX_NODES) return true;
    if (m->n_nodes >= m->node_cap) {
        size_t ncap = m->node_cap ? m->node_cap * 2U : 32U;
        if (ncap > RCRE_ONNX_MAX_NODES) ncap = RCRE_ONNX_MAX_NODES;
        RCRE_ONNXNode* nb = (RCRE_ONNXNode*)realloc(m->nodes, ncap * sizeof(RCRE_ONNXNode));
        if (!nb) return false;
        m->nodes = nb;
        m->node_cap = ncap;
    }
    m->nodes[m->n_nodes++] = *nd;
    return true;
}

static bool onnx_push_init(RCRE_ONNXModel* m, const RCRE_ONNXTensor* t) {
    if (m->n_init >= RCRE_ONNX_MAX_TENSORS) return true;
    if (m->n_init >= m->init_cap) {
        size_t ncap = m->init_cap ? m->init_cap * 2U : 32U;
        if (ncap > RCRE_ONNX_MAX_TENSORS) ncap = RCRE_ONNX_MAX_TENSORS;
        RCRE_ONNXTensor* nb = (RCRE_ONNXTensor*)realloc(m->initializers, ncap * sizeof(RCRE_ONNXTensor));
        if (!nb) return false;
        m->initializers = nb;
        m->init_cap = ncap;
    }
    m->initializers[m->n_init++] = *t;
    return true;
}

static bool onnx_parse_graph_proto(const uint8_t* buf, size_t len, RCRE_ONNXModel* m) {
    RCRE_PBCursor c = { buf, len, 0 };
    while (c.pos < c.len) {
        uint64_t tag = 0;
        if (!onnx_read_varint(&c, &tag)) return false;
        uint32_t field = (uint32_t)(tag >> 3), wire = (uint32_t)(tag & 7U);
        if (field == 1 && wire == 2) { /* node */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            RCRE_ONNXNode nd;
            if (!onnx_parse_node_proto(c.p + c.pos, (size_t)blen, &nd)) {
                onnx_free_tensor(&nd.const_val);
                return false;
            }
            if (!onnx_push_node(m, &nd)) {
                onnx_free_tensor(&nd.const_val);
                return false;
            }
            c.pos += (size_t)blen;
        } else if (field == 5 && wire == 2) { /* initializer */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            RCRE_ONNXTensor t;
            if (!onnx_parse_tensor_proto(c.p + c.pos, (size_t)blen, &t)) return false;
            if (!onnx_push_init(m, &t)) {
                onnx_free_tensor(&t);
                return false;
            }
            c.pos += (size_t)blen;
        } else if (field == 11 && wire == 2) { /* input ValueInfoProto */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            RCRE_PBCursor vc = { c.p + c.pos, (size_t)blen, 0 };
            uint64_t vtag = 0;
            if (onnx_read_varint(&vc, &vtag) && (vtag >> 3) == 1 && (vtag & 7U) == 2) {
                uint64_t sl = 0;
                if (onnx_read_varint(&vc, &sl) && sl <= vc.len - vc.pos && m->n_graph_inputs < 8) {
                    onnx_copy_str(m->graph_inputs[m->n_graph_inputs++], RCRE_ONNX_MAX_NAME,
                                  vc.p + vc.pos, (size_t)sl);
                }
            }
            c.pos += (size_t)blen;
        } else if (field == 12 && wire == 2) { /* output ValueInfoProto */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos) return false;
            RCRE_PBCursor vc = { c.p + c.pos, (size_t)blen, 0 };
            uint64_t vtag = 0;
            if (onnx_read_varint(&vc, &vtag) && (vtag >> 3) == 1 && (vtag & 7U) == 2) {
                uint64_t sl = 0;
                if (onnx_read_varint(&vc, &sl) && sl <= vc.len - vc.pos && m->output_name[0] == '\0') {
                    onnx_copy_str(m->output_name, RCRE_ONNX_MAX_NAME, vc.p + vc.pos, (size_t)sl);
                }
            }
            c.pos += (size_t)blen;
        } else {
            if (!onnx_skip_field(&c, wire)) return false;
        }
    }
    return true;
}

static bool onnx_is_initializer(const RCRE_ONNXModel* m, const char* name) {
    for (size_t i = 0; i < m->n_init; ++i) {
        if (m->initializers[i].name && strcmp(m->initializers[i].name, name) == 0) return true;
    }
    return false;
}

RCRE_NODISCARD int rcre_onnx_load_buffer(const void* buf, size_t size, RCRE_ONNXModel* out_model) {
    if (!buf || size == 0 || !out_model) return RCRE_ERR_INVALID_ARG;
    memset(out_model, 0, sizeof(*out_model));
    RCRE_PBCursor c = { (const uint8_t*)buf, size, 0 };
    bool parsed_graph = false;

    while (c.pos < c.len) {
        uint64_t tag = 0;
        if (!onnx_read_varint(&c, &tag)) { rcre_onnx_free(out_model); return RCRE_ERR_IO; }
        uint32_t field = (uint32_t)(tag >> 3), wire = (uint32_t)(tag & 7U);
        if (field == 7 && wire == 2) { /* graph */
            uint64_t blen = 0;
            if (!onnx_read_varint(&c, &blen) || blen > c.len - c.pos ||
                !onnx_parse_graph_proto(c.p + c.pos, (size_t)blen, out_model)) {
                rcre_onnx_free(out_model);
                return RCRE_ERR_IO;
            }
            parsed_graph = true;
            c.pos += (size_t)blen;
        } else {
            if (!onnx_skip_field(&c, wire)) { rcre_onnx_free(out_model); return RCRE_ERR_IO; }
        }
    }
    if (!parsed_graph || out_model->n_nodes == 0) {
        rcre_onnx_free(out_model);
        return RCRE_ERR_IO;
    }
    /* Pick first graph.input that is NOT an initializer (handles opset <= 17 PyTorch exports) */
    for (size_t i = 0; i < out_model->n_graph_inputs; ++i) {
        if (!onnx_is_initializer(out_model, out_model->graph_inputs[i])) {
            snprintf(out_model->input_name, RCRE_ONNX_MAX_NAME, "%s", out_model->graph_inputs[i]);
            break;
        }
    }
    if (out_model->input_name[0] == '\0' && out_model->n_graph_inputs > 0) {
        snprintf(out_model->input_name, RCRE_ONNX_MAX_NAME, "%s", out_model->graph_inputs[0]);
    }
    if (out_model->output_name[0] == '\0') {
        snprintf(out_model->output_name, RCRE_ONNX_MAX_NAME, "%s", out_model->nodes[out_model->n_nodes - 1U].output);
    }
    return RCRE_OK;
}

RCRE_NODISCARD int rcre_onnx_load_file(const char* filepath, RCRE_ONNXModel* out_model) {
    if (!filepath || !out_model) return RCRE_ERR_INVALID_ARG;
    RCRE_MappedFile mf;
    int rc = rcre_io_mmap_open(filepath, RCRE_IO_HINT_SEQUENTIAL, &mf);
    if (rc != RCRE_OK) return rc;
    rc = rcre_onnx_load_buffer(mf.data, mf.size, out_model);
    rcre_io_mmap_close(&mf);
    return rc;
}

void rcre_onnx_free(RCRE_ONNXModel* model) {
    if (!model) return;
    for (size_t i = 0; i < model->n_init; ++i) {
        onnx_free_tensor(&model->initializers[i]);
    }
    for (size_t i = 0; i < model->n_nodes; ++i) {
        if (model->nodes[i].has_const_val) {
            onnx_free_tensor(&model->nodes[i].const_val);
        }
    }
    free(model->initializers);
    free(model->nodes);
    memset(model, 0, sizeof(*model));
}

/* ========================================================================= */
/* Runtime Execution Helpers                                                 */
/* ========================================================================= */

typedef struct {
    const char* name;
    RCRE_Tensor tensor;
    const int64_t* i64_data;
    size_t i64_len;
} RCRE_ONNXSlot;

static const RCRE_ONNXSlot* onnx_find_slot(const RCRE_ONNXSlot* slots, size_t n, const char* name) {
    if (!name || !name[0]) return nullptr;
    for (size_t i = n; i > 0; --i) {
        if (slots[i - 1].name && strcmp(slots[i - 1].name, name) == 0) return &slots[i - 1];
    }
    return nullptr;
}

static int onnx_binop_broadcast(const RCRE_Tensor* A, const RCRE_Tensor* B, int op_kind,
                                RCRE_Arena* arena, RCRE_Tensor* out) {
    if (!A || !B || !A->data || !B->data) return RCRE_ERR_INVALID_ARG;
    size_t out_shape[RCRE_MAX_DIMS];
    uint8_t out_ndim = 0;
    if (rcre_tensor_broadcast_shape(A->shape, A->ndim, B->shape, B->ndim, out_shape, &out_ndim) != RCRE_OK) {
        return RCRE_ERR_SHAPE_MISMATCH;
    }
    if (op_kind == 0) return rcre_tensor_add_broadcast(A, B, arena, out);
    if (op_kind == 2) return rcre_tensor_mul_broadcast(A, B, arena, out);

    *out = rcre_tensor_create(out_shape, out_ndim, RCRE_DTYPE_F32, A->layout, arena);
    if (!out->data) return RCRE_ERR_OUT_OF_MEMORY;

    RCRE_Tensor bv_a = rcre_tensor_broadcast_to(A, out_shape, out_ndim);
    RCRE_Tensor bv_b = rcre_tensor_broadcast_to(B, out_shape, out_ndim);
    const float* ad = (const float*)bv_a.data;
    const float* bd = (const float*)bv_b.data;
    float* od = (float*)out->data;

    size_t numel = out->numel;
    size_t coords[RCRE_MAX_DIMS] = {0};
    for (size_t idx = 0; idx < numel; ++idx) {
        ptrdiff_t oa = 0, ob = 0;
        for (uint8_t d = 0; d < out_ndim; ++d) {
            oa += (ptrdiff_t)coords[d] * bv_a.strides[d];
            ob += (ptrdiff_t)coords[d] * bv_b.strides[d];
        }
        float va = ad[oa], vb = bd[ob];
        od[idx] = (op_kind == 1) ? (va - vb) : (va / vb);
        for (int d = (int)out_ndim - 1; d >= 0; --d) {
            if (++coords[d] < out_shape[d]) break;
            coords[d] = 0;
        }
    }
    return RCRE_OK;
}

static float onnx_resize_coord(size_t out_i, size_t in_sz, size_t out_sz, const char* coord_mode) {
    if (strcmp(coord_mode, "align_corners") == 0) {
        return (out_sz > 1) ? ((float)out_i * (float)(in_sz - 1U) / (float)(out_sz - 1U)) : 0.0f;
    }
    if (strcmp(coord_mode, "asymmetric") == 0) {
        return (float)out_i * ((float)in_sz / (float)out_sz);
    }
    /* half_pixel default */
    return ((float)out_i + 0.5f) * ((float)in_sz / (float)out_sz) - 0.5f;
}

RCRE_NODISCARD int rcre_onnx_run(const RCRE_ONNXModel* model, const RCRE_Tensor* input,
                                 RCRE_Arena* arena, RCRE_Tensor* output) {
    if (!model || !input || !input->data || !arena || !output || input->dtype != RCRE_DTYPE_F32) {
        return RCRE_ERR_INVALID_ARG;
    }

    size_t max_slots = model->n_init + model->n_nodes + 8U;
    RCRE_ONNXSlot* slots = (RCRE_ONNXSlot*)rcre_arena_alloc(arena, max_slots * sizeof(RCRE_ONNXSlot), alignof(RCRE_ONNXSlot));
    if (!slots) return RCRE_ERR_OUT_OF_MEMORY;
    memset(slots, 0, max_slots * sizeof(RCRE_ONNXSlot));
    size_t n_slots = 0;

    const char* in_name = model->input_name[0] ? model->input_name : model->nodes[0].inputs[0];
    slots[n_slots++] = (RCRE_ONNXSlot){ .name = in_name, .tensor = *input };

    for (size_t i = 0; i < model->n_init; ++i) {
        const RCRE_ONNXTensor* it = &model->initializers[i];
        if (!it->name) continue;
        RCRE_ONNXSlot sl = { .name = it->name, .i64_data = it->i64_data, .i64_len = it->numel };
        if (it->data && (it->ndim > 0 || it->numel == 1)) {
            size_t fallback_dim[1] = { it->numel };
            const size_t* dims = (it->ndim > 0) ? it->dims : fallback_dim;
            uint8_t ndim = (it->ndim > 0) ? it->ndim : 1;
            sl.tensor = rcre_tensor_from_buffer(it->data, dims, ndim, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW);
        }
        slots[n_slots++] = sl;
    }

    for (size_t n = 0; n < model->n_nodes; ++n) {
        const RCRE_ONNXNode* nd = &model->nodes[n];
        RCRE_ONNXSlot out_sl = { .name = nd->output };

        if (nd->op == RCRE_ONNX_OP_CONSTANT) {
            if (nd->has_const_val) {
                const RCRE_ONNXTensor* cv = &nd->const_val;
                out_sl.i64_data = cv->i64_data;
                out_sl.i64_len = cv->numel;
                if (cv->data && (cv->ndim > 0 || cv->numel == 1)) {
                    size_t fallback_dim[1] = { cv->numel };
                    out_sl.tensor = rcre_tensor_from_buffer(
                        cv->data, cv->ndim ? cv->dims : fallback_dim,
                        cv->ndim ? cv->ndim : 1, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW);
                }
            }
            slots[n_slots++] = out_sl;
            continue;
        }

        const RCRE_ONNXSlot* sA = onnx_find_slot(slots, n_slots, nd->inputs[0]);
        if (!sA || !sA->tensor.data) {
            if ((nd->op == RCRE_ONNX_OP_IDENTITY || nd->op == RCRE_ONNX_OP_CAST) && sA) {
                out_sl = *sA;
                out_sl.name = nd->output;
                slots[n_slots++] = out_sl;
                continue;
            }
            return RCRE_ERR_IO;
        }
        const RCRE_Tensor* A = &sA->tensor;
        RCRE_Tensor res = {0};

        if (nd->op == RCRE_ONNX_OP_IDENTITY || nd->op == RCRE_ONNX_OP_CAST) {
            out_sl = *sA;
            out_sl.name = nd->output;
            slots[n_slots++] = out_sl;
            continue;
        } else if (nd->op == RCRE_ONNX_OP_RELU) {
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            size_t num = A->numel;
            for (size_t i = 0; i < num; ++i) dst[i] = (src[i] > 0.0f) ? src[i] : 0.0f;
        } else if (nd->op == RCRE_ONNX_OP_LEAKY_RELU) {
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            float a = nd->alpha;
            for (size_t i = 0; i < A->numel; ++i) dst[i] = (src[i] > 0.0f) ? src[i] : (a * src[i]);
        } else if (nd->op == RCRE_ONNX_OP_SIGMOID) {
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            for (size_t i = 0; i < A->numel; ++i) {
                float v = src[i];
                dst[i] = (v >= 0.0f) ? (1.0f / (1.0f + expf(-v))) : (expf(v) / (1.0f + expf(v)));
            }
        } else if (nd->op == RCRE_ONNX_OP_SILU) {
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            for (size_t i = 0; i < A->numel; ++i) {
                float v = src[i];
                float sig = (v >= 0.0f) ? (1.0f / (1.0f + expf(-v))) : (expf(v) / (1.0f + expf(v)));
                dst[i] = v * sig;
            }
        } else if (nd->op == RCRE_ONNX_OP_TANH) {
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            for (size_t i = 0; i < A->numel; ++i) dst[i] = tanhf(src[i]);
        } else if (nd->op == RCRE_ONNX_OP_CLIP) {
            float lo = -FLT_MAX, hi = FLT_MAX;
            if (nd->n_inputs >= 2 && nd->inputs[1][0]) {
                const RCRE_ONNXSlot* smin = onnx_find_slot(slots, n_slots, nd->inputs[1]);
                if (smin && smin->tensor.data) lo = ((const float*)smin->tensor.data)[0];
            }
            if (nd->n_inputs >= 3 && nd->inputs[2][0]) {
                const RCRE_ONNXSlot* smax = onnx_find_slot(slots, n_slots, nd->inputs[2]);
                if (smax && smax->tensor.data) hi = ((const float*)smax->tensor.data)[0];
            }
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            for (size_t i = 0; i < A->numel; ++i) {
                float v = src[i];
                dst[i] = (v < lo) ? lo : ((v > hi) ? hi : v);
            }
        } else if (nd->op == RCRE_ONNX_OP_SOFTMAX) {
            res = rcre_tensor_create(A->shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            size_t cols = A->shape[A->ndim - 1U];
            size_t rows = A->numel / cols;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            for (size_t r = 0; r < rows; ++r) {
                float mx = src[r * cols];
                for (size_t c = 1; c < cols; ++c) if (src[r * cols + c] > mx) mx = src[r * cols + c];
                float s = 0.0f;
                for (size_t c = 0; c < cols; ++c) {
                    dst[r * cols + c] = expf(src[r * cols + c] - mx);
                    s += dst[r * cols + c];
                }
                for (size_t c = 0; c < cols; ++c) dst[r * cols + c] /= s;
            }
        } else if (nd->op == RCRE_ONNX_OP_ADD || nd->op == RCRE_ONNX_OP_SUB ||
                   nd->op == RCRE_ONNX_OP_MUL || nd->op == RCRE_ONNX_OP_DIV) {
            const RCRE_ONNXSlot* sB = (nd->n_inputs >= 2) ? onnx_find_slot(slots, n_slots, nd->inputs[1]) : nullptr;
            if (!sB || !sB->tensor.data) return RCRE_ERR_IO;
            int kind = (nd->op == RCRE_ONNX_OP_ADD) ? 0 :
                       (nd->op == RCRE_ONNX_OP_SUB) ? 1 :
                       (nd->op == RCRE_ONNX_OP_MUL) ? 2 : 3;
            if (onnx_binop_broadcast(A, &sB->tensor, kind, arena, &res) != RCRE_OK) {
                return RCRE_ERR_SHAPE_MISMATCH;
            }
        } else if (nd->op == RCRE_ONNX_OP_MATMUL || nd->op == RCRE_ONNX_OP_GEMM) {
            const RCRE_ONNXSlot* sB = (nd->n_inputs >= 2) ? onnx_find_slot(slots, n_slots, nd->inputs[1]) : nullptr;
            const RCRE_ONNXSlot* sC = (nd->op == RCRE_ONNX_OP_GEMM && nd->n_inputs >= 3)
                                          ? onnx_find_slot(slots, n_slots, nd->inputs[2])
                                          : nullptr;
            if (!sB || !sB->tensor.data || A->ndim != 2 || sB->tensor.ndim != 2) return RCRE_ERR_SHAPE_MISMATCH;
            const RCRE_Tensor* B = &sB->tensor;
            const RCRE_Tensor* C = (sC && sC->tensor.data) ? &sC->tensor : nullptr;
            size_t M = A->shape[0], K = A->shape[1];
            size_t N = (nd->op == RCRE_ONNX_OP_GEMM && nd->trans_b) ? B->shape[0] : B->shape[1];
            size_t B_k = (nd->op == RCRE_ONNX_OP_GEMM && nd->trans_b) ? B->shape[1] : B->shape[0];
            if (K != B_k) return RCRE_ERR_SHAPE_MISMATCH;
            size_t sh[2] = { M, N };
            res = rcre_tensor_create(sh, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* ad = (const float*)A->data;
            const float* bd = (const float*)B->data;
            float* od = (float*)res.data;
            if (nd->op == RCRE_ONNX_OP_GEMM && nd->trans_b) {
                for (size_t i = 0; i < M; ++i) {
                    for (size_t j = 0; j < N; ++j) {
                        od[i * N + j] = rcre_hal.dot_f32(ad + i * K, bd + j * K, K);
                    }
                }
            } else {
                rcre_hal.gemm_f32(M, N, K, 1.0f, ad, K, bd, N, 0.0f, od, N);
            }
            if (C && C->data) {
                const float* cd = (const float*)C->data;
                size_t c_num = C->numel;
                for (size_t i = 0; i < M; ++i) {
                    for (size_t j = 0; j < N; ++j) {
                        od[i * N + j] += cd[(c_num == N) ? j : ((i * N + j) % c_num)];
                    }
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_CONV) {
            const RCRE_ONNXSlot* sW = (nd->n_inputs >= 2) ? onnx_find_slot(slots, n_slots, nd->inputs[1]) : nullptr;
            const RCRE_ONNXSlot* sBias = (nd->n_inputs >= 3 && nd->inputs[2][0]) ? onnx_find_slot(slots, n_slots, nd->inputs[2]) : nullptr;
            if (!sW || !sW->tensor.data || (A->ndim != 3 && A->ndim != 4) || sW->tensor.ndim != 4) {
                return RCRE_ERR_SHAPE_MISMATCH;
            }
            const RCRE_Tensor* W_t = &sW->tensor;
            const RCRE_Tensor* Bias = (sBias && sBias->tensor.data) ? &sBias->tensor : nullptr;
            if (nd->pad_top == nd->pad_bottom && nd->pad_left == nd->pad_right) {
                RCRE_Conv2DParams p = { (size_t)nd->stride_h, (size_t)nd->stride_w, (size_t)nd->pad_top, (size_t)nd->pad_left };
                if (rcre_nn_conv2d(A, W_t, Bias, &p, &res, arena) != RCRE_OK) return RCRE_ERR_IO;
            } else {
                /* Asymmetric pad fallback: pad input first, then pad=0 conv */
                bool is4 = (A->ndim == 4);
                size_t N = is4 ? A->shape[0] : 1;
                size_t C = is4 ? A->shape[1] : A->shape[0];
                size_t H = is4 ? A->shape[2] : A->shape[1];
                size_t W = is4 ? A->shape[3] : A->shape[2];
                size_t Hp = H + (size_t)nd->pad_top + (size_t)nd->pad_bottom;
                size_t Wp = W + (size_t)nd->pad_left + (size_t)nd->pad_right;
                size_t psh[4] = { N, C, Hp, Wp };
                RCRE_Tensor padded = rcre_tensor_create(is4 ? psh : psh + 1, A->ndim, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
                if (!padded.data) return RCRE_ERR_OUT_OF_MEMORY;
                const float* ad = (const float*)A->data;
                float* pd = (float*)padded.data;
                memset(pd, 0, padded.numel * sizeof(float));
                for (size_t nc = 0; nc < N * C; ++nc) {
                    for (size_t y = 0; y < H; ++y) {
                        memcpy(pd + nc * Hp * Wp + (y + (size_t)nd->pad_top) * Wp + (size_t)nd->pad_left,
                               ad + nc * H * W + y * W, W * sizeof(float));
                    }
                }
                RCRE_Conv2DParams p = { (size_t)nd->stride_h, (size_t)nd->stride_w, 0, 0 };
                if (rcre_nn_conv2d(&padded, W_t, Bias, &p, &res, arena) != RCRE_OK) return RCRE_ERR_IO;
            }
        } else if (nd->op == RCRE_ONNX_OP_CONV_TRANSPOSE) {
            const RCRE_ONNXSlot* sW = (nd->n_inputs >= 2) ? onnx_find_slot(slots, n_slots, nd->inputs[1]) : nullptr;
            const RCRE_ONNXSlot* sBias = (nd->n_inputs >= 3 && nd->inputs[2][0]) ? onnx_find_slot(slots, n_slots, nd->inputs[2]) : nullptr;
            if (!sW || !sW->tensor.data || A->ndim != 4 || sW->tensor.ndim != 4) return RCRE_ERR_SHAPE_MISMATCH;
            size_t N = A->shape[0], Ci = A->shape[1], H = A->shape[2], W = A->shape[3];
            size_t Co = sW->tensor.shape[1], kH = sW->tensor.shape[2], kW = sW->tensor.shape[3];
            if (sW->tensor.shape[0] != Ci) return RCRE_ERR_SHAPE_MISMATCH;
            ptrdiff_t ho_s = (ptrdiff_t)((H - 1U) * (size_t)nd->stride_h + kH + (size_t)nd->out_pad_h) -
                             (ptrdiff_t)(nd->pad_top + nd->pad_bottom);
            ptrdiff_t wo_s = (ptrdiff_t)((W - 1U) * (size_t)nd->stride_w + kW + (size_t)nd->out_pad_w) -
                             (ptrdiff_t)(nd->pad_left + nd->pad_right);
            if (ho_s <= 0 || wo_s <= 0) return RCRE_ERR_SHAPE_MISMATCH;
            size_t Ho = (size_t)ho_s, Wo = (size_t)wo_s;
            size_t sh[4] = { N, Co, Ho, Wo };
            res = rcre_tensor_create(sh, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* xd = (const float*)A->data;
            const float* wd = (const float*)sW->tensor.data;
            const float* bd = (sBias && sBias->tensor.data) ? (const float*)sBias->tensor.data : nullptr;
            float* od = (float*)res.data;
            memset(od, 0, res.numel * sizeof(float));
            for (size_t bi = 0; bi < N; ++bi) {
                for (size_t ci = 0; ci < Ci; ++ci) {
                    for (size_t hi = 0; hi < H; ++hi) {
                        for (size_t wi = 0; wi < W; ++wi) {
                            float xv = xd[((bi * Ci + ci) * H + hi) * W + wi];
                            if (xv == 0.0f) continue;
                            for (size_t co = 0; co < Co; ++co) {
                                for (size_t kh = 0; kh < kH; ++kh) {
                                    ptrdiff_t ho = (ptrdiff_t)(hi * (size_t)nd->stride_h + kh) - (ptrdiff_t)nd->pad_top;
                                    if (ho < 0 || ho >= (ptrdiff_t)Ho) continue;
                                    for (size_t kw = 0; kw < kW; ++kw) {
                                        ptrdiff_t wo = (ptrdiff_t)(wi * (size_t)nd->stride_w + kw) - (ptrdiff_t)nd->pad_left;
                                        if (wo < 0 || wo >= (ptrdiff_t)Wo) continue;
                                        od[((bi * Co + co) * Ho + (size_t)ho) * Wo + (size_t)wo] +=
                                            xv * wd[((ci * Co + co) * kH + kh) * kW + kw];
                                    }
                                }
                            }
                        }
                    }
                }
                if (bd) {
                    for (size_t co = 0; co < Co; ++co) {
                        float bv = bd[co];
                        float* row = od + (bi * Co + co) * Ho * Wo;
                        for (size_t i = 0; i < Ho * Wo; ++i) row[i] += bv;
                    }
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_MAXPOOL || nd->op == RCRE_ONNX_OP_AVGPOOL) {
            if (A->ndim != 4) return RCRE_ERR_SHAPE_MISMATCH;
            size_t N = A->shape[0], C = A->shape[1], H = A->shape[2], W = A->shape[3];
            size_t kH = (size_t)nd->kernel_h, kW = (size_t)nd->kernel_w;
            size_t sH = (size_t)nd->stride_h, sW = (size_t)nd->stride_w;
            size_t Ho = (H + (size_t)nd->pad_top + (size_t)nd->pad_bottom - kH) / sH + 1U;
            size_t Wo = (W + (size_t)nd->pad_left + (size_t)nd->pad_right - kW) / sW + 1U;
            size_t sh[4] = { N, C, Ho, Wo };
            res = rcre_tensor_create(sh, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* xd = (const float*)A->data;
            float* od = (float*)res.data;
            for (size_t nc = 0; nc < N * C; ++nc) {
                const float* xch = xd + nc * H * W;
                float* och = od + nc * Ho * Wo;
                for (size_t ho = 0; ho < Ho; ++ho) {
                    for (size_t wo = 0; wo < Wo; ++wo) {
                        if (nd->op == RCRE_ONNX_OP_MAXPOOL) {
                            float best = -FLT_MAX;
                            for (size_t kh = 0; kh < kH; ++kh) {
                                ptrdiff_t hi = (ptrdiff_t)(ho * sH + kh) - (ptrdiff_t)nd->pad_top;
                                if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                                for (size_t kw = 0; kw < kW; ++kw) {
                                    ptrdiff_t wi = (ptrdiff_t)(wo * sW + kw) - (ptrdiff_t)nd->pad_left;
                                    if (wi < 0 || wi >= (ptrdiff_t)W) continue;
                                    float v = xch[(size_t)hi * W + (size_t)wi];
                                    if (v > best) best = v;
                                }
                            }
                            och[ho * Wo + wo] = best;
                        } else {
                            float sum = 0.0f;
                            size_t cnt = 0;
                            for (size_t kh = 0; kh < kH; ++kh) {
                                ptrdiff_t hi = (ptrdiff_t)(ho * sH + kh) - (ptrdiff_t)nd->pad_top;
                                if (hi < 0 || hi >= (ptrdiff_t)H) continue;
                                for (size_t kw = 0; kw < kW; ++kw) {
                                    ptrdiff_t wi = (ptrdiff_t)(wo * sW + kw) - (ptrdiff_t)nd->pad_left;
                                    if (wi < 0 || wi >= (ptrdiff_t)W) continue;
                                    sum += xch[(size_t)hi * W + (size_t)wi];
                                    cnt++;
                                }
                            }
                            och[ho * Wo + wo] = cnt ? (sum / (float)cnt) : 0.0f;
                        }
                    }
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_GLOBAL_AVG_POOL) {
            if (A->ndim != 3 && A->ndim != 4) return RCRE_ERR_SHAPE_MISMATCH;
            size_t C_ch = (A->ndim == 4) ? A->shape[1] : A->shape[0];
            size_t H = (A->ndim == 4) ? A->shape[2] : A->shape[1];
            size_t W = (A->ndim == 4) ? A->shape[3] : A->shape[2];
            size_t sh[2] = { 1, C_ch };
            res = rcre_tensor_create(sh, 2, RCRE_DTYPE_F32, RCRE_LAYOUT_TABULAR, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* src = (const float*)A->data;
            float* dst = (float*)res.data;
            for (size_t c = 0; c < C_ch; ++c) {
                float s = 0.0f;
                for (size_t i = 0; i < H * W; ++i) s += src[c * (H * W) + i];
                dst[c] = s / (float)(H * W);
            }
        } else if (nd->op == RCRE_ONNX_OP_RESIZE) {
            if (A->ndim != 4) return RCRE_ERR_SHAPE_MISMATCH;
            size_t N = A->shape[0], C = A->shape[1], H = A->shape[2], W = A->shape[3];
            size_t Ho = H, Wo = W;
            const RCRE_ONNXSlot* sSizes = (nd->n_inputs >= 4 && nd->inputs[3][0]) ? onnx_find_slot(slots, n_slots, nd->inputs[3]) : nullptr;
            const RCRE_ONNXSlot* sScales = (nd->n_inputs >= 3 && nd->inputs[2][0]) ? onnx_find_slot(slots, n_slots, nd->inputs[2]) :
                                           (nd->n_inputs == 2 && nd->inputs[1][0]) ? onnx_find_slot(slots, n_slots, nd->inputs[1]) : nullptr;
            if (sSizes && sSizes->i64_data && sSizes->i64_len >= 4) {
                Ho = (size_t)sSizes->i64_data[2];
                Wo = (size_t)sSizes->i64_data[3];
            } else if (sScales && sScales->tensor.data && sScales->tensor.numel >= 4) {
                const float* sc = (const float*)sScales->tensor.data;
                Ho = (size_t)floorf((float)H * sc[2] + 1e-4f);
                Wo = (size_t)floorf((float)W * sc[3] + 1e-4f);
            }
            if (Ho == 0 || Wo == 0) return RCRE_ERR_SHAPE_MISMATCH;
            size_t sh[4] = { N, C, Ho, Wo };
            res = rcre_tensor_create(sh, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* xd = (const float*)A->data;
            float* od = (float*)res.data;
            bool is_linear = (strcmp(nd->mode, "linear") == 0);
            for (size_t ho = 0; ho < Ho; ++ho) {
                for (size_t wo = 0; wo < Wo; ++wo) {
                    if (is_linear) {
                        float sy = onnx_resize_coord(ho, H, Ho, nd->coord_mode);
                        float sx = onnx_resize_coord(wo, W, Wo, nd->coord_mode);
                        if (sy < 0.0f) sy = 0.0f;
                        if (sx < 0.0f) sx = 0.0f;
                        if (sy > (float)(H - 1U)) sy = (float)(H - 1U);
                        if (sx > (float)(W - 1U)) sx = (float)(W - 1U);
                        size_t y0 = (size_t)floorf(sy), x0 = (size_t)floorf(sx);
                        size_t y1 = (y0 + 1U < H) ? (y0 + 1U) : y0;
                        size_t x1 = (x0 + 1U < W) ? (x0 + 1U) : x0;
                        float wy = sy - (float)y0, wx = sx - (float)x0;
                        float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
                        float w10 = wy * (1.0f - wx), w11 = wy * wx;
                        for (size_t nc = 0; nc < N * C; ++nc) {
                            const float* xch = xd + nc * H * W;
                            od[nc * Ho * Wo + ho * Wo + wo] =
                                xch[y0 * W + x0] * w00 + xch[y0 * W + x1] * w01 +
                                xch[y1 * W + x0] * w10 + xch[y1 * W + x1] * w11;
                        }
                    } else {
                        size_t iy = (size_t)floorf((float)ho * (float)H / (float)Ho);
                        size_t ix = (size_t)floorf((float)wo * (float)W / (float)Wo);
                        if (iy >= H) iy = H - 1U;
                        if (ix >= W) ix = W - 1U;
                        for (size_t nc = 0; nc < N * C; ++nc) {
                            od[nc * Ho * Wo + ho * Wo + wo] = xd[nc * H * W + iy * W + ix];
                        }
                    }
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_CONCAT) {
            int ax = nd->axis;
            if (ax < 0) ax += (int)A->ndim;
            if (ax < 0 || ax >= (int)A->ndim) return RCRE_ERR_SHAPE_MISMATCH;
            size_t out_shape[4] = {0};
            for (uint8_t d = 0; d < A->ndim; ++d) out_shape[d] = A->shape[d];
            size_t total_ax = A->shape[ax];
            for (size_t k = 1; k < nd->n_inputs; ++k) {
                const RCRE_ONNXSlot* sK = onnx_find_slot(slots, n_slots, nd->inputs[k]);
                if (!sK || !sK->tensor.data || sK->tensor.ndim != A->ndim) return RCRE_ERR_SHAPE_MISMATCH;
                total_ax += sK->tensor.shape[ax];
            }
            out_shape[ax] = total_ax;
            res = rcre_tensor_create(out_shape, A->ndim, RCRE_DTYPE_F32, A->layout, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            size_t outer = 1, inner = 1;
            for (int d = 0; d < ax; ++d) outer *= out_shape[d];
            for (int d = ax + 1; d < (int)A->ndim; ++d) inner *= out_shape[d];
            float* od = (float*)res.data;
            size_t ax_off = 0;
            for (size_t k = 0; k < nd->n_inputs; ++k) {
                const RCRE_ONNXSlot* sT = onnx_find_slot(slots, n_slots, nd->inputs[k]);
                if (!sT || !sT->tensor.data) return RCRE_ERR_IO;
                const RCRE_Tensor* T = &sT->tensor;
                size_t len_k = T->shape[ax] * inner;
                const float* td = (const float*)T->data;
                for (size_t o = 0; o < outer; ++o) {
                    memcpy(od + (o * total_ax + ax_off) * inner, td + o * len_k, len_k * sizeof(float));
                }
                ax_off += T->shape[ax];
            }
        } else if (nd->op == RCRE_ONNX_OP_GROUP_NORM) {
            if (A->ndim != 4 || nd->n_inputs < 3) return RCRE_ERR_SHAPE_MISMATCH;
            const RCRE_ONNXSlot* sG = onnx_find_slot(slots, n_slots, nd->inputs[1]);
            const RCRE_ONNXSlot* sB = onnx_find_slot(slots, n_slots, nd->inputs[2]);
            if (!sG || !sG->tensor.data || !sB || !sB->tensor.data) return RCRE_ERR_IO;
            const RCRE_Tensor* gamma = &sG->tensor;
            const RCRE_Tensor* beta  = &sB->tensor;
            size_t N = A->shape[0], C = A->shape[1], H = A->shape[2], W = A->shape[3];
            size_t G = (size_t)(nd->num_groups > 0 ? nd->num_groups : 1);
            if (G == 0 || (C % G) != 0) return RCRE_ERR_SHAPE_MISMATCH;
            size_t cpg = C / G, HW = H * W, gsize = cpg * HW;
            bool per_group_scale = (gamma->numel == G);
            res = rcre_tensor_create(A->shape, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* xd = (const float*)A->data;
            const float* gd = (const float*)gamma->data;
            const float* bd = (const float*)beta->data;
            float* od = (float*)res.data;
            float eps = nd->eps;
            for (size_t bi = 0; bi < N; ++bi) {
                for (size_t gr = 0; gr < G; ++gr) {
                    const float* x_g = xd + (bi * G + gr) * gsize;
                    float* o_g = od + (bi * G + gr) * gsize;
                    double mean = 0.0;
                    for (size_t i = 0; i < gsize; ++i) mean += (double)x_g[i];
                    mean /= (double)gsize;
                    double var = 0.0;
                    for (size_t i = 0; i < gsize; ++i) {
                        double d = (double)x_g[i] - mean;
                        var += d * d;
                    }
                    var /= (double)gsize;
                    float inv_std = 1.0f / sqrtf((float)var + eps);
                    for (size_t c = 0; c < cpg; ++c) {
                        size_t abs_c = gr * cpg + c;
                        float gv = per_group_scale ? gd[gr] : gd[abs_c];
                        float bv = per_group_scale ? bd[gr] : bd[abs_c];
                        for (size_t i = 0; i < HW; ++i) {
                            float norm = (x_g[c * HW + i] - (float)mean) * inv_std;
                            o_g[c * HW + i] = norm * gv + bv;
                        }
                    }
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_BATCH_NORM) {
            if (A->ndim != 4 || nd->n_inputs < 5) return RCRE_ERR_SHAPE_MISMATCH;
            const RCRE_ONNXSlot* sSc = onnx_find_slot(slots, n_slots, nd->inputs[1]);
            const RCRE_ONNXSlot* sBi = onnx_find_slot(slots, n_slots, nd->inputs[2]);
            const RCRE_ONNXSlot* sMe = onnx_find_slot(slots, n_slots, nd->inputs[3]);
            const RCRE_ONNXSlot* sVa = onnx_find_slot(slots, n_slots, nd->inputs[4]);
            if (!sSc || !sBi || !sMe || !sVa ||
                !sSc->tensor.data || !sBi->tensor.data || !sMe->tensor.data || !sVa->tensor.data) {
                return RCRE_ERR_IO;
            }
            const float* scale = (const float*)sSc->tensor.data;
            const float* bias  = (const float*)sBi->tensor.data;
            const float* mean  = (const float*)sMe->tensor.data;
            const float* var   = (const float*)sVa->tensor.data;
            size_t N = A->shape[0], C = A->shape[1], HW = A->shape[2] * A->shape[3];
            res = rcre_tensor_create(A->shape, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* xd = (const float*)A->data;
            float* od = (float*)res.data;
            memset(od, 0, res.numel * sizeof(float));
            for (size_t bi = 0; bi < N; ++bi) {
                for (size_t c = 0; c < C; ++c) {
                    float inv_std = 1.0f / sqrtf(var[c] + nd->eps);
                    float a = scale[c] * inv_std;
                    float b = bias[c] - mean[c] * a;
                    const float* xch = xd + (bi * C + c) * HW;
                    float* och = od + (bi * C + c) * HW;
                    for (size_t i = 0; i < HW; ++i) och[i] = xch[i] * a + b;
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_INSTANCE_NORM) {
            if (A->ndim != 4 || nd->n_inputs < 3) return RCRE_ERR_SHAPE_MISMATCH;
            const RCRE_ONNXSlot* sSc = onnx_find_slot(slots, n_slots, nd->inputs[1]);
            const RCRE_ONNXSlot* sBi = onnx_find_slot(slots, n_slots, nd->inputs[2]);
            if (!sSc || !sBi || !sSc->tensor.data || !sBi->tensor.data) return RCRE_ERR_IO;
            const float* scale = (const float*)sSc->tensor.data;
            const float* bias  = (const float*)sBi->tensor.data;
            size_t N = A->shape[0], C = A->shape[1], HW = A->shape[2] * A->shape[3];
            res = rcre_tensor_create(A->shape, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            const float* xd = (const float*)A->data;
            float* od = (float*)res.data;
            memset(od, 0, res.numel * sizeof(float));
            for (size_t bi = 0; bi < N; ++bi) {
                for (size_t c = 0; c < C; ++c) {
                    const float* xch = xd + (bi * C + c) * HW;
                    float* och = od + (bi * C + c) * HW;
                    double m = 0.0;
                    for (size_t i = 0; i < HW; ++i) m += (double)xch[i];
                    m /= (double)HW;
                    double v = 0.0;
                    for (size_t i = 0; i < HW; ++i) { double d = (double)xch[i] - m; v += d * d; }
                    v /= (double)HW;
                    float inv_s = 1.0f / sqrtf((float)v + nd->eps);
                    for (size_t i = 0; i < HW; ++i) och[i] = ((xch[i] - (float)m) * inv_s) * scale[c] + bias[c];
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_SLICE) {
            if (nd->n_inputs < 3) return RCRE_ERR_SHAPE_MISMATCH;
            const RCRE_ONNXSlot* sSt = onnx_find_slot(slots, n_slots, nd->inputs[1]);
            const RCRE_ONNXSlot* sEn = onnx_find_slot(slots, n_slots, nd->inputs[2]);
            const RCRE_ONNXSlot* sAx = (nd->n_inputs >= 4 && nd->inputs[3][0]) ? onnx_find_slot(slots, n_slots, nd->inputs[3]) : nullptr;
            if (!sSt || !sSt->i64_data || !sEn || !sEn->i64_data) return RCRE_ERR_IO;
            size_t starts[4] = {0}, ends[4] = {0};
            for (uint8_t d = 0; d < A->ndim; ++d) { starts[d] = 0; ends[d] = A->shape[d]; }
            for (size_t k = 0; k < sSt->i64_len && k < sEn->i64_len; ++k) {
                int ax = (sAx && sAx->i64_data && k < sAx->i64_len) ? (int)sAx->i64_data[k] : (int)k;
                if (ax < 0) ax += (int)A->ndim;
                if (ax < 0 || ax >= (int)A->ndim) continue;
                int64_t dim = (int64_t)A->shape[ax];
                int64_t st = sSt->i64_data[k], en = sEn->i64_data[k];
                if (st < 0) st += dim;
                if (en < 0) en += dim;
                if (st < 0) st = 0;
                if (st > dim) st = dim;
                if (en < st) en = st;
                if (en > dim) en = dim;
                starts[ax] = (size_t)st;
                ends[ax] = (size_t)en;
            }
            if (A->ndim != 4) {
                res = rcre_tensor_slice(A, starts, ends);
            } else {
                size_t sh[4] = { ends[0] - starts[0], ends[1] - starts[1], ends[2] - starts[2], ends[3] - starts[3] };
                res = rcre_tensor_create(sh, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
                if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
                const float* xd = (const float*)A->data;
                float* od = (float*)res.data;
                for (size_t bi = 0; bi < sh[0]; ++bi) {
                    for (size_t c = 0; c < sh[1]; ++c) {
                        for (size_t y = 0; y < sh[2]; ++y) {
                            memcpy(od + ((bi * sh[1] + c) * sh[2] + y) * sh[3],
                                   xd + (((bi + starts[0]) * A->shape[1] + (c + starts[1])) * A->shape[2] + (y + starts[2])) * A->shape[3] + starts[3],
                                   sh[3] * sizeof(float));
                        }
                    }
                }
            }
        } else if (nd->op == RCRE_ONNX_OP_PAD) {
            if (A->ndim != 4 || nd->n_inputs < 2) return RCRE_ERR_SHAPE_MISMATCH;
            const RCRE_ONNXSlot* sPads = onnx_find_slot(slots, n_slots, nd->inputs[1]);
            if (!sPads || !sPads->i64_data || sPads->i64_len < 8) return RCRE_ERR_IO;
            float pval = 0.0f;
            if (nd->n_inputs >= 3 && nd->inputs[2][0]) {
                const RCRE_ONNXSlot* sv = onnx_find_slot(slots, n_slots, nd->inputs[2]);
                if (sv && sv->tensor.data) pval = ((const float*)sv->tensor.data)[0];
            }
            size_t pt = (size_t)sPads->i64_data[2], pl = (size_t)sPads->i64_data[3];
            size_t pb = (size_t)sPads->i64_data[6], pr = (size_t)sPads->i64_data[7];
            size_t N = A->shape[0], C = A->shape[1], H = A->shape[2], W = A->shape[3];
            size_t Ho = H + pt + pb, Wo = W + pl + pr;
            size_t sh[4] = { N, C, Ho, Wo };
            res = rcre_tensor_create(sh, 4, RCRE_DTYPE_F32, RCRE_LAYOUT_CHW, arena);
            if (!res.data) return RCRE_ERR_OUT_OF_MEMORY;
            float* od = (float*)res.data;
            if (pval != 0.0f) {
                for (size_t i = 0; i < res.numel; ++i) od[i] = pval;
            } else {
                memset(od, 0, res.numel * sizeof(float));
            }
            const float* xd = (const float*)A->data;
            for (size_t nc = 0; nc < N * C; ++nc) {
                for (size_t y = 0; y < H; ++y) {
                    memcpy(od + nc * Ho * Wo + (y + pt) * Wo + pl, xd + nc * H * W + y * W, W * sizeof(float));
                }
            }
        } else {
            return RCRE_ERR_UNSUPPORTED_OP;
        }

        out_sl.tensor = res;
        slots[n_slots++] = out_sl;
    }

    const RCRE_ONNXSlot* out_slot = onnx_find_slot(slots, n_slots, model->output_name);
    if (!out_slot || !out_slot->tensor.data) return RCRE_ERR_IO;
    *output = out_slot->tensor;
    return RCRE_OK;
}

typedef struct {
    uint8_t* buf;
    size_t   pos;
    size_t   cap;
} RCRE_PBEnc;

static void onnx_enc_varint(RCRE_PBEnc* e, uint64_t v) {
    do {
        uint8_t b = (uint8_t)(v & 0x7FU);
        v >>= 7U;
        if (v != 0) b |= 0x80U;
        if (e->pos < e->cap) e->buf[e->pos] = b;
        e->pos++;
    } while (v != 0);
}

static void onnx_enc_bytes(RCRE_PBEnc* e, uint32_t field, const void* data, size_t len) {
    onnx_enc_varint(e, ((uint64_t)field << 3U) | 2U);
    onnx_enc_varint(e, (uint64_t)len);
    if (e->pos + len <= e->cap && len > 0) memcpy(e->buf + e->pos, data, len);
    e->pos += len;
}

static void onnx_enc_tensor(uint8_t* tmp, size_t* out_len, const char* name,
                            const float* w, size_t d0, size_t d1, uint8_t ndim) {
    RCRE_PBEnc e = { tmp, 0, 8192 };
    onnx_enc_varint(&e, (1ULL << 3) | 0ULL); onnx_enc_varint(&e, (uint64_t)d0);
    if (ndim == 2) {
        onnx_enc_varint(&e, (1ULL << 3) | 0ULL); onnx_enc_varint(&e, (uint64_t)d1);
    }
    onnx_enc_bytes(&e, 8, name, strlen(name));
    size_t n = (ndim == 2) ? (d0 * d1) : d0;
    onnx_enc_bytes(&e, 9, w, n * sizeof(float));
    *out_len = e.pos;
}

RCRE_NODISCARD size_t rcre_onnx_build_mlp_protobuf(
    uint8_t* dst,
    size_t max_bytes,
    const float* w1, const float* b1, size_t in_dim, size_t hid_dim,
    const float* w2, const float* b2, size_t out_dim
) {
    uint8_t gbuf[16384];
    RCRE_PBEnc g = { gbuf, 0, sizeof(gbuf) };

    uint8_t sub[8192];
    size_t slen = 0;

    /* Node 1: Gemm(x, w1, b1) -> h0 (transB=0) */
    {
        RCRE_PBEnc n = { sub, 0, sizeof(sub) };
        onnx_enc_bytes(&n, 1, "x", 1);
        onnx_enc_bytes(&n, 1, "w1", 2);
        onnx_enc_bytes(&n, 1, "b1", 2);
        onnx_enc_bytes(&n, 2, "h0", 2);
        onnx_enc_bytes(&n, 4, "Gemm", 4);
        uint8_t attr[32];
        RCRE_PBEnc a = { attr, 0, sizeof(attr) };
        onnx_enc_bytes(&a, 1, "transB", 6);
        onnx_enc_varint(&a, (3ULL << 3) | 0ULL); onnx_enc_varint(&a, 0ULL);
        onnx_enc_bytes(&n, 5, attr, a.pos);
        onnx_enc_bytes(&g, 1, sub, n.pos);
    }
    /* Node 2: Relu(h0) -> h1 */
    {
        RCRE_PBEnc n = { sub, 0, sizeof(sub) };
        onnx_enc_bytes(&n, 1, "h0", 2);
        onnx_enc_bytes(&n, 2, "h1", 2);
        onnx_enc_bytes(&n, 4, "Relu", 4);
        onnx_enc_bytes(&g, 1, sub, n.pos);
    }
    /* Node 3: Gemm(h1, w2, b2) -> y (transB=0) */
    {
        RCRE_PBEnc n = { sub, 0, sizeof(sub) };
        onnx_enc_bytes(&n, 1, "h1", 2);
        onnx_enc_bytes(&n, 1, "w2", 2);
        onnx_enc_bytes(&n, 1, "b2", 2);
        onnx_enc_bytes(&n, 2, "y", 1);
        onnx_enc_bytes(&n, 4, "Gemm", 4);
        uint8_t attr[32];
        RCRE_PBEnc a = { attr, 0, sizeof(attr) };
        onnx_enc_bytes(&a, 1, "transB", 6);
        onnx_enc_varint(&a, (3ULL << 3) | 0ULL); onnx_enc_varint(&a, 0ULL);
        onnx_enc_bytes(&n, 5, attr, a.pos);
        onnx_enc_bytes(&g, 1, sub, n.pos);
    }

    onnx_enc_tensor(sub, &slen, "w1", w1, in_dim, hid_dim, 2); onnx_enc_bytes(&g, 5, sub, slen);
    onnx_enc_tensor(sub, &slen, "b1", b1, hid_dim, 1, 1);     onnx_enc_bytes(&g, 5, sub, slen);
    onnx_enc_tensor(sub, &slen, "w2", w2, hid_dim, out_dim, 2); onnx_enc_bytes(&g, 5, sub, slen);
    onnx_enc_tensor(sub, &slen, "b2", b2, out_dim, 1, 1);     onnx_enc_bytes(&g, 5, sub, slen);

    /* input "x", output "y" */
    {
        RCRE_PBEnc v = { sub, 0, sizeof(sub) };
        onnx_enc_bytes(&v, 1, "x", 1);
        onnx_enc_bytes(&g, 11, sub, v.pos);
    }
    {
        RCRE_PBEnc v = { sub, 0, sizeof(sub) };
        onnx_enc_bytes(&v, 1, "y", 1);
        onnx_enc_bytes(&g, 12, sub, v.pos);
    }

    RCRE_PBEnc m = { dst, 0, max_bytes };
    onnx_enc_bytes(&m, 7, gbuf, g.pos);
    return (m.pos <= max_bytes) ? m.pos : 0;
}
