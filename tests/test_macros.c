/**
 * @file test_macros.c
 * @brief Unit tests for RCRE macro infrastructure (X-macros, typed arena,
 *        early-return helpers, slice literals, shape helpers, profiling
 *        compile-out macros, debug assert, precision-templated reductions,
 *        and DLPack/Arrow dtype round-trips).
 */

#include "test_framework.h"
#include "rcre.h"
#include "rcre_io.h"
#include "rcre_prof.h"

#include <stdint.h>
#include <string.h>

static int s_eval_count = 0;

static int bump_and_return(int val) {
    s_eval_count++;
    return val;
}

static size_t bump_and_return_sz(size_t val) {
    s_eval_count++;
    return val;
}

static int helper_try_ok(void) {
    RCRE_TRY(bump_and_return(RCRE_OK));
    return 42;
}

static int helper_try_err(void) {
    RCRE_TRY(bump_and_return(RCRE_ERR_TIMEOUT));
    return 42;
}

static int helper_try_goto(int rc_in, int* cleaned) {
    int rc = RCRE_OK;
    *cleaned = 0;
    RCRE_TRY_GOTO(bump_and_return(rc_in), rc, cleanup);
    return RCRE_OK;
cleanup:
    *cleaned = 1;
    return rc;
}

static int helper_check_arg(int cond) {
    RCRE_CHECK_ARG(cond);
    return RCRE_OK;
}

static int helper_check_oom(const void* p) {
    RCRE_CHECK_OOM(p);
    return RCRE_OK;
}

static void test_status_xmacro(void) {
    ASSERT_STR_EQ("OK", rcre_status_str(RCRE_OK));
    ASSERT_STR_EQ("Invalid argument", rcre_status_str(RCRE_ERR_INVALID_ARG));
    ASSERT_STR_EQ("Out of memory", rcre_status_str(RCRE_ERR_OUT_OF_MEMORY));
    ASSERT_STR_EQ("Shape mismatch", rcre_status_str(RCRE_ERR_SHAPE_MISMATCH));
    ASSERT_STR_EQ("Unsupported operation", rcre_status_str(RCRE_ERR_UNSUPPORTED_OP));
    ASSERT_STR_EQ("Timeout", rcre_status_str(RCRE_ERR_TIMEOUT));
    ASSERT_STR_EQ("I/O error", rcre_status_str(RCRE_ERR_IO));
    ASSERT_STR_EQ("Unknown error", rcre_status_str((RCRE_Status)-999));
}

static void test_dtype_xmacro_parity(void) {
    ASSERT_UINT_EQ(9U, (uint64_t)RCRE_DTYPE_COUNT);
    for (int i = 0; i < (int)RCRE_DTYPE_COUNT; ++i) {
        RCRE_DType dt = (RCRE_DType)i;
        ASSERT_UINT_EQ(rcre_dtype_size(dt), RCRE_DTYPE_SIZE(dt));
        ASSERT_TRUE(RCRE_DTYPE_SIZE(dt) > 0U);
    }
    ASSERT_UINT_EQ(0U, RCRE_DTYPE_SIZE((RCRE_DType)99));
    ASSERT_UINT_EQ(0U, rcre_dtype_size((RCRE_DType)-1));
}

static void test_arena_push_macros(void) {
    uint8_t backing[1024];
    RCRE_Arena arena;
    ASSERT_INT_EQ(RCRE_OK, rcre_arena_from_buffer(&arena, backing, sizeof(backing)));

    int* single = RCRE_ARENA_PUSH(&arena, int);
    ASSERT_NOT_NULL(single);
    ASSERT_UINT_EQ(0U, (uintptr_t)single % RCRE_ALIGNOF(int));
    *single = 123;

    s_eval_count = 0;
    float* arr = RCRE_ARENA_PUSH_ARRAY(&arena, float, bump_and_return_sz(16U));
    ASSERT_NOT_NULL(arr);
    ASSERT_INT_EQ(1, s_eval_count);
    ASSERT_UINT_EQ(0U, (uintptr_t)arr % RCRE_ALIGNOF(float));

    double* aligned = RCRE_ARENA_PUSH_ALIGNED(&arena, double, 4U, 64U);
    ASSERT_NOT_NULL(aligned);
    ASSERT_UINT_EQ(0U, (uintptr_t)aligned % 64U);

    /* Overflow protection: SIZE_MAX / sizeof(double) + 1 must return NULL */
    double* overflow = RCRE_ARENA_PUSH_ARRAY(&arena, double, (SIZE_MAX / sizeof(double)) + 1U);
    ASSERT_NULL(overflow);

    /* Out-of-capacity returns NULL */
    uint8_t* too_big = RCRE_ARENA_PUSH_ARRAY(&arena, uint8_t, 4096U);
    ASSERT_NULL(too_big);
    ASSERT_TRUE(arena.high_watermark <= sizeof(backing));
}

static void test_error_flow_macros(void) {
    s_eval_count = 0;
    ASSERT_INT_EQ(42, helper_try_ok());
    ASSERT_INT_EQ(1, s_eval_count);

    s_eval_count = 0;
    ASSERT_INT_EQ(RCRE_ERR_TIMEOUT, helper_try_err());
    ASSERT_INT_EQ(1, s_eval_count);

    int cleaned = 0;
    s_eval_count = 0;
    ASSERT_INT_EQ(RCRE_OK, helper_try_goto(RCRE_OK, &cleaned));
    ASSERT_INT_EQ(0, cleaned);
    ASSERT_INT_EQ(1, s_eval_count);

    s_eval_count = 0;
    ASSERT_INT_EQ(RCRE_ERR_IO, helper_try_goto(RCRE_ERR_IO, &cleaned));
    ASSERT_INT_EQ(1, cleaned);
    ASSERT_INT_EQ(1, s_eval_count);

    ASSERT_INT_EQ(RCRE_OK, helper_check_arg(1));
    ASSERT_INT_EQ(RCRE_ERR_INVALID_ARG, helper_check_arg(0));
    int dummy = 0;
    ASSERT_INT_EQ(RCRE_OK, helper_check_oom(&dummy));
    ASSERT_INT_EQ(RCRE_ERR_OUT_OF_MEMORY, helper_check_oom(NULL));
}

static void test_slice_array_shape_macros(void) {
    int vals[5] = { 1, 2, 3, 4, 5 };
    ASSERT_UINT_EQ(5U, RCRE_ARRAY_LEN(vals));

    RCRE_Slice lit = RCRE_SLICE_LIT("F32");
    ASSERT_UINT_EQ(3U, lit.len);
    ASSERT_TRUE(RCRE_SLICE_EQ_LIT(lit, "F32"));
    ASSERT_FALSE(RCRE_SLICE_EQ_LIT(lit, "F64"));

    RCRE_Slice empty = RCRE_SLICE_LIT("");
    ASSERT_UINT_EQ(0U, empty.len);
    ASSERT_NULL(empty.data);

    uint8_t backing[4096];
    RCRE_Arena arena;
    ASSERT_INT_EQ(RCRE_OK, rcre_arena_from_buffer(&arena, backing, sizeof(backing)));
    RCRE_Tensor t = RCRE_TENSOR_CREATE_SHAPE(RCRE_DTYPE_F32, RCRE_LAYOUT_HWC, &arena, 2, 3, 4);
    ASSERT_NOT_NULL(t.data);
    ASSERT_UINT_EQ(3U, t.ndim);
    ASSERT_UINT_EQ(2U, t.shape[0]);
    ASSERT_UINT_EQ(3U, t.shape[1]);
    ASSERT_UINT_EQ(4U, t.shape[2]);
    ASSERT_UINT_EQ(24U, t.numel);

    /* Ensure debug assert macro is a valid statement in all builds */
    RCRE_DEBUG_ASSERT(t.numel == 24U);
    RCRE_PROF_GLOBAL_BEGIN("macro_test", pz);
    RCRE_PROF_GLOBAL_IO(false, 64U);
    RCRE_PROF_GLOBAL_END(pz);
}

static void test_neumaier_templated_and_io_roundtrip(void) {
    float xf[4] = { 1.0f, 1e-7f, -1.0f, 1e-7f };
    double xd[4] = { 1.0, 1e-15, -1.0, 1e-15 };
    ASSERT_FLOAT_NEAR(2e-7f, rcre_sum_neumaier_f32(xf, 4), 1e-12f);
    ASSERT_DOUBLE_NEAR(2e-15, rcre_sum_neumaier_f64(xd, 4), 1e-22);

    float yf[4] = { 1.0f, 2.0f, 1.0f, 3.0f };
    double yd[4] = { 1.0, 2.0, 1.0, 3.0 };
    ASSERT_FLOAT_NEAR(5e-7f, rcre_dot_neumaier_f32(xf, yf, 4), 1e-12f);
    ASSERT_DOUBLE_NEAR(5e-15, rcre_dot_neumaier_f64(xd, yd, 4), 1e-22);

    RCRE_Arena* data_arena = rcre_arena_create(4096);
    RCRE_Arena* meta_arena = rcre_arena_create(4096);
    ASSERT_NOT_NULL(data_arena);
    ASSERT_NOT_NULL(meta_arena);

    const RCRE_DType numeric_dtypes[] = {
        RCRE_DTYPE_U8, RCRE_DTYPE_I8, RCRE_DTYPE_F16, RCRE_DTYPE_BF16,
        RCRE_DTYPE_I32, RCRE_DTYPE_I64, RCRE_DTYPE_F32, RCRE_DTYPE_F64
    };
    for (size_t i = 0; i < RCRE_ARRAY_LEN(numeric_dtypes); ++i) {
        rcre_arena_reset(data_arena);
        rcre_arena_reset(meta_arena);
        RCRE_Tensor t = RCRE_TENSOR_CREATE_SHAPE(numeric_dtypes[i], RCRE_LAYOUT_TABULAR, data_arena, 8);
        ASSERT_NOT_NULL(t.data);

        RCRE_DLTensor dl;
        RCRE_Tensor dl_view;
        ASSERT_INT_EQ(RCRE_OK, rcre_io_to_dlpack(&t, meta_arena, &dl));
        ASSERT_INT_EQ(RCRE_OK, rcre_io_from_dlpack(&dl, &dl_view));
        ASSERT_INT_EQ((int)numeric_dtypes[i], (int)dl_view.dtype);
        ASSERT_UINT_EQ(8U, dl_view.numel);

        RCRE_ArrowSchema schema;
        RCRE_ArrowArray array;
        RCRE_Tensor ar_view;
        ASSERT_INT_EQ(RCRE_OK, rcre_io_to_arrow(&t, meta_arena, &schema, &array));
        ASSERT_INT_EQ(RCRE_OK, rcre_io_from_arrow(&schema, &array, &ar_view));
        ASSERT_INT_EQ((int)numeric_dtypes[i], (int)ar_view.dtype);
        ASSERT_UINT_EQ(8U, ar_view.numel);
    }

    /* RCRE_DTYPE_STR_ID must be rejected by both DLPack and Arrow */
    RCRE_Tensor str_t = RCRE_TENSOR_CREATE_SHAPE(RCRE_DTYPE_STR_ID, RCRE_LAYOUT_TABULAR, data_arena, 4);
    RCRE_DLTensor dl;
    RCRE_ArrowSchema schema;
    RCRE_ArrowArray array;
    ASSERT_INT_EQ(RCRE_ERR_UNSUPPORTED_OP, rcre_io_to_dlpack(&str_t, meta_arena, &dl));
    ASSERT_INT_EQ(RCRE_ERR_UNSUPPORTED_OP, rcre_io_to_arrow(&str_t, meta_arena, &schema, &array));

    rcre_arena_destroy(meta_arena);
    rcre_arena_destroy(data_arena);
}

int main(void) {
    test_suite_begin("RCRE Macro Infrastructure Suite");
    TEST_RUN(test_status_xmacro);
    TEST_RUN(test_dtype_xmacro_parity);
    TEST_RUN(test_arena_push_macros);
    TEST_RUN(test_error_flow_macros);
    TEST_RUN(test_slice_array_shape_macros);
    TEST_RUN(test_neumaier_templated_and_io_roundtrip);
    return test_suite_report();
}
