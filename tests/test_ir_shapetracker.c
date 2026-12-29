/**
 * @file test_ir_shapetracker.c
 * @brief Unit tests for multi-view algebraic RCRE_ShapeTracker.
 */

#include "rcre_ir.h"
#include "test_framework.h"

static void test_st_contiguous_and_reshape(void) {
    size_t s2[2] = {3, 4};
    RCRE_ShapeTracker st;
    ASSERT_INT_EQ(RCRE_OK, rcre_st_from_shape(&st, s2, 2));
    ASSERT_TRUE(rcre_st_is_contiguous(&st));
    ASSERT_UINT_EQ(12, rcre_st_numel(&st));
    ASSERT_UINT_EQ(2, rcre_st_ndim(&st));

    size_t s3[3] = {2, 2, 3};
    RCRE_ShapeTracker st3;
    ASSERT_INT_EQ(RCRE_OK, rcre_st_reshape(&st, s3, 3, &st3));
    ASSERT_TRUE(rcre_st_is_contiguous(&st3));
    ASSERT_UINT_EQ(1, st3.num_views);
    for (size_t i = 0; i < 12; ++i) {
        ptrdiff_t idx = -1;
        ASSERT_TRUE(rcre_st_eval_index(&st3, i, &idx));
        ASSERT_INT_EQ((int)i, (int)idx);
    }

    size_t bad[2] = {5, 5};
    ASSERT_INT_EQ(RCRE_ERR_SHAPE_MISMATCH, rcre_st_reshape(&st, bad, 2, &st3));
}

static void test_st_permute_and_noncontig_reshape(void) {
    size_t s2[2] = {2, 3};
    RCRE_ShapeTracker st, tp, rs;
    ASSERT_INT_EQ(RCRE_OK, rcre_st_from_shape(&st, s2, 2));
    uint8_t ord[2] = {1, 0};
    ASSERT_INT_EQ(RCRE_OK, rcre_st_permute(&st, ord, &tp));
    ASSERT_FALSE(rcre_st_is_contiguous(&tp));
    ASSERT_UINT_EQ(3, rcre_st_shape(&tp)[0]);
    ASSERT_UINT_EQ(2, rcre_st_shape(&tp)[1]);

    /* Materialized transpose of [[0,1,2],[3,4,5]] is [[0,3],[1,4],[2,5]] */
    const int expected[6] = {0, 3, 1, 4, 2, 5};
    for (size_t i = 0; i < 6; ++i) {
        ptrdiff_t idx = -1;
        ASSERT_TRUE(rcre_st_eval_index(&tp, i, &idx));
        ASSERT_INT_EQ(expected[i], (int)idx);
    }

    /* Non-contiguous reshape pushes a second view seamlessly */
    size_t s1[1] = {6};
    ASSERT_INT_EQ(RCRE_OK, rcre_st_reshape(&tp, s1, 1, &rs));
    ASSERT_TRUE(rs.num_views == 2);
    for (size_t i = 0; i < 6; ++i) {
        ptrdiff_t idx = -1;
        ASSERT_TRUE(rcre_st_eval_index(&rs, i, &idx));
        ASSERT_INT_EQ(expected[i], (int)idx);
    }
}

static void test_st_expand_pad_shrink_flip(void) {
    size_t s2[2] = {2, 3};
    RCRE_ShapeTracker st, exp_st, pad_st, shr_st, flp_st;
    ASSERT_INT_EQ(RCRE_OK, rcre_st_from_shape(&st, s2, 2));

    /* Expand [2,3] -> [2,2,3] */
    size_t t3[3] = {2, 2, 3};
    ASSERT_INT_EQ(RCRE_OK, rcre_st_expand(&st, t3, 3, &exp_st));
    ASSERT_UINT_EQ(12, rcre_st_numel(&exp_st));
    for (size_t b = 0; b < 2; ++b) {
        for (size_t i = 0; i < 6; ++i) {
            ptrdiff_t idx = -1;
            ASSERT_TRUE(rcre_st_eval_index(&exp_st, b * 6 + i, &idx));
            ASSERT_INT_EQ((int)i, (int)idx);
        }
    }

    /* Pad [2,3] with before=(1,1), after=(0,1) -> [3,5] */
    size_t pb[2] = {1, 1}, pa[2] = {0, 1};
    ASSERT_INT_EQ(RCRE_OK, rcre_st_pad(&st, pb, pa, &pad_st));
    ASSERT_TRUE(rcre_st_has_mask(&pad_st));
    ASSERT_UINT_EQ(3, rcre_st_shape(&pad_st)[0]);
    ASSERT_UINT_EQ(5, rcre_st_shape(&pad_st)[1]);
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 5; ++c) {
            size_t coords[2] = {r, c};
            ptrdiff_t idx = -1;
            bool valid = rcre_st_eval_coords(&pad_st, coords, &idx);
            if (r >= 1 && c >= 1 && c < 4) {
                ASSERT_TRUE(valid);
                ASSERT_INT_EQ((int)((r - 1) * 3 + (c - 1)), (int)idx);
            } else {
                ASSERT_FALSE(valid);
            }
        }
    }

    /* Shrink back recovers exact unpadded coordinates */
    size_t ss[2] = {1, 1}, se[2] = {3, 4};
    ASSERT_INT_EQ(RCRE_OK, rcre_st_shrink(&pad_st, ss, se, &shr_st));
    ASSERT_FALSE(rcre_st_has_mask(&shr_st));
    for (size_t i = 0; i < 6; ++i) {
        ptrdiff_t idx = -1;
        ASSERT_TRUE(rcre_st_eval_index(&shr_st, i, &idx));
        ASSERT_INT_EQ((int)i, (int)idx);
    }

    /* Flip axis 1: [[2,1,0],[5,4,3]] */
    bool axes[2] = {false, true};
    ASSERT_INT_EQ(RCRE_OK, rcre_st_flip(&shr_st, axes, &flp_st));
    const int flipped[6] = {2, 1, 0, 5, 4, 3};
    for (size_t i = 0; i < 6; ++i) {
        ptrdiff_t idx = -1;
        ASSERT_TRUE(rcre_st_eval_index(&flp_st, i, &idx));
        ASSERT_INT_EQ(flipped[i], (int)idx);
    }
}

static void test_st_8d_and_multiview_stack(void) {
    size_t s8[8] = {1, 2, 1, 2, 1, 2, 1, 2};
    RCRE_ShapeTracker st;
    ASSERT_INT_EQ(RCRE_OK, rcre_st_from_shape(&st, s8, 8));
    ASSERT_UINT_EQ(16, rcre_st_numel(&st));
    ptrdiff_t last_idx = -1;
    ASSERT_TRUE(rcre_st_eval_index(&st, 15, &last_idx));
    ASSERT_INT_EQ(15, (int)last_idx);

    /* Chain pad -> permute -> flip -> reshape (non-contiguous stacked views) */
    size_t s2[2] = {2, 2};
    RCRE_ShapeTracker a, b, c, d, e;
    ASSERT_INT_EQ(RCRE_OK, rcre_st_from_shape(&a, s2, 2));
    ASSERT_INT_EQ(RCRE_OK, rcre_st_pad(&a, (size_t[2]){0, 1}, (size_t[2]){0, 0}, &b));
    ASSERT_INT_EQ(RCRE_OK, rcre_st_permute(&b, (uint8_t[2]){1, 0}, &c));
    ASSERT_INT_EQ(RCRE_OK, rcre_st_flip(&c, (bool[2]){true, false}, &d));
    ASSERT_INT_EQ(RCRE_OK, rcre_st_reshape(&d, (size_t[1]){6}, 1, &e));
    ASSERT_TRUE(e.num_views <= RCRE_MAX_VIEWS);
    ASSERT_UINT_EQ(6, rcre_st_numel(&e));

    /* Expected: pad->[[_,0,1],[_,2,3]], permute->[[_,_],[0,2],[1,3]], flip0->[[1,3],[0,2],[_,_]] */
    const int want_valid[6] = {1, 1, 1, 1, 0, 0};
    const int want_idx[6]   = {1, 3, 0, 2, 0, 0};
    for (size_t i = 0; i < 6; ++i) {
        ptrdiff_t idx = -1;
        bool v = rcre_st_eval_index(&e, i, &idx);
        ASSERT_INT_EQ(want_valid[i], v ? 1 : 0);
        if (v) ASSERT_INT_EQ(want_idx[i], (int)idx);
    }
}

int main(void) {
    test_suite_begin("Multi-View ShapeTracker (Phase 3)");
    TEST_RUN(test_st_contiguous_and_reshape);
    TEST_RUN(test_st_permute_and_noncontig_reshape);
    TEST_RUN(test_st_expand_pad_shrink_flip);
    TEST_RUN(test_st_8d_and_multiview_stack);
    return test_suite_report();
}
