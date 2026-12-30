/**
 * @file mlp_autograd_train.c
 * @brief End-to-End Deep MLP Training on the Lazy RCRE_UOp IR & AdamW
 *
 * Demonstrates:
 *  - 64-byte aligned linear memory arena (RCRE_Arena) with O(1) scoped rewind
 *  - Multi-layer Perceptron (2 -> 16 -> 1) lowered to 26-primitive RCRE_UOp IR
 *  - Reverse-mode automatic differentiation via rcre_ir_backward()
 *  - Lazy kernel fusion & arena liveness slot reuse via rcre_ir_realize()
 *  - Decoupled weight decay AdamW optimization & terminal ANSI loss curve
 */

#include "rcre.h"
#include "rcre_autograd.h"
#include "rcre_ir.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N_SAMPLES 200
#define BATCH_SIZE 32
#define EPOCHS 100
#define H_DIM 16

static void adamw_step_f32(float* p, const float* g, float* m, float* v, size_t n,
                           float lr, float beta1, float beta2, float eps, float wd,
                           float bc1, float bc2) {
    for (size_t i = 0; i < n; ++i) {
        float gi = g[i];
        m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        float m_hat = m[i] / bc1;
        float v_hat = v[i] / bc2;
        p[i] = p[i] * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + eps));
    }
}

int main(void) {
    printf("\033[1;36m==================================================================\033[0m\n");
    printf("\033[1;36m  RCRE Lazy UOp IR: Deep MLP Training (AdamW + Kernel Fusion)    \033[0m\n");
    printf("\033[1;36m==================================================================\033[0m\n\n");

    rcre_hal_init();
    RCRE_Device dev;
    if (rcre_device_open(&dev, RCRE_DEV_CPU_SIMD, nullptr) != RCRE_OK) {
        fprintf(stderr, "Failed to open RCRE_Device\n");
        return 1;
    }
    printf("Hardware Backend: \033[1;32m%s (%s)\033[0m\n",
           rcre_hal.backend_name, rcre_device_name(&dev));

    RCRE_Arena* persist = rcre_arena_create(8 * 1024 * 1024);
    RCRE_Arena* scratch = rcre_arena_create(32 * 1024 * 1024);
    if (!persist || !scratch) {
        fprintf(stderr, "Failed to create arenas\n");
        rcre_device_close(&dev);
        return 1;
    }

    uint64_t rng = 20261024ULL;

    /* Synthetic regression dataset: y = sin(x1 * pi) + 0.5 * cos(x2 * pi) */
    RCRE_Tensor* X = rcre_tensor_alloc_2d(persist, N_SAMPLES, 2);
    RCRE_Tensor* y = rcre_tensor_alloc_2d(persist, N_SAMPLES, 1);
    for (size_t i = 0; i < N_SAMPLES; ++i) {
        float x1 = ((float)(i % 20) / 10.0f) - 1.0f;
        float x2 = ((float)(i / 20) / 5.0f) - 1.0f;
        rcre_tensor_f32_data(X)[i * 2 + 0] = x1;
        rcre_tensor_f32_data(X)[i * 2 + 1] = x2;
        rcre_tensor_f32_data(y)[i] = sinf(x1 * 3.14159f) + 0.5f * cosf(x2 * 3.14159f);
    }

    /* Parameters: [2 -> 16 -> 1] */
    RCRE_Tensor* W1 = rcre_tensor_alloc_2d(persist, 2, H_DIM);
    RCRE_Tensor* b1 = rcre_tensor_alloc_2d(persist, 1, H_DIM);
    RCRE_Tensor* W2 = rcre_tensor_alloc_2d(persist, H_DIM, 1);
    RCRE_Tensor* b2 = rcre_tensor_alloc_2d(persist, 1, 1);
    rcre_tensor_init_xavier(W1, 2, H_DIM, &rng);
    rcre_tensor_init_xavier(W2, H_DIM, 1, &rng);
    rcre_tensor_zeros(b1);
    rcre_tensor_zeros(b2);

    float* m1 = RCRE_ARENA_PUSH_ARRAY(persist, float, 2 * H_DIM);
    float* v1 = RCRE_ARENA_PUSH_ARRAY(persist, float, 2 * H_DIM);
    float* mb1 = RCRE_ARENA_PUSH_ARRAY(persist, float, H_DIM);
    float* vb1 = RCRE_ARENA_PUSH_ARRAY(persist, float, H_DIM);
    float* m2 = RCRE_ARENA_PUSH_ARRAY(persist, float, H_DIM);
    float* v2 = RCRE_ARENA_PUSH_ARRAY(persist, float, H_DIM);
    float* mb2 = RCRE_ARENA_PUSH_ARRAY(persist, float, 1);
    float* vb2 = RCRE_ARENA_PUSH_ARRAY(persist, float, 1);
    for (size_t i = 0; i < 2 * H_DIM; ++i) { m1[i] = 0.0f; v1[i] = 0.0f; }
    for (size_t i = 0; i < H_DIM; ++i) { mb1[i] = 0.0f; vb1[i] = 0.0f; m2[i] = 0.0f; v2[i] = 0.0f; }
    mb2[0] = 0.0f; vb2[0] = 0.0f;

    const float lr = 0.02f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 1e-4f;
    float loss_history[EPOCHS];
    RCRE_RealizeStats last_stats = {0};
    size_t step_t = 0;

    printf("Training Deep MLP on RCRE_UOp IR (%d samples, %d epochs, batch=%d)...\n\n",
           N_SAMPLES, EPOCHS, BATCH_SIZE);

    for (size_t epoch = 0; epoch < EPOCHS; ++epoch) {
        float epoch_loss = 0.0f;
        size_t n_batches = 0;

        for (size_t start = 0; start < N_SAMPLES; start += BATCH_SIZE) {
            size_t cur_b = (start + BATCH_SIZE <= N_SAMPLES) ? BATCH_SIZE : (N_SAMPLES - start);
            RCRE_ArenaTemp tmp = rcre_arena_temp_begin(scratch);

            RCRE_IRGraph* g = rcre_ir_graph_create(scratch, 512);
            int32_t gX  = rcre_ir_buffer(g, rcre_tensor_f32_data(X) + start * 2,
                                         (size_t[2]){cur_b, 2}, 2, RCRE_DTYPE_F32, false, "X");
            int32_t gY  = rcre_ir_buffer(g, rcre_tensor_f32_data(y) + start,
                                         (size_t[2]){cur_b, 1}, 2, RCRE_DTYPE_F32, false, "Y");
            int32_t gW1 = rcre_ir_buffer(g, rcre_tensor_f32_data(W1),
                                         (size_t[2]){2, H_DIM}, 2, RCRE_DTYPE_F32, true, "W1");
            int32_t gB1 = rcre_ir_buffer(g, rcre_tensor_f32_data(b1),
                                         (size_t[2]){1, H_DIM}, 2, RCRE_DTYPE_F32, true, "b1");
            int32_t gW2 = rcre_ir_buffer(g, rcre_tensor_f32_data(W2),
                                         (size_t[2]){H_DIM, 1}, 2, RCRE_DTYPE_F32, true, "W2");
            int32_t gB2 = rcre_ir_buffer(g, rcre_tensor_f32_data(b2),
                                         (size_t[2]){1, 1}, 2, RCRE_DTYPE_F32, true, "b2");

            int32_t h = rcre_ir_relu(g, rcre_ir_binary(g, RCRE_UOP_ADD,
                                                       rcre_ir_matmul(g, gX, gW1), gB1));
            int32_t preds = rcre_ir_binary(g, RCRE_UOP_ADD,
                                           rcre_ir_matmul(g, h, gW2), gB2);
            int32_t loss = rcre_ir_mse_loss(g, preds, gY);

            int32_t gnodes[512];
            if (rcre_ir_backward(g, loss, gnodes, 512) != RCRE_OK) {
                fprintf(stderr, "rcre_ir_backward failed\n");
                return 1;
            }
            int32_t roots[5] = {loss, gnodes[gW1], gnodes[gB1], gnodes[gW2], gnodes[gB2]};
            RCRE_RealizeStats st = {0};
            if (rcre_ir_realize(&dev, g, roots, 5, scratch, &st) != RCRE_OK) {
                fprintf(stderr, "rcre_ir_realize failed\n");
                return 1;
            }
            last_stats = st;

            epoch_loss += rcre_ir_data_f32(g, loss)[0];
            n_batches++;
            step_t++;
            float bc1 = 1.0f - powf(beta1, (float)step_t);
            float bc2 = 1.0f - powf(beta2, (float)step_t);

            adamw_step_f32(rcre_tensor_f32_data(W1), rcre_ir_data_f32(g, gnodes[gW1]),
                           m1, v1, 2 * H_DIM, lr, beta1, beta2, eps, wd, bc1, bc2);
            adamw_step_f32(rcre_tensor_f32_data(b1), rcre_ir_data_f32(g, gnodes[gB1]),
                           mb1, vb1, H_DIM, lr, beta1, beta2, eps, wd, bc1, bc2);
            adamw_step_f32(rcre_tensor_f32_data(W2), rcre_ir_data_f32(g, gnodes[gW2]),
                           m2, v2, H_DIM, lr, beta1, beta2, eps, wd, bc1, bc2);
            adamw_step_f32(rcre_tensor_f32_data(b2), rcre_ir_data_f32(g, gnodes[gB2]),
                           mb2, vb2, 1, lr, beta1, beta2, eps, wd, bc1, bc2);

            rcre_arena_temp_end(tmp);
        }

        loss_history[epoch] = epoch_loss / (float)n_batches;
        if ((epoch + 1) % 20 == 0 || epoch == 0) {
            printf("  [Epoch %3zu/%d] Loss: %8.5f\n", epoch + 1, EPOCHS, loss_history[epoch]);
        }
    }

    rcre_vis_loss_history(loss_history, EPOCHS, "RCRE UOp IR MLP Convergence (AdamW)");

    printf("\033[1;32mTraining concluded on RCRE_UOp IR!\033[0m\n");
    printf("   Initial Loss: %.5f  -->  Final Loss: %.5f\n",
           loss_history[0], loss_history[EPOCHS - 1]);
    printf("   Last Step Schedule: kernels=%zu  fused_ops=%zu  arena_peak=%zu B vs eager=%zu B\n\n",
           last_stats.num_kernels, last_stats.fused_ops,
           last_stats.peak_arena_bytes, last_stats.eager_equiv_bytes);

    rcre_device_close(&dev);
    rcre_arena_destroy(scratch);
    rcre_arena_destroy(persist);
    return (loss_history[EPOCHS - 1] < loss_history[0] * 0.25f) ? 0 : 1;
}
