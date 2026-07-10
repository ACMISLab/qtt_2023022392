/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4099
 * Dataset record id: teacher::codenet_9d93530a2ca82e28_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d93530a2ca82e28_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void reset_dist_and_queue(int rows, int cols, int *dist, int limits, int *queue_size) {
    int i, j;
    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            dist[i * cols + j] = limits;
        }
    }
    while (*queue_size > 0) {
        --(*queue_size);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reset_dist_and_queue(int rows, int cols, int *dist, int limits, int *queue_size)
{
    if (rows > 0 && cols > 0) {
        const int32_t lim = (int32_t)limits;
        for (int i = 0; i < rows; ++i) {
            int *row = dist + (i * cols);
            for (int j = 0; j < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t v = __riscv_vmv_v_x_i32m1(lim, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row + j), v, vl);
                j += (int)vl;
            }
        }
    }

    if (*queue_size > 0) {
        *queue_size = 0;
    }
}
