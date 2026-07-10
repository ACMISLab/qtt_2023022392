/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4029
 * Dataset record id: teacher::codenet_9b2bdde7f3dc3014_variant_b::grounded_direct_v1
 * sample_id: codenet_9b2bdde7f3dc3014_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_square_blocks_with_sum(const int *matrix, int rows, int cols, int block, int target_sum) {
    if (!matrix || rows <= 0 || cols <= 0 || block <= 0 || block > rows || block > cols) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r <= rows - block; ++r) {
        for (int c = 0; c <= cols - block; ++c) {
            int sum = 0;
            for (int br = 0; br < block; ++br) {
                const int *row_ptr = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < block; ++bc) {
                    sum += row_ptr[bc];
                }
            }
            if (sum == target_sum) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_square_blocks_with_sum(const int *matrix, int rows, int cols, int block, int target_sum)
{
    if (!matrix || rows <= 0 || cols <= 0 || block <= 0 || block > rows || block > cols) {
        return 0;
    }

    const int max_r = rows - block;
    const int max_c = cols - block;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int count = 0;
    for (int r = 0; r <= max_r; ++r) {
        const int r_base = r * cols;
        for (int c = 0; c <= max_c; ++c) {
            vint32m1_t vacc = vzero;

            for (int br = 0; br < block; ++br) {
                const int *row_ptr = matrix + (r_base + br * cols + c);
                int bc = 0;
                while (bc < block) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block - bc));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + bc), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    bc += (int)vl;
                }
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t sum;
            __riscv_vse32_v_i32m1(&sum, vred, 1);
            if ((int)sum == target_sum) {
                ++count;
            }
        }
    }

    return count;
}
