/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6790
 * Dataset record id: teacher::codenet_4d819d93970bd740_variant_b::grounded_direct_v1
 * sample_id: codenet_4d819d93970bd740_variant_b
 * split: val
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
int count_matching_blocks(const int *matrix, int rows, int cols, int block_rows, int block_cols, int target_sum) {
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int matches = 0;
    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            int sum = 0;
            for (int br = 0; br < block_rows; ++br) {
                const int *p = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < block_cols; ++bc) {
                    sum += p[bc];
                }
            }
            if (sum == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_blocks(const int *matrix, int rows, int cols, int block_rows, int block_cols, int target_sum)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int matches = 0;
    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int br = 0; br < block_rows; ++br) {
                const int *p = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < block_cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - bc));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + bc), vl);
                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                    bc += (int)vl;
                }
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int sum = __riscv_vmv_x_s_i32m1_i32(vred);
            if (sum == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
