/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5213
 * Dataset record id: teacher::codenet_ce5dee81e7022b41_variant_b::grounded_direct_v1
 * sample_id: codenet_ce5dee81e7022b41_variant_b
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
int count_matching_block_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int matches = 0;
    for (int r = 0; r + block_h <= rows; ++r) {
        for (int c = 0; c + block_w <= cols; ++c) {
            int total = 0;
            for (int br = 0; br < block_h; ++br) {
                const int *row_ptr = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    total += row_ptr[bc];
                }
            }
            if (total == target) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_block_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int target)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int matches = 0;
    int max_r = rows - block_h + 1;
    int max_c = cols - block_w + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    vint32m1_t vred_zero = __riscv_vmv_v_x_i32m1(0, 1);

    for (int r = 0; r < max_r; ++r) {
        for (int c = 0; c < max_c; ++c) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int br = 0; br < block_h; ++br) {
                const int *row_ptr = matrix + (r + br) * cols + c;
                int bc = 0;
                while (bc < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - bc));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + bc), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    bc += (int)vl;
                }
            }

            vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vacc, vred_zero, vlmax);
            int32_t total_scalar = 0;
            __riscv_vse32_v_i32m1(&total_scalar, vtotal, 1);
            if ((int)total_scalar == target) {
                ++matches;
            }
        }
    }

    return matches;
}
