/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7313
 * Dataset record id: teacher::codenet_d0fa434d9893b54c_variant_b::grounded_direct_v1
 * sample_id: codenet_d0fa434d9893b54c_variant_b
 * split: test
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
int count_block_sums_equal_target(const int *matrix, int rows, int cols, int block_rows, int block_cols, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int ans = 0;
    for (int r0 = 0; r0 <= rows - block_rows; ++r0) {
        for (int c0 = 0; c0 <= cols - block_cols; ++c0) {
            long long total = 0;
            for (int r = 0; r < block_rows; ++r) {
                const int *row_ptr = matrix + (r0 + r) * cols + c0;
                for (int c = 0; c < block_cols; ++c) {
                    total += row_ptr[c];
                }
            }
            if (total == (long long)target) {
                ans++;
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_sums_equal_target(const int *matrix, int rows, int cols, int block_rows, int block_cols, int target)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int ans = 0;
    const int max_r0 = rows - block_rows;
    const int max_c0 = cols - block_cols;
    const size_t vlmax = __riscv_vsetvlmax_e64m2();
    const vint64m1_t v_zero_i64m1 = __riscv_vmv_v_x_i64m1(0, 1);

    for (int r0 = 0; r0 <= max_r0; ++r0) {
        for (int c0 = 0; c0 <= max_c0; ++c0) {
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int r = 0; r < block_rows; ++r) {
                const int *row_ptr = matrix + (r0 + r) * cols + c0;
                int c = 0;

                while (c < block_cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                    vint64m2_t vw = __riscv_vwadd_vx_i64m2(v, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vw, vl);

                    c += (int)vl;
                }
            }

            vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero_i64m1, vlmax);
            long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vtotal);

            if (total == (long long)target) {
                ++ans;
            }
        }
    }

    return ans;
}
