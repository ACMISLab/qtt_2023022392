/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1673
 * Dataset record id: teacher::codenet_3baeb5ace03c2d85_variant_b::grounded_direct_v1
 * sample_id: codenet_3baeb5ace03c2d85_variant_b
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
long long count_matrix_combinations_with_sum(int rows, int cols, const int matrix[rows][cols], int picks, int target) {
    if (rows <= 0 || cols <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    int total_cells = rows * cols;
    if (picks > total_cells) {
        return 0;
    }

    long long dp[picks + 1][target + 1];
    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int value = matrix[r][c];
            if (value < 0 || value > target) {
                continue;
            }

            for (int k = picks; k >= 1; --k) {
                for (int s = target; s >= value; --s) {
                    dp[k][s] += dp[k - 1][s - value];
                }
            }
        }
    }

    return dp[picks][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_matrix_combinations_with_sum(int rows, int cols, const int matrix[rows][cols], int picks, int target)
{
    if (rows <= 0 || cols <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    int total_cells = rows * cols;
    if (picks > total_cells) {
        return 0;
    }

    long long dp[picks + 1][target + 1];
    {
        const size_t total = (size_t)(picks + 1) * (size_t)(target + 1);
        int64_t *p = (int64_t *)&dp[0][0];
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e64m1(total - idx);
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(p + idx, vz, vl);
            idx += vl;
        }
    }
    dp[0][0] = 1;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int value = matrix[r][c];
            if (value < 0 || value > target) {
                continue;
            }

            for (int k = picks; k >= 1; --k) {
                int64_t *dst = (int64_t *)&dp[k][value];
                const int64_t *src = (const int64_t *)&dp[k - 1][0];
                size_t remaining = (size_t)(target - value + 1);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e64m1(remaining);
                    vint64m1_t vdst = __riscv_vle64_v_i64m1(dst, vl);
                    vint64m1_t vsrc = __riscv_vle64_v_i64m1(src, vl);
                    vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                    __riscv_vse64_v_i64m1(dst, vsum, vl);

                    dst += vl;
                    src += vl;
                    remaining -= vl;
                }
            }
        }
    }

    return dp[picks][target];
}
