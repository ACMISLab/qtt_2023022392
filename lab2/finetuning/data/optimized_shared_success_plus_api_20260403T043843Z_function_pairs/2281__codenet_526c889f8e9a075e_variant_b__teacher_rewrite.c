/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2281
 * Dataset record id: teacher::codenet_526c889f8e9a075e_variant_b::grounded_direct_v1
 * sample_id: codenet_526c889f8e9a075e_variant_b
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
int partition_matrix_rows_by_neighbor_sum(const int matrix[10][10], int rows, int cols) {
    if (rows <= 0 || rows > 10 || cols <= 0 || cols > 10) {
        return 0;
    }

    int trial_count = 1 << rows;
    for (int trial = 0; trial < trial_count; ++trial) {
        int left_top[10];
        int right_top[10];
        int left_used[10] = {0};
        int right_used[10] = {0};
        int ok = 1;

        for (int i = 0; i < rows && ok; ++i) {
            int lane = (trial >> i) & 1;
            for (int j = 0; j < cols; ++j) {
                int sum = matrix[i][j];
                if (j > 0) {
                    sum += matrix[i][j - 1];
                }
                if (j + 1 < cols) {
                    sum += matrix[i][j + 1];
                }
                if (i > 0) {
                    sum += matrix[i - 1][j];
                }
                if (i + 1 < rows) {
                    sum += matrix[i + 1][j];
                }

                if (lane) {
                    if (!left_used[j]) {
                        left_top[j] = sum;
                        left_used[j] = 1;
                    } else if (sum < left_top[j]) {
                        ok = 0;
                        break;
                    } else {
                        left_top[j] = sum;
                    }
                } else {
                    if (!right_used[j]) {
                        right_top[j] = sum;
                        right_used[j] = 1;
                    } else if (sum < right_top[j]) {
                        ok = 0;
                        break;
                    } else {
                        right_top[j] = sum;
                    }
                }
            }
        }

        if (ok) {
            return 1;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_neighbor_sum(const int matrix[10][10], int rows, int cols)
{
    if (rows <= 0 || rows > 10 || cols <= 0 || cols > 10) {
        return 0;
    }

    int trial_count = 1 << rows;
    for (int trial = 0; trial < trial_count; ++trial) {
        int left_top[10] = {0};
        int right_top[10] = {0};
        int left_used[10] = {0};
        int right_used[10] = {0};
        int ok = 1;

        for (int i = 0; i < rows && ok; ++i) {
            int lane = (trial >> i) & 1;
            int *restrict top = lane ? left_top : right_top;
            int *restrict used = lane ? left_used : right_used;

            for (int j = 0; j < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

                const vint32m1_t v_mid =
                    __riscv_vle32_v_i32m1((const int32_t *)&matrix[i][j], vl);

                vint32m1_t v_sum = v_mid;

                if (i > 0) {
                    const vint32m1_t v_up =
                        __riscv_vle32_v_i32m1((const int32_t *)&matrix[i - 1][j], vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                }
                if (i + 1 < rows) {
                    const vint32m1_t v_down =
                        __riscv_vle32_v_i32m1((const int32_t *)&matrix[i + 1][j], vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                }

                const int32_t left_halo = (j > 0) ? (int32_t)matrix[i][j - 1] : 0;
                const int32_t right_halo =
                    (j + (int)vl < cols) ? (int32_t)matrix[i][j + (int)vl] : 0;
                const vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_mid, left_halo, vl);
                const vint32m1_t v_right =
                    __riscv_vslide1down_vx_i32m1(v_mid, right_halo, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                const vint32m1_t v_used = __riscv_vle32_v_i32m1((const int32_t *)(used + j), vl);
                const vint32m1_t v_top = __riscv_vle32_v_i32m1((const int32_t *)(top + j), vl);

                const vbool32_t m_used = __riscv_vmsne_vx_i32m1_b32(v_used, 0, vl);
                const vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(v_sum, v_top, vl);
                const vbool32_t m_bad = __riscv_vmand_mm_b32(m_used, m_lt, vl);
                if (__riscv_vfirst_m_b32(m_bad, vl) >= 0) {
                    ok = 0;
                    break;
                }

                __riscv_vse32_v_i32m1((int32_t *)(top + j), v_sum, vl);
                const vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(used + j), v_one, vl);

                j += (int)vl;
            }
        }

        if (ok) {
            return 1;
        }
    }

    return 0;
}
