/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4203
 * Dataset record id: teacher::codenet_a161ef009ba48f91_variant_b::grounded_direct_v1
 * sample_id: codenet_a161ef009ba48f91_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int max_cross_neighborhood_sum(const int *mat, int rows, int cols, int *row_best_sum) {
    if (mat == 0 || row_best_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int global_max = 0;
    int has_global = 0;

    for (int r = 0; r < rows; ++r) {
        int row_max = 0;
        int has_row = 0;

        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int sum = mat[idx];

            if (r > 0) {
                sum += mat[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                sum += mat[(r + 1) * cols + c];
            }
            if (c > 0) {
                sum += mat[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                sum += mat[r * cols + (c + 1)];
            }

            if (!has_row || sum > row_max) {
                row_max = sum;
                has_row = 1;
            }
        }

        row_best_sum[r] = row_max;

        if (!has_global || row_max > global_max) {
            global_max = row_max;
            has_global = 1;
        }
    }

    return global_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_cross_neighborhood_sum(const int *mat, int rows, int cols, int *row_best_sum)
{
    if (mat == 0 || row_best_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int global_max = 0;
    int has_global = 0;

    for (int r = 0; r < rows; ++r) {
        const int *cur = mat + r * cols;
        const int *up = (r > 0) ? (mat + (r - 1) * cols) : 0;
        const int *down = (r + 1 < rows) ? (mat + (r + 1) * cols) : 0;

        if (cols == 1) {
            int sum = cur[0];
            if (up) {
                sum += up[0];
            }
            if (down) {
                sum += down[0];
            }
            row_best_sum[r] = sum;
            if (!has_global || sum > global_max) {
                global_max = sum;
                has_global = 1;
            }
            continue;
        }

        int sum0 = cur[0] + cur[1];
        int sum_last = cur[cols - 1] + cur[cols - 2];
        if (up) {
            sum0 += up[0];
            sum_last += up[cols - 1];
        }
        if (down) {
            sum0 += down[0];
            sum_last += down[cols - 1];
        }

        int row_max = (sum_last > sum0) ? sum_last : sum0;

        if (cols > 2) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vint32m1_t vrowmax = __riscv_vmv_v_x_i32m1(row_max, vlmax);

            for (int c = 1; c < cols - 1;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                if (up) {
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(up + c, vl), vl);
                }
                if (down) {
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(down + c, vl), vl);
                }

                vrowmax = __riscv_vmax_vv_i32m1(vrowmax, vsum, vl);
                c += (int)vl;
            }

            row_max = __riscv_vmv_x_s_i32m1_i32(
                __riscv_vredmax_vs_i32m1_i32m1(vrowmax, __riscv_vmv_v_x_i32m1(row_max, vlmax), vlmax));
        }

        row_best_sum[r] = row_max;
        if (!has_global || row_max > global_max) {
            global_max = row_max;
            has_global = 1;
        }
    }

    return global_max;
}
