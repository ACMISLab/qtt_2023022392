/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3558
 * Dataset record id: teacher::codenet_8869671b8a1e1a7e_variant_b::grounded_direct_v1
 * sample_id: codenet_8869671b8a1e1a7e_variant_b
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
void build_matrix_composite_profile(int rows, int cols,
                                    const int step_hint[rows],
                                    int mask[rows][cols],
                                    int neighbor_sum[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int step = step_hint[r];
        if (step < 2 || step >= cols) {
            continue;
        }

        int k = 2;
        while (k * step < cols) {
            int c = k * step;
            mask[r][c] = 0;

            if (r > 0 && c + 1 < cols) {
                mask[r - 1][c + 1] = 0;
            }
            if (r + 1 < rows && c > 0) {
                mask[r + 1][c - 1] = 0;
            }
            ++k;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += mask[rr][cc];
                }
            }
            neighbor_sum[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_matrix_composite_profile(int rows, int cols, const int step_hint[rows], int mask[rows][cols], int neighbor_sum[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(&mask[r][c], ones, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int step = step_hint[r];
        if (step < 2 || step >= cols) {
            continue;
        }

        int k = 2;
        while (k * step < cols) {
            int c = k * step;
            mask[r][c] = 0;

            if (r > 0 && c + 1 < cols) {
                mask[r - 1][c + 1] = 0;
            }
            if (r + 1 < rows && c > 0) {
                mask[r + 1][c - 1] = 0;
            }
            ++k;
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += mask[rr][cc];
                    }
                }
                neighbor_sum[r][c] = sum;
            }
            continue;
        }

        int sum_left =
            mask[r - 1][0] + mask[r - 1][1] +
            mask[r][0] + mask[r][1] +
            mask[r + 1][0] + mask[r + 1][1];
        neighbor_sum[r][0] = sum_left;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a00 = __riscv_vle32_v_i32m1(&mask[r - 1][c - 1], vl);
            vint32m1_t a01 = __riscv_vle32_v_i32m1(&mask[r - 1][c], vl);
            vint32m1_t a02 = __riscv_vle32_v_i32m1(&mask[r - 1][c + 1], vl);

            vint32m1_t a10 = __riscv_vle32_v_i32m1(&mask[r][c - 1], vl);
            vint32m1_t a11 = __riscv_vle32_v_i32m1(&mask[r][c], vl);
            vint32m1_t a12 = __riscv_vle32_v_i32m1(&mask[r][c + 1], vl);

            vint32m1_t a20 = __riscv_vle32_v_i32m1(&mask[r + 1][c - 1], vl);
            vint32m1_t a21 = __riscv_vle32_v_i32m1(&mask[r + 1][c], vl);
            vint32m1_t a22 = __riscv_vle32_v_i32m1(&mask[r + 1][c + 1], vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a00, a01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a22, vl);

            __riscv_vse32_v_i32m1(&neighbor_sum[r][c], sum, vl);
            c += (int)vl;
        }

        int last = cols - 1;
        int sum_right =
            mask[r - 1][last - 1] + mask[r - 1][last] +
            mask[r][last - 1] + mask[r][last] +
            mask[r + 1][last - 1] + mask[r + 1][last];
        neighbor_sum[r][cols - 1] = sum_right;
    }
}
