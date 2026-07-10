/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0514
 * Dataset record id: teacher::codenet_0fd897cd6254f89d_variant_b::grounded_direct_v1
 * sample_id: codenet_0fd897cd6254f89d_variant_b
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
int count_window_sum_matches(int rows, int cols, const int matrix[rows][cols], int window_h, int window_w, int target_sum) {
    if (rows <= 0 || cols <= 0 || window_h <= 0 || window_w <= 0) {
        return 0;
    }
    if (window_h > rows || window_w > cols) {
        return 0;
    }

    int matches = 0;
    for (int r0 = 0; r0 <= rows - window_h; ++r0) {
        for (int c0 = 0; c0 <= cols - window_w; ++c0) {
            int acc = 0;
            for (int r = 0; r < window_h; ++r) {
                const int *row_ptr = &matrix[r0 + r][c0];
                for (int c = 0; c < window_w; ++c) {
                    acc += row_ptr[c];
                }
            }
            if (acc == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_window_sum_matches(int rows, int cols, const int matrix[rows][cols], int window_h, int window_w, int target_sum)
{
    if (rows <= 0 || cols <= 0 || window_h <= 0 || window_w <= 0) {
        return 0;
    }
    if (window_h > rows || window_w > cols) {
        return 0;
    }

    int matches = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)window_w);
    for (int r0 = 0; r0 <= rows - window_h; ++r0) {
        for (int c0 = 0; c0 <= cols - window_w; ++c0) {
            int acc = 0;
            for (int r = 0; r < window_h; ++r) {
                const int32_t *row_ptr = (const int32_t *)&matrix[r0 + r][c0];
                int remaining = window_w;
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (remaining >= (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    row_ptr += vlmax;
                    remaining -= (int)vlmax;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t row_sum = 0;
                __riscv_vse32_v_i32m1(&row_sum, vsum, 1);
                acc += (int)row_sum;

                if (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t s = __riscv_vredsum_vs_i32m1_i32m1(v, z, vl);
                    int32_t partial = 0;
                    __riscv_vse32_v_i32m1(&partial, s, 1);
                    acc += (int)partial;
                }
            }
            if (acc == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
