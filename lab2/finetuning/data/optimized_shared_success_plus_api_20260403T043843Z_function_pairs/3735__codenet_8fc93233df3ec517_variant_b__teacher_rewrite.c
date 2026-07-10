/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3735
 * Dataset record id: teacher::codenet_8fc93233df3ec517_variant_b::grounded_direct_v1
 * sample_id: codenet_8fc93233df3ec517_variant_b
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
int max_3x3_neighborhood_sum(int rows, int cols, const int mat[rows][cols]) {
    if (rows < 3 || cols < 3) {
        return 0;
    }

    int best_sum = 0;
    int has_best = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    local_sum += mat[r + dr][c + dc];
                }
            }

            if (!has_best || local_sum > best_sum) {
                best_sum = local_sum;
                has_best = 1;
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_3x3_neighborhood_sum(int rows, int cols, const int mat[rows][cols])
{
    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int32_t init = (-2147483647 - 1);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(init, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t t0 = __riscv_vle32_v_i32m1(&mat[r - 1][c - 1], vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(&mat[r - 1][c], vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(&mat[r - 1][c + 1], vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(&mat[r][c - 1], vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(&mat[r][c], vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(&mat[r][c + 1], vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(&mat[r + 1][c - 1], vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(&mat[r + 1][c], vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(&mat[r + 1][c + 1], vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            vbest = __riscv_vmax_vv_i32m1(vbest, sum, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(init, 1);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
