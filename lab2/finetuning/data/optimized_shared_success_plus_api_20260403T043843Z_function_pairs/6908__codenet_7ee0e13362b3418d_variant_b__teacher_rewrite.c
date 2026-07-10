/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6908
 * Dataset record id: teacher::codenet_7ee0e13362b3418d_variant_b::grounded_direct_v1
 * sample_id: codenet_7ee0e13362b3418d_variant_b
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
int suppressive_neighborhood_scores(int rows, int cols, const int src[rows][cols], int score[rows][cols], unsigned char keep[rows][cols], int step_r, int step_c, int radius) {
    if (rows <= 0 || cols <= 0 || step_r <= 0 || step_c <= 0 || radius < 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            keep[r][c] = 1;
            score[r][c] = 0;
        }
    }

    int picked = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (keep[r][c]) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = c - radius;
                int c1 = c + radius;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += src[rr][cc];
                    }
                }

                score[r][c] = sum;
                ++picked;

                for (int rr = r + step_r; rr < rows; rr += step_r) {
                    keep[rr][c] = 0;
                }
                for (int cc = c + step_c; cc < cols; cc += step_c) {
                    keep[r][cc] = 0;
                }
            }
        }
    }

    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppressive_neighborhood_scores(int rows, int cols, const int src[rows][cols], int score[rows][cols],
                                    unsigned char keep[rows][cols], int step_r, int step_c, int radius)
{
    if (rows <= 0 || cols <= 0 || step_r <= 0 || step_c <= 0 || radius < 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_i32m1(&score[r][c], __riscv_vmv_v_x_i32m1(0, vl), vl);
            __riscv_vse8_v_u8mf4(&keep[r][c], __riscv_vmv_v_x_u8mf4(1, vl), vl);
            c += (int)vl;
        }
    }

    int picked = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (keep[r][c]) {
                int r0 = r - radius;
                int r1 = r + radius;
                int c0 = c - radius;
                int c1 = c + radius;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                vint32m1_t vacc = vzero_max;
                for (int rr = r0; rr <= r1; ++rr) {
                    int cc = c0;
                    while (cc <= c1) {
                        const size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - cc + 1));
                        const vint32m1_t vsrc = __riscv_vle32_v_i32m1(&src[rr][cc], vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vsrc, vl);
                        cc += (int)vl;
                    }
                }

                const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
                score[r][c] = __riscv_vmv_x_s_i32m1_i32(vred);
                ++picked;

                for (int rr = r + step_r; rr < rows; rr += step_r) {
                    keep[rr][c] = 0;
                }
                for (int cc = c + step_c; cc < cols; cc += step_c) {
                    keep[r][cc] = 0;
                }
            }
        }
    }

    return picked;
}
