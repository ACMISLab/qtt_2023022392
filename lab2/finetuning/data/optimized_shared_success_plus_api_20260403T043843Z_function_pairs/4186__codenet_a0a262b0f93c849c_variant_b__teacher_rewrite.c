/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4186
 * Dataset record id: teacher::codenet_a0a262b0f93c849c_variant_b::grounded_direct_v1
 * sample_id: codenet_a0a262b0f93c849c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int find_neighborhood_meeting_point(
    int rows,
    int cols,
    const int a[rows][cols],
    const int b[rows][cols],
    int *out_row,
    int *out_col)
{
    if (rows <= 0 || cols <= 0 || out_row == 0 || out_col == 0) {
        return 0;
    }

    int total = rows * cols;
    int idx_f = 0;
    int idx_b = total - 1;
    int steps = 0;
    int max_steps = total * 2;
    const int (*mat_f)[cols] = a;
    const int (*mat_b)[cols] = b;

    while (steps < max_steps) {
        int rf = idx_f / cols;
        int cf = idx_f - rf * cols;
        int rb = idx_b / cols;
        int cb = idx_b - rb * cols;

        int sum_f = 0;
        int r = rf - 1;
        while (r <= rf + 1) {
            int c = cf - 1;
            while (c <= cf + 1) {
                if (r >= 0 && r < rows && c >= 0 && c < cols) {
                    sum_f += mat_f[r][c];
                }
                c++;
            }
            r++;
        }

        int sum_b = 0;
        r = rb - 1;
        while (r <= rb + 1) {
            int c = cb - 1;
            while (c <= cb + 1) {
                if (r >= 0 && r < rows && c >= 0 && c < cols) {
                    sum_b += mat_b[r][c];
                }
                c++;
            }
            r++;
        }

        if (idx_f == idx_b && sum_f == sum_b) {
            *out_row = rf;
            *out_col = cf;
            return 1;
        }

        idx_f++;
        if (idx_f == total) {
            idx_f = 0;
            mat_f = (mat_f == a) ? b : a;
        }

        if (idx_b == 0) {
            idx_b = total - 1;
            mat_b = (mat_b == b) ? a : b;
        } else {
            idx_b--;
        }

        steps++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_neighborhood_meeting_point(int rows, int cols, const int a[rows][cols], const int b[rows][cols], int *out_row, int *out_col)
{
    if (rows <= 0 || cols <= 0 || out_row == 0 || out_col == 0) {
        return 0;
    }

    int total = rows * cols;
    int idx_f = 0;
    int idx_b = total - 1;
    int steps = 0;
    int max_steps = total * 2;
    const int (*mat_f)[cols] = a;
    const int (*mat_b)[cols] = b;

    while (steps < max_steps) {
        int rf = idx_f / cols;
        int cf = idx_f - rf * cols;
        int rb = idx_b / cols;
        int cb = idx_b - rb * cols;

        int sum_f = 0;
        if (rf > 0 && rf < rows - 1 && cf > 0 && cf < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1(3);
            vint32m1_t vf0 = __riscv_vle32_v_i32m1(&mat_f[rf - 1][cf - 1], vl);
            vint32m1_t vf1 = __riscv_vle32_v_i32m1(&mat_f[rf][cf - 1], vl);
            vint32m1_t vf2 = __riscv_vle32_v_i32m1(&mat_f[rf + 1][cf - 1], vl);
            vint32m1_t vfs = __riscv_vadd_vv_i32m1(vf0, vf1, vl);
            vfs = __riscv_vadd_vv_i32m1(vfs, vf2, vl);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vfs, vacc, vl);
            int tmpf = 0;
            __riscv_vse32_v_i32m1(&tmpf, vred, 1);
            sum_f = tmpf;
        } else {
            int r = rf - 1;
            while (r <= rf + 1) {
                int c = cf - 1;
                while (c <= cf + 1) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols) {
                        sum_f += mat_f[r][c];
                    }
                    c++;
                }
                r++;
            }
        }

        int sum_b = 0;
        if (rb > 0 && rb < rows - 1 && cb > 0 && cb < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1(3);
            vint32m1_t vb0 = __riscv_vle32_v_i32m1(&mat_b[rb - 1][cb - 1], vl);
            vint32m1_t vb1 = __riscv_vle32_v_i32m1(&mat_b[rb][cb - 1], vl);
            vint32m1_t vb2 = __riscv_vle32_v_i32m1(&mat_b[rb + 1][cb - 1], vl);
            vint32m1_t vbs = __riscv_vadd_vv_i32m1(vb0, vb1, vl);
            vbs = __riscv_vadd_vv_i32m1(vbs, vb2, vl);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vbs, vacc, vl);
            int tmpb = 0;
            __riscv_vse32_v_i32m1(&tmpb, vred, 1);
            sum_b = tmpb;
        } else {
            int r = rb - 1;
            while (r <= rb + 1) {
                int c = cb - 1;
                while (c <= cb + 1) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols) {
                        sum_b += mat_b[r][c];
                    }
                    c++;
                }
                r++;
            }
        }

        if (idx_f == idx_b && sum_f == sum_b) {
            *out_row = rf;
            *out_col = cf;
            return 1;
        }

        idx_f++;
        if (idx_f == total) {
            idx_f = 0;
            mat_f = (mat_f == a) ? b : a;
        }

        if (idx_b == 0) {
            idx_b = total - 1;
            mat_b = (mat_b == b) ? a : b;
        } else {
            idx_b--;
        }

        steps++;
    }

    return 0;
}
