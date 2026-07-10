/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3428
 * Dataset record id: teacher::codenet_8210639acc61daa0_variant_b::grounded_direct_v1
 * sample_id: codenet_8210639acc61daa0_variant_b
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
void accumulate_matching_row_neighborhoods(int rows, int cols, const int matrix[rows][cols], int scores[rows]) {
    int i, l, m, rr, cc, c;

    for (i = 0; i < rows; ++i) {
        scores[i] = 0;
    }

    for (i = 1; i < rows; ++i) {
        for (l = 0; l < i; ++l) {
            int same = 0;

            if (cols > 0 && matrix[i][0] == matrix[l][0]) {
                same = 1;
                for (m = 1; m < cols; ++m) {
                    if (matrix[i][m] != matrix[l][m]) {
                        same = 0;
                        break;
                    }
                }
            }

            if (same) {
                int sum_i = 0;
                int sum_l = 0;
                int r0_i = (i > 0) ? (i - 1) : i;
                int r1_i = (i + 1 < rows) ? (i + 1) : i;
                int r0_l = (l > 0) ? (l - 1) : l;
                int r1_l = (l + 1 < rows) ? (l + 1) : l;

                for (rr = r0_i; rr <= r1_i; ++rr) {
                    for (cc = 0; cc < cols; ++cc) {
                        int c0 = (cc > 0) ? (cc - 1) : cc;
                        int c1 = (cc + 1 < cols) ? (cc + 1) : cc;
                        for (c = c0; c <= c1; ++c) {
                            sum_i += matrix[rr][c];
                        }
                    }
                }

                for (rr = r0_l; rr <= r1_l; ++rr) {
                    for (cc = 0; cc < cols; ++cc) {
                        int c0 = (cc > 0) ? (cc - 1) : cc;
                        int c1 = (cc + 1 < cols) ? (cc + 1) : cc;
                        for (c = c0; c <= c1; ++c) {
                            sum_l += matrix[rr][c];
                        }
                    }
                }

                scores[i] += sum_i;
                scores[l] += sum_l;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_matching_row_neighborhoods(int rows, int cols, const int matrix[rows][cols], int scores[rows])
{
    for (int i = 0; i < rows; ++i) {
        scores[i] = 0;
    }
    if (rows <= 1 || cols <= 0) {
        return;
    }

    int weighted[rows];

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix[r];
        vint32m1_t vacc = vzero;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            c += (int)vl;
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int sum_all = 0;
        __riscv_vse32_v_i32m1(&sum_all, vsum, 1);

        weighted[r] = sum_all * 3 - row[0] - row[cols - 1];
    }

    for (int i = 1; i < rows; ++i) {
        int sum_i = weighted[i];
        sum_i += weighted[i - 1];
        if (i + 1 < rows) {
            sum_i += weighted[i + 1];
        }

        for (int l = 0; l < i; ++l) {
            if (matrix[i][0] != matrix[l][0]) {
                continue;
            }

            int same = 1;
            for (int c = 1; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vi = __riscv_vle32_v_i32m1((const int32_t *)&matrix[i][c], vl);
                vint32m1_t vlv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[l][c], vl);
                vbool32_t mneq = __riscv_vmsne_vv_i32m1_b32(vi, vlv, vl);
                if (__riscv_vcpop_m_b32(mneq, vl) != 0) {
                    same = 0;
                    break;
                }
                c += (int)vl;
            }
            if (!same) {
                continue;
            }

            int sum_l = weighted[l];
            if (l > 0) {
                sum_l += weighted[l - 1];
            }
            if (l + 1 < rows) {
                sum_l += weighted[l + 1];
            }

            scores[i] += sum_i;
            scores[l] += sum_l;
        }
    }
}
