/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0438
 * Dataset record id: teacher::codenet_0a0ac74cc1c0b1ca_variant_b::grounded_direct_v1
 * sample_id: codenet_0a0ac74cc1c0b1ca_variant_b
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
int matrix_row_gcd_normalize(int rows, int cols, int matrix[rows][cols], int row_gcd[rows]) {
    int r = 0;
    int normalized_rows = 0;

    while (r < rows) {
        int c = 0;
        int g = 0;

        while (c < cols) {
            int v = matrix[r][c];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    int a = g;
                    int b = v;
                    while (b != 0) {
                        int temp = b;
                        b = a % b;
                        a = temp;
                    }
                    g = a;
                }
            }

            c++;
        }

        if (g == 0) {
            row_gcd[r] = 1;
            r++;
            continue;
        }

        row_gcd[r] = g;
        c = 0;
        while (c < cols) {
            matrix[r][c] /= g;
            c++;
        }

        normalized_rows++;
        r++;
    }

    return normalized_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_row_gcd_normalize(int rows, int cols, int matrix[rows][cols], int row_gcd[rows])
{
    int normalized_rows = 0;

    for (int r = 0; r < rows; r++) {
        int g = 0;
        int c = 0;
        while (c < cols && g != 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c], vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            v = __riscv_vxor_vv_i32m1(v, sign, vl);
            v = __riscv_vsub_vv_i32m1(v, sign, vl);

            size_t cur_vl = vl;
            vint32m1_t acc = v;
            while (cur_vl > 1) {
                size_t half = (cur_vl + 1) >> 1;
                vint32m1_t other = __riscv_vslidedown_vx_i32m1(acc, (long)half, cur_vl);

                vint32m1_t a = acc;
                vint32m1_t b = other;
                vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, cur_vl);
                while (__riscv_vcpop_m_b32(active, cur_vl) != 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, cur_vl);

                    vint32m1_t diff_a = __riscv_vsub_vv_i32m1(b, a, cur_vl);
                    a = __riscv_vadd_vv_i32m1_m(active, a, diff_a, cur_vl);

                    vint32m1_t diff_b = __riscv_vsub_vv_i32m1(rem, b, cur_vl);
                    b = __riscv_vadd_vv_i32m1_m(active, b, diff_b, cur_vl);

                    active = __riscv_vmsne_vx_i32m1_b32(b, 0, cur_vl);
                }
                acc = a;
                cur_vl = half;
            }

            int chunk_g = __riscv_vmv_x_s_i32m1_i32(acc);
            if (chunk_g != 0) {
                if (g == 0) {
                    g = chunk_g;
                } else {
                    int a = g;
                    int b = chunk_g;
                    while (b != 0) {
                        int t = a % b;
                        a = b;
                        b = t;
                    }
                    g = a;
                }
            }

            c += (int)vl;
        }

        if (g == 0) {
            row_gcd[r] = 1;
            continue;
        }

        row_gcd[r] = g;
        normalized_rows++;

        if (g == 1) {
            continue;
        }

        int cc = 0;
        while (cc < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - cc));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][cc], vl);
            v = __riscv_vdiv_vx_i32m1(v, g, vl);
            __riscv_vse32_v_i32m1((int32_t *)&matrix[r][cc], v, vl);
            cc += (int)vl;
        }
    }

    return normalized_rows;
}
