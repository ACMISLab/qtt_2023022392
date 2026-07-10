/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3973
 * Dataset record id: teacher::codenet_98555c7b1e817c0c_variant_b::grounded_direct_v1
 * sample_id: codenet_98555c7b1e817c0c_variant_b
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
int normalize_rows_by_gcd(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        int g = 0;

        while (c < cols) {
            int v = input[r][c];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    int x = g;
                    int y = v;
                    while (y > 0) {
                        int rem = x % y;
                        x = y;
                        y = rem;
                    }
                    g = x;
                }
            }
            c++;
        }

        if (g == 0) {
            g = 1;
        }

        c = 0;
        while (c < cols) {
            output[r][c] = input[r][c] / g;
            c++;
        }

        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_rows_by_gcd(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        int g = 0;

        for (int c = 0; c < cols; ++c) {
            int v = input[r][c];
            if (v < 0) {
                v = -v;
            }
            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    int a = g;
                    int b = v;
                    while (b > 0) {
                        int rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                }
            }
        }

        if (g == 0) {
            g = 1;
        }

        const int32_t *in_row = (const int32_t *)input[r];
        int32_t *out_row = (int32_t *)output[r];

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(in_row + c, vl);
            vint32m1_t q = __riscv_vdiv_vx_i32m1(v, g, vl);
            __riscv_vse32_v_i32m1(out_row + c, q, vl);
            c += (int)vl;
        }
    }

    return 0;
}
