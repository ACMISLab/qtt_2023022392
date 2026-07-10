/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1085
 * Dataset record id: teacher::codenet_267095de56893a00_variant_b::grounded_direct_v1
 * sample_id: codenet_267095de56893a00_variant_b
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
void normalize_rows_by_gcd(long *matrix, int rows, int cols, long *row_gcd) {
    int i = 0;
    while (i < rows) {
        long g = 0;
        int j = 0;

        while (j < cols) {
            long v = matrix[(long)i * cols + j];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    long a = g;
                    long b = v;
                    while (b != 0) {
                        long r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }
            j++;
        }

        if (g == 0) {
            g = 1;
        }
        row_gcd[i] = g;

        j = 0;
        while (j < cols) {
            matrix[(long)i * cols + j] /= g;
            j++;
        }

        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_rows_by_gcd(long *matrix, int rows, int cols, long *row_gcd)
{
    int i = 0;
    while (i < rows) {
        long g = 0;
        long base = (long)i * cols;
        int j = 0;

        while (j < cols) {
            long v = matrix[base + j];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    long a = g;
                    long b = v;
                    while (b != 0) {
                        long r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }
            j++;
        }

        if (g == 0) {
            g = 1;
        }
        row_gcd[i] = g;

        if (cols > 0) {
            int64_t *row_ptr = (int64_t *)&matrix[base];
            int remaining = cols;
            int64_t g64 = (int64_t)g;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                vint64m1_t v = __riscv_vle64_v_i64m1(row_ptr, vl);
                v = __riscv_vdiv_vx_i64m1(v, g64, vl);
                __riscv_vse64_v_i64m1(row_ptr, v, vl);
                row_ptr += vl;
                remaining -= (int)vl;
            }
        }

        i++;
    }
}
