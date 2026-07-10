/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1546
 * Dataset record id: teacher::codenet_3744494e5856f75e_variant_b::grounded_direct_v1
 * sample_id: codenet_3744494e5856f75e_variant_b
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
void normalize_matrix_block_by_row_gcd(const int *src, int *dst, int rows, int cols, int stride) {
    int r = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    while (r < rows) {
        int c = 0;
        int base = r * stride;
        long long g = 0;

        while (c < cols) {
            long long v = src[base + c];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    long long a = g;
                    long long b = v;
                    while (b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                }
            }
            c++;
        }

        if (g == 0) {
            g = 1;
        }

        c = 0;
        while (c < cols) {
            dst[base + c] = (int)((long long)src[base + c] / g);
            c++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_matrix_block_by_row_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
    int r = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    while (r < rows) {
        int c = 0;
        int base = r * stride;
        long long g = 0;

        while (c < cols) {
            long long v = (long long)src[base + c];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    long long a = g;
                    long long b = v;
                    while (b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                }
            }
            c++;
        }

        if (g == 0) {
            g = 1;
        }

        const int32_t g32 = (int32_t)g;

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c), vl);
            vint32m1_t out = __riscv_vdiv_vx_i32m1(vs, g32, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), out, vl);

            c += (int)vl;
        }

        r++;
    }
}
