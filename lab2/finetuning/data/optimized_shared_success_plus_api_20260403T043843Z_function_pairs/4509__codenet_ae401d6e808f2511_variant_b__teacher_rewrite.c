/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4509
 * Dataset record id: teacher::codenet_ae401d6e808f2511_variant_b::grounded_direct_v1
 * sample_id: codenet_ae401d6e808f2511_variant_b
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
int normalize_2x2_blocks_by_gcd(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r * stride + c] = src[r * stride + c];
            c++;
        }
        r++;
    }

    int blocks = 0;
    r = 0;
    while (r + 1 < rows) {
        int c = 0;
        while (c + 1 < cols) {
            int idx00 = r * stride + c;
            int idx01 = idx00 + 1;
            int idx10 = idx00 + stride;
            int idx11 = idx10 + 1;

            int vals[4];
            vals[0] = src[idx00];
            vals[1] = src[idx01];
            vals[2] = src[idx10];
            vals[3] = src[idx11];

            int i = 0;
            while (i < 4) {
                if (vals[i] < 0) {
                    vals[i] = -vals[i];
                }
                i++;
            }

            int g = vals[0];
            i = 1;
            while (i < 4) {
                int x = g;
                int y = vals[i];
                if (x < y) {
                    int t = x;
                    x = y;
                    y = t;
                }
                while (y > 0) {
                    int rem = x % y;
                    x = y;
                    y = rem;
                }
                g = x;
                i++;
            }

            if (g > 1) {
                dst[idx00] = src[idx00] / g;
                dst[idx01] = src[idx01] / g;
                dst[idx10] = src[idx10] / g;
                dst[idx11] = src[idx11] / g;
            }

            blocks++;
            c += 2;
        }
        r += 2;
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_2x2_blocks_by_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + (ptrdiff_t)r * (ptrdiff_t)stride;
        int *drow = dst + (ptrdiff_t)r * (ptrdiff_t)stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
            __riscv_vse32_v_i32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    int blocks = 0;
    int r = 0;
    while (r + 1 < rows) {
        int base0 = r * stride;
        int base1 = base0 + stride;
        int c = 0;
        while (c + 1 < cols) {
            int idx00 = base0 + c;
            int idx01 = idx00 + 1;
            int idx10 = base1 + c;
            int idx11 = idx10 + 1;

            int vals[4];
            vals[0] = src[idx00];
            vals[1] = src[idx01];
            vals[2] = src[idx10];
            vals[3] = src[idx11];

            int i = 0;
            while (i < 4) {
                if (vals[i] < 0) {
                    vals[i] = -vals[i];
                }
                i++;
            }

            int g = vals[0];
            i = 1;
            while (i < 4) {
                int x = g;
                int y = vals[i];
                if (x < y) {
                    int t = x;
                    x = y;
                    y = t;
                }
                while (y > 0) {
                    int rem = x % y;
                    x = y;
                    y = rem;
                }
                g = x;
                i++;
            }

            if (g > 1) {
                dst[idx00] = src[idx00] / g;
                dst[idx01] = src[idx01] / g;
                dst[idx10] = src[idx10] / g;
                dst[idx11] = src[idx11] / g;
            }

            blocks++;
            c += 2;
        }
        r += 2;
    }

    return blocks;
}
