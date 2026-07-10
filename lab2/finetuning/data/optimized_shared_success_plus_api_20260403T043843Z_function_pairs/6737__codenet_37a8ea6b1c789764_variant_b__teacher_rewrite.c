/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6737
 * Dataset record id: teacher::codenet_37a8ea6b1c789764_variant_b::grounded_direct_v1
 * sample_id: codenet_37a8ea6b1c789764_variant_b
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
int normalize_neighborhood_by_gcd(const int *src, int *dst, int rows, int cols, int stride) {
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

    if (rows < 3 || cols < 3) {
        return rows * cols;
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int sum = 0;
            int gcd = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    int v = src[rr * stride + cc];
                    int a = (v < 0) ? -v : v;
                    sum += v;

                    if (a != 0) {
                        if (gcd == 0) {
                            gcd = a;
                        } else {
                            int big = (gcd >= a) ? gcd : a;
                            int small = (gcd >= a) ? a : gcd;
                            while (small != 0) {
                                int t = big % small;
                                big = small;
                                small = t;
                            }
                            gcd = big;
                        }
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * stride + c] = (gcd == 0) ? 0 : (sum / gcd);
            c++;
        }
        r++;
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_neighborhood_by_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + r * stride;
        int *drow = dst + r * stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
            __riscv_vse32_v_i32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return rows * cols;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            int sum = 0;
            int gcd = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    int v = src[rr * stride + cc];
                    int a = (v < 0) ? -v : v;
                    sum += v;

                    if (a != 0) {
                        if (gcd == 0) {
                            gcd = a;
                        } else {
                            int big = (gcd >= a) ? gcd : a;
                            int small = (gcd >= a) ? a : gcd;
                            while (small != 0) {
                                int t = big % small;
                                big = small;
                                small = t;
                            }
                            gcd = big;
                        }
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * stride + c] = (gcd == 0) ? 0 : (sum / gcd);
            c++;
        }
    }

    return rows * cols;
}
