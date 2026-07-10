/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0392
 * Dataset record id: teacher::codenet_0777f098deda5faf_variant_b::grounded_direct_v1
 * sample_id: codenet_0777f098deda5faf_variant_b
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
int normalize_rows_by_gcd(const unsigned int *src, unsigned int *dst, int rows, int cols) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        unsigned int row_gcd = 0;
        int c = 0;

        while (c < cols) {
            unsigned int v = src[r * cols + c];
            if (v != 0U) {
                if (row_gcd == 0U) {
                    row_gcd = v;
                } else {
                    unsigned int a = row_gcd;
                    unsigned int b = v;
                    while (b != 0U) {
                        unsigned int t = b;
                        b = a % b;
                        a = t;
                    }
                    row_gcd = a;
                }
            }
            c++;
        }

        c = 0;
        if (row_gcd == 0U) {
            while (c < cols) {
                dst[r * cols + c] = 0U;
                c++;
            }
        } else {
            while (c < cols) {
                dst[r * cols + c] = src[r * cols + c] / row_gcd;
                c++;
            }
        }

        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_rows_by_gcd(const unsigned int *src, unsigned int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        unsigned int row_gcd = 0U;
        int row_base = r * cols;
        const unsigned int *row_src = src + row_base;
        unsigned int *row_dst = dst + row_base;

        for (int c = 0; c < cols && row_gcd != 1U; ++c) {
            unsigned int v = row_src[c];
            if (v != 0U) {
                if (row_gcd == 0U) {
                    row_gcd = v;
                } else {
                    unsigned int a = row_gcd;
                    unsigned int b = v;
                    while (b != 0U) {
                        unsigned int t = b;
                        b = a % b;
                        a = t;
                    }
                    row_gcd = a;
                }
            }
        }

        if (row_gcd == 0U) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0U, vl);
                __riscv_vse32_v_u32m1(row_dst + c, vz, vl);
                c += (int)vl;
            }
        } else if (row_gcd == 1U) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vuint32m1_t vv = __riscv_vle32_v_u32m1(row_src + c, vl);
                __riscv_vse32_v_u32m1(row_dst + c, vv, vl);
                c += (int)vl;
            }
        } else if ((row_gcd & (row_gcd - 1U)) == 0U) {
            unsigned int shift = (unsigned int)__builtin_ctz(row_gcd);
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vuint32m1_t vv = __riscv_vle32_v_u32m1(row_src + c, vl);
                vv = __riscv_vsrl_vx_u32m1(vv, shift, vl);
                __riscv_vse32_v_u32m1(row_dst + c, vv, vl);
                c += (int)vl;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                row_dst[c] = row_src[c] / row_gcd;
            }
        }

        r++;
    }

    return 0;
}
