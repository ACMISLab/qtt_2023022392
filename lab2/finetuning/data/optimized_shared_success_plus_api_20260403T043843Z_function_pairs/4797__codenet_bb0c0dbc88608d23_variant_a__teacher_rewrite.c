/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4797
 * Dataset record id: teacher::codenet_bb0c0dbc88608d23_variant_a::grounded_direct_v1
 * sample_id: codenet_bb0c0dbc88608d23_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int stride_gcd_filter_transform(const int *src, int *dst, int n, int stride, int threshold) {
    int i = 0;
    int g = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int v = src[i];
        if (v > threshold && v > 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (a != 0) {
                    int tmp = a;
                    a = b % a;
                    b = tmp;
                }
                g = b;
                if (g == 1) {
                    break;
                }
            }
        }
        i += stride;
    }

    i = 0;
    while (i < n) {
        int v = src[i];
        if (v > threshold && g > 1) {
            dst[i] = v / g;
        } else if (v > threshold) {
            dst[i] = v - threshold;
        } else {
            dst[i] = v;
        }
        i++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_filter_transform(const int *src, int *dst, int n, int stride, int threshold)
{
    int i = 0;
    int g = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int v = src[i];
        if (v > threshold && v > 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (a != 0) {
                    int tmp = a;
                    a = b % a;
                    b = tmp;
                }
                g = b;
                if (g == 1) {
                    break;
                }
            }
        }
        i += stride;
    }

    i = 0;
    if (g > 1) {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vsrc, threshold, vl);
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vsrc, g, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vsrc, vdiv, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);
            i += (int)vl;
        }
    } else {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vsrc, threshold, vl);
            vint32m1_t vsub = __riscv_vsub_vx_i32m1(vsrc, threshold, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vsrc, vsub, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);
            i += (int)vl;
        }
    }

    return g;
}
