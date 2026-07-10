/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3036
 * Dataset record id: teacher::codenet_70fc6a6210a90a0d_variant_a::grounded_direct_v1
 * sample_id: codenet_70fc6a6210a90a0d_variant_a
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
int gcd_stride_reduce_mark(const int *arr, int n, int stride, int *marks) {
    if (arr == 0 || marks == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = 0;

    while (i < n) {
        int v = *(arr + i);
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
                    int t = a % b;
                    a = b;
                    b = t;
                }
                g = a;
                if (g == 1) {
                    break;
                }
            }
        }

        i += stride;
    }

    i = 0;
    while (i < n) {
        int v = *(arr + i);
        if (v < 0) {
            v = -v;
        }

        if (g > 0 && v != 0 && (v % g) == 0) {
            *(marks + i) = 1;
        } else {
            *(marks + i) = 0;
        }

        i += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_stride_reduce_mark(const int *arr, int n, int stride, int *marks)
{
    if (arr == 0 || marks == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = 0;

    while (i < n) {
        int v = *(arr + i);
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
                    int t = a % b;
                    a = b;
                    b = t;
                }
                g = a;
                if (g == 1) {
                    break;
                }
            }
        }

        i += stride;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(arr + k * stride, byte_stride, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = vzero;
        if (g > 0) {
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vneg, mneg, vl);

            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
            vint32m1_t vmod = __riscv_vrem_vx_i32m1(vabs, g, vl);
            vbool32_t mmod0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
            vbool32_t mm = __riscv_vmand_mm_b32(mnz, mmod0, vl);
            vout = __riscv_vmerge_vxm_i32m1(vzero, 1, mm, vl);
        }
        __riscv_vsse32_v_i32m1(marks + k * stride, byte_stride, vout, vl);

        k += (int)vl;
    }

    return g;
}
