/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3002
 * Dataset record id: teacher::codenet_6f72a01fd570778e_variant_a::grounded_direct_v1
 * sample_id: codenet_6f72a01fd570778e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int gcd_reduce_stride(const int *arr, int n, int stride) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = *(arr + i * stride);
    if (g < 0) {
        g = -g;
    }

    i = 1;
    while (i < n) {
        int b = *(arr + i * stride);
        if (b < 0) {
            b = -b;
        }

        if (g == 0) {
            g = b;
        } else if (b != 0) {
            int a = g;
            while (b != 0) {
                int c = a % b;
                a = b;
                b = c;
            }
            g = a;
        }

        i++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g0 = *(arr + 0 * stride);
    if (g0 < 0) {
        g0 = -g0;
    }

    if (n == 1) {
        return g0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - 1));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx =
            __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
        vx = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vx, sign, vl), sign, vl);

        vint32m1_t a = vacc;
        vint32m1_t b = vx;
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
        while (__riscv_vcpop_m_b32(m, vl) != 0) {
            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(m, a, b, vl);
            a = __riscv_vmerge_vvm_i32m1(a, b, m, vl);
            b = __riscv_vmerge_vvm_i32m1(b, rem, m, vl);
            m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
        }
        vacc = a;

        i += (int)vl;
    }

    size_t vl = vlmax;
    while (vl > 1) {
        size_t vl2 = (vl + 1) >> 1;
        vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vacc, vl2, vl);

        vint32m1_t a = vacc;
        vint32m1_t b = vshift;
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl2);
        while (__riscv_vcpop_m_b32(m, vl2) != 0) {
            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(m, a, b, vl2);
            a = __riscv_vmerge_vvm_i32m1(a, b, m, vl2);
            b = __riscv_vmerge_vvm_i32m1(b, rem, m, vl2);
            m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl2);
        }
        vacc = a;
        vl = vl2;
    }

    int g = g0;
    int b = __riscv_vmv_x_s_i32m1_i32(vacc);
    if (g == 0) {
        g = b;
    } else if (b != 0) {
        int a = g;
        while (b != 0) {
            int c = a % b;
            a = b;
            b = c;
        }
        g = a;
    }

    return g;
}
