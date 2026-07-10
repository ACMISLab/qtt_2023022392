/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3972
 * Dataset record id: teacher::codenet_98555c7b1e817c0c_variant_a::grounded_direct_v1
 * sample_id: codenet_98555c7b1e817c0c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int stride_clip_by_gcd(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0) return 0;
    if (limit < 0) limit = -limit;

    int idx = 0;
    int g = 0;
    while (idx < n) {
        int v = arr[idx];
        if (v < 0) v = -v;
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
            }
        }
        idx += stride;
    }

    if (g == 0) return 0;

    int changed = 0;
    idx = 0;
    while (idx < n) {
        int *p = arr + idx;
        if (*p > limit) {
            int d = *p - limit;
            int q = d / g;
            if (d % g != 0) q += 1;
            *p -= q * g;
            changed += 1;
        } else if (*p < -limit) {
            int d = (-limit) - *p;
            int q = d / g;
            if (d % g != 0) q += 1;
            *p += q * g;
            changed += 1;
        }
        idx += stride;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_clip_by_gcd(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0) return 0;
    if (limit < 0) limit = -limit;

    int count = n / stride + ((n % stride) != 0);
    int g = 0;

    for (int k = 0; k < count; ++k) {
        int v = arr[(ptrdiff_t)k * (ptrdiff_t)stride];
        if (v < 0) v = -v;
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
            }
        }
    }

    if (g == 0) return 0;

    const int neg_limit = -limit;
    const int gp1 = g - 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t remaining = (size_t)count;
    int32_t *base = (int32_t *)arr;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vchanged = __riscv_vmv_v_x_u32m1(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t x = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(x, limit, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(x, neg_limit, vl);

        vint32m1_t d_gt = __riscv_vsub_vx_i32m1(x, limit, vl);
        d_gt = __riscv_vadd_vx_i32m1(d_gt, gp1, vl);
        vint32m1_t q_gt = __riscv_vdiv_vx_i32m1(d_gt, g, vl);
        vint32m1_t delta_gt = __riscv_vmul_vx_i32m1(q_gt, g, vl);
        x = __riscv_vsub_vv_i32m1_m(m_gt, x, delta_gt, vl);
        vchanged = __riscv_vadd_vx_u32m1_m(m_gt, vchanged, 1u, vl);

        vint32m1_t d_lt = __riscv_vrsub_vx_i32m1(x, neg_limit, vl);
        d_lt = __riscv_vadd_vx_i32m1(d_lt, gp1, vl);
        vint32m1_t q_lt = __riscv_vdiv_vx_i32m1(d_lt, g, vl);
        vint32m1_t delta_lt = __riscv_vmul_vx_i32m1(q_lt, g, vl);
        x = __riscv_vadd_vv_i32m1_m(m_lt, x, delta_lt, vl);
        vchanged = __riscv_vadd_vx_u32m1_m(m_lt, vchanged, 1u, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, x, vl);
        base += (ptrdiff_t)vl * (ptrdiff_t)stride;
        remaining -= vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vchanged, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
