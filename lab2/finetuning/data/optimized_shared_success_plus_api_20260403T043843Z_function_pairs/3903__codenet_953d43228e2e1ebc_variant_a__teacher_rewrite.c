/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3903
 * Dataset record id: teacher::codenet_953d43228e2e1ebc_variant_a::grounded_direct_v1
 * sample_id: codenet_953d43228e2e1ebc_variant_a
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
int smooth_descend_and_sum(int *arr, int n, int stride, int limit) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int pass = 0; pass < n - 1; ++pass) {
        int moved = 0;
        for (int i = pass & 1; i + 1 < n; i += 2) {
            int *p = arr + i;
            if (p[0] < p[1]) {
                int t = p[0];
                p[0] = p[1];
                p[1] = t;
                moved = 1;
            }
        }
        if (!moved) {
            break;
        }
    }

    int reduction = 0;
    for (int i = 0; i < n; i += stride) {
        int *p = arr + i;
        if (*p > limit) {
            reduction += *p - limit;
            *p = limit;
        } else if (*p < -limit) {
            reduction += -limit - *p;
            *p = -limit;
        } else {
            reduction += *p >= 0 ? *p : -*p;
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_descend_and_sum(int *arr, int n, int stride, int limit)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int pass = 0; pass < n - 1; ++pass) {
        int moved = 0;
        for (int i = pass & 1; i + 1 < n; i += 2) {
            int *p = arr + i;
            if (p[0] < p[1]) {
                int t = p[0];
                p[0] = p[1];
                p[1] = t;
                moved = 1;
            }
        }
        if (!moved) {
            break;
        }
    }

    int reduction = 0;
    int count = n / stride + ((n % stride) != 0);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < count; idx += (int)vlmax) {
        int remaining = count - idx;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        int *base = arr + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);

        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, limit, vlmax);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, -limit, vlmax);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vuint32m1_t uv = __riscv_vreinterpret_v_i32m1_u32m1(v);
        vuint32m1_t uv_neg = __riscv_vrsub_vx_u32m1(uv, 0, vlmax);
        vuint32m1_t uabs = __riscv_vmerge_vvm_u32m1(uv, uv_neg, m_neg, vlmax);
        vint32m1_t vabs = __riscv_vreinterpret_v_u32m1_i32m1(uabs);

        vint32m1_t vcontrib = vabs;
        vint32m1_t vabs_minus_limit = __riscv_vsub_vx_i32m1(vabs, limit, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vabs_minus_limit, m_lo, vlmax);
        vint32m1_t v_minus_limit = __riscv_vsub_vx_i32m1(v, limit, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, v_minus_limit, m_hi, vlmax);

        vint32m1_t vout = v;
        vout = __riscv_vmerge_vxm_i32m1(vout, -limit, m_lo, vlmax);
        vout = __riscv_vmerge_vxm_i32m1(vout, limit, m_hi, vlmax);

        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, vcontrib, vlmax);
        __riscv_vsse32_v_i32m1_m(m, base, byte_stride, vout, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    reduction = __riscv_vmv_x_s_i32m1_i32(vred);

    return reduction;
}
