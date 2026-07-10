/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4172
 * Dataset record id: teacher::codenet_a02ba50d6f43b8a6_variant_a::grounded_direct_v1
 * sample_id: codenet_a02ba50d6f43b8a6_variant_a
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
long long reduce_strided_conditional(const int *x, const int *w, int n, int stride_x, int stride_w, int cutoff, int *selected_count) {
    long long sum = 0;
    int count = 0;

    if (n <= 0 || stride_x <= 0 || stride_w <= 0) {
        if (selected_count) {
            *selected_count = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int xv = x[i * stride_x];
        int wv = w[i * stride_w];
        int term = xv * wv;

        if (term >= cutoff) {
            sum += (long long)term;
            ++count;
        } else {
            sum -= (long long)(cutoff - term);
        }
    }

    if (selected_count) {
        *selected_count = count;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_conditional(const int *x, const int *w, int n, int stride_x, int stride_w, int cutoff, int *selected_count)
{
    long long sum = 0;
    int count = 0;

    if (n <= 0 || stride_x <= 0 || stride_w <= 0) {
        if (selected_count) {
            *selected_count = 0;
        }
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vbool32_t m_all = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vlmax, vlmax);

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);

    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vcnt_acc = vzero32;

    ptrdiff_t sx_bytes = (ptrdiff_t)stride_x * (ptrdiff_t)sizeof(int);
    ptrdiff_t sw_bytes = (ptrdiff_t)stride_w * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += (int)vlmax) {
        int rem = n - i;
        const int32_t *x_ptr = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride_x);
        const int32_t *w_ptr = (const int32_t *)(w + (ptrdiff_t)i * (ptrdiff_t)stride_w);

        vint32m1_t vxv;
        vint32m1_t vwv;
        vbool32_t m_active = m_all;

        if (rem >= (int)vlmax) {
            vxv = (stride_x == 1) ? __riscv_vle32_v_i32m1(x_ptr, vlmax)
                                  : __riscv_vlse32_v_i32m1(x_ptr, sx_bytes, vlmax);
            vwv = (stride_w == 1) ? __riscv_vle32_v_i32m1(w_ptr, vlmax)
                                  : __riscv_vlse32_v_i32m1(w_ptr, sw_bytes, vlmax);
        } else {
            m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            if (stride_x == 1) {
                vxv = __riscv_vle32_v_i32m1_m(m_active, x_ptr, vlmax);
            } else {
                vxv = __riscv_vlse32_v_i32m1_m(m_active, x_ptr, sx_bytes, vlmax);
            }
            if (stride_w == 1) {
                vwv = __riscv_vle32_v_i32m1_m(m_active, w_ptr, vlmax);
            } else {
                vwv = __riscv_vlse32_v_i32m1_m(m_active, w_ptr, sw_bytes, vlmax);
            }
            vxv = __riscv_vmerge_vvm_i32m1(vzero32, vxv, m_active, vlmax);
            vwv = __riscv_vmerge_vvm_i32m1(vzero32, vwv, m_active, vlmax);
        }

        vint32m1_t vterm = __riscv_vmul_vv_i32m1(vxv, vwv, vlmax);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vterm, (int32_t)cutoff, vlmax);
        if (rem < (int)vlmax) {
            m_ge = __riscv_vmand_mm_b32(m_ge, m_active, vlmax);
        }

        vint32m1_t vterm_minus_cutoff = __riscv_vsub_vx_i32m1(vterm, (int32_t)cutoff, vlmax);
        vint32m1_t vcontrib32 = __riscv_vmerge_vvm_i32m1(vterm_minus_cutoff, vterm, m_ge, vlmax);
        if (rem < (int)vlmax) {
            vcontrib32 = __riscv_vmerge_vvm_i32m1(vzero32, vcontrib32, m_active, vlmax);
        }

        vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib32, vlmax);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vcontrib64, vlmax);

        vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero32, vone32, m_ge, vlmax);
        vcnt_acc = __riscv_vadd_vv_i32m1(vcnt_acc, vinc, vlmax);
    }

    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

    vint32m1_t vcnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero32, vlmax);
    count = (int)__riscv_vmv_x_s_i32m1_i32(vcnt_red);

    if (selected_count) {
        *selected_count = count;
    }

    return sum;
}
