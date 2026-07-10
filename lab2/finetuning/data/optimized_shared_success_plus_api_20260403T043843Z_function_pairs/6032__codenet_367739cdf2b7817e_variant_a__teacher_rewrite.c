/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6032
 * Dataset record id: teacher::codenet_367739cdf2b7817e_variant_a::whitelist_strict_v1
 * sample_id: codenet_367739cdf2b7817e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long update_mirrored_stride_reduce(int *a, int n, int stride, int trigger)
{
    long long sum = 0;
    int i;
    int threshold;

    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    threshold = trigger < 0 ? -trigger : trigger;

    for (i = 0; i < n / 2; i += stride) {
        int j = n - 1 - i;
        int left = a[i];
        int right = a[j];
        int delta = right - left;

        if (delta > threshold) {
            a[i] = left + delta / 2;
        } else if (delta < -threshold) {
            a[j] = right - delta / 2;
        } else {
            a[i] = left + right - threshold;
            a[j] = right - left;
        }

        sum += (long long)a[i] + (long long)a[j];
    }

    for (i = 0; i < n; ++i) {
        int v = *(a + i);
        if ((i % stride) == 0 && v < threshold) {
            v += threshold;
            a[i] = v;
        }
        sum += (long long)v * (long long)(i + 1);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long update_mirrored_stride_reduce(int *a, int n, int stride, int trigger)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int threshold = trigger < 0 ? -trigger : trigger;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    const long byte_stride = (long)stride * (long)sizeof(int32_t);
    const int half = n / 2;

    for (int i = 0; i < half;) {
        const int remaining_pairs = (half - i + stride - 1) / stride;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_pairs);

        int32_t *left_base = (int32_t *)(void *)(a + i);
        int32_t *right_base = (int32_t *)(void *)(a + (n - 1 - i));

        const vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_base, byte_stride, vl);
        const vint32m1_t vright = __riscv_vlse32_v_i32m1(right_base, -byte_stride, vl);
        const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vright, vleft, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdelta, 1, vl);
        {
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
            vint32m1_t vand1 = __riscv_vand_vx_i32m1(vdelta, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
            vbool32_t m_neg_odd = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
            vhalf = __riscv_vadd_vx_i32m1_m(m_neg_odd, vhalf, 1, vl);
        }

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, threshold, vl);
        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdelta, -threshold, vl);
        const vbool32_t m_else = __riscv_vmnot_m_b32(__riscv_vmor_mm_b32(m_gt, m_lt, vl), vl);

        const vint32m1_t vleft_gt = __riscv_vadd_vv_i32m1(vleft, vhalf, vl);
        const vint32m1_t vright_lt = __riscv_vsub_vv_i32m1(vright, vhalf, vl);

        const vint32m1_t vleft_else =
            __riscv_vsub_vx_i32m1(__riscv_vadd_vv_i32m1(vleft, vright, vl), threshold, vl);
        const vint32m1_t vright_else = __riscv_vsub_vv_i32m1(vright, vleft, vl);

        vint32m1_t vleft_new = __riscv_vmerge_vvm_i32m1(vleft, vleft_gt, m_gt, vl);
        vleft_new = __riscv_vmerge_vvm_i32m1(vleft_new, vleft_else, m_else, vl);

        vint32m1_t vright_new = __riscv_vmerge_vvm_i32m1(vright, vright_lt, m_lt, vl);
        vright_new = __riscv_vmerge_vvm_i32m1(vright_new, vright_else, m_else, vl);

        __riscv_vsse32_v_i32m1(left_base, byte_stride, vleft_new, vl);
        __riscv_vsse32_v_i32m1(right_base, -byte_stride, vright_new, vl);

        vint64m2_t pair_sum = __riscv_vadd_vv_i64m2(__riscv_vsext_vf2_i64m2(vleft_new, vl),
                                                    __riscv_vsext_vf2_i64m2(vright_new, vl), vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, pair_sum, vl);

        i += (int)((size_t)vl * (size_t)stride);
    }

    {
        const size_t count = ((size_t)(n - 1) / (size_t)stride) + 1;
        for (size_t k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e32m1(count - k);
            size_t base = k * (size_t)stride;

            vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(const void *)(a + base), byte_stride, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vx, threshold, vl);
            vint32m1_t vnew = __riscv_vadd_vx_i32m1(vx, threshold, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vx, vnew, m_lt, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(void *)(a + base), byte_stride, vout, vl);

            k += vl;
        }
    }

    {
        size_t i = 0;
        const size_t nn = (size_t)n;
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(a + i), vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vx, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx1_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
            vint32m1_t idx1_s = __riscv_vreinterpret_v_u32m1_i32m1(idx1_u);
            vint64m2_t idx1_64 = __riscv_vwadd_vx_i64m2(idx1_s, 0, vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vmul_vv_i64m2(v64, idx1_64, vl), vl);
            i += vl;
        }
    }

    return (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
}
