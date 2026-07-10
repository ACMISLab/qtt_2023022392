/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4224
 * Dataset record id: teacher::codenet_a1f5a2f1855b8a71_variant_a::grounded_direct_v1
 * sample_id: codenet_a1f5a2f1855b8a71_variant_a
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
int analyze_stride_triplets(const int *arr, int n, int stride, int *flags, int *residual_sum) {
    int hits = 0;
    int w = 0;
    int total_residual = 0;

    if (residual_sum != 0) {
        *residual_sum = 0;
    }
    if (arr == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i + 2 * stride < n; ++i) {
        long long a = arr[i];
        long long b = arr[i + stride];
        long long c = arr[i + 2 * stride];

        long long s0 = a * a;
        long long s1 = b * b;
        long long s2 = c * c;
        long long hyp = s0;
        long long legs = s1 + s2;

        if (s1 > hyp) {
            hyp = s1;
            legs = s0 + s2;
        }
        if (s2 > hyp) {
            hyp = s2;
            legs = s0 + s1;
        }

        if (hyp == legs) {
            flags[w] = 1;
            hits += 1;
        } else if (hyp < legs) {
            flags[w] = 2;
        } else {
            flags[w] = 0;
        }

        {
            long long d = hyp - legs;
            if (d < 0) {
                d = -d;
            }
            if (d > 2147483647LL - total_residual) {
                total_residual = 2147483647;
            } else {
                total_residual += (int)d;
            }
        }

        w += 1;
    }

    if (residual_sum != 0) {
        *residual_sum = total_residual;
    }
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_stride_triplets(const int *arr, int n, int stride, int *flags, int *residual_sum)
{
    int hits = 0;
    int w = 0;
    int total_residual = 0;

    if (residual_sum != 0) {
        *residual_sum = 0;
    }
    if (arr == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int count = n - 2 * stride;
    if (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
        const vint64m2_t vzero_i64 = __riscv_vmv_v_x_i64m2(0, vl);

        const vuint64m2_t vone_u64 = __riscv_vmv_v_x_u64m2(1, vl);
        const vuint64m1_t vzero_u64m1 = __riscv_vmv_v_x_u64m1(0, 1);

        const vint32m1_t vtwo_i32 = __riscv_vmv_v_x_i32m1(2, vl);
        const vint32m1_t vone_i32 = __riscv_vmv_v_x_i32m1(1, vl);

        vuint64m2_t vhits_acc = __riscv_vmv_v_x_u64m2(0, vl);
        vuint64m2_t vres_acc = __riscv_vmv_v_x_u64m2(0, vl);

        for (int i = 0; i < count; i += (int)vl) {
            const int rem = count - i;
            vbool32_t m_active;
            if ((size_t)rem < vl) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vl);
            } else {
                m_active = __riscv_vmset_m_b32(vl);
            }

            const vint32m1_t va = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(arr + i), vl);
            const vint32m1_t vb = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(arr + i + stride), vl);
            const vint32m1_t vc = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(arr + i + 2 * stride), vl);

            const vint64m2_t s0 = __riscv_vwmul_vv_i64m2(va, va, vl);
            const vint64m2_t s1 = __riscv_vwmul_vv_i64m2(vb, vb, vl);
            const vint64m2_t s2 = __riscv_vwmul_vv_i64m2(vc, vc, vl);

            vint64m2_t hyp = s0;
            vint64m2_t legs = __riscv_vadd_vv_i64m2(s1, s2, vl);

            const vbool32_t m_s1_gt = __riscv_vmslt_vv_i64m2_b32(hyp, s1, vl);
            hyp = __riscv_vmerge_vvm_i64m2(hyp, s1, m_s1_gt, vl);
            legs = __riscv_vmerge_vvm_i64m2(legs, __riscv_vadd_vv_i64m2(s0, s2, vl), m_s1_gt, vl);

            const vbool32_t m_s2_gt = __riscv_vmslt_vv_i64m2_b32(hyp, s2, vl);
            hyp = __riscv_vmerge_vvm_i64m2(hyp, s2, m_s2_gt, vl);
            legs = __riscv_vmerge_vvm_i64m2(legs, __riscv_vadd_vv_i64m2(s0, s1, vl), m_s2_gt, vl);

            const vbool32_t m_eq = __riscv_vmseq_vv_i64m2_b32(hyp, legs, vl);
            const vbool32_t m_lt = __riscv_vmslt_vv_i64m2_b32(hyp, legs, vl);

            const vbool32_t m_hit = __riscv_vmand_mm_b32(m_active, m_eq, vl);
            const vbool32_t m_lt_act = __riscv_vmand_mm_b32(m_active, m_lt, vl);

            vint32m1_t vflag = __riscv_vmv_v_x_i32m1(0, vl);
            vflag = __riscv_vmerge_vvm_i32m1(vflag, vtwo_i32, m_lt_act, vl);
            vflag = __riscv_vmerge_vvm_i32m1(vflag, vone_i32, m_hit, vl);
            __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(flags + w), vflag, vl);

            vhits_acc = __riscv_vadd_vv_u64m2_m(m_hit, vhits_acc, vone_u64, vl);

            const vint64m2_t vdiff = __riscv_vsub_vv_i64m2(hyp, legs, vl);
            const vbool32_t m_diff_neg = __riscv_vmslt_vv_i64m2_b32(vdiff, vzero_i64, vl);
            const vint64m2_t vdiff_neg = __riscv_vneg_v_i64m2(vdiff, vl);
            const vint64m2_t vabsdiff = __riscv_vmerge_vvm_i64m2(vdiff, vdiff_neg, m_diff_neg, vl);
            const vuint64m2_t vabs_u = __riscv_vreinterpret_v_i64m2_u64m2(vabsdiff);

            vres_acc = __riscv_vadd_vv_u64m2_m(m_active, vres_acc, vabs_u, vl);
            vres_acc = __riscv_vminu_vx_u64m2(vres_acc, 2147483647UL, vl);

            w += (int)vl;
        }

        vuint64m1_t vhits_red = __riscv_vredsum_vs_u64m2_u64m1(vhits_acc, vzero_u64m1, vl);
        hits = (int)__riscv_vmv_x_s_u64m1_u64(vhits_red);

        vuint64m1_t vres_red = __riscv_vredsum_vs_u64m2_u64m1(vres_acc, vzero_u64m1, vl);
        unsigned long long res_total = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vres_red);
        total_residual = (res_total > 2147483647ULL) ? 2147483647 : (int)res_total;
    }

    if (residual_sum != 0) {
        *residual_sum = total_residual;
    }
    return hits;
}
