/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2807
 * Dataset record id: teacher::codenet_673dabde00850453_variant_a::grounded_direct_v1
 * sample_id: codenet_673dabde00850453_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
float compute_penalized_turnaround(const int *arrival, const int *completion, const int *burst, int n, int stride, int penalty_threshold, int *flags)
{
    if (!arrival || !completion || !burst || !flags || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int i = 0;
    double total = 0.0;

    while (i < n) {
        int idx = i * stride;
        int tat = completion[idx] - arrival[idx];
        int wait = tat - burst[idx];

        if (tat < 0) {
            tat = 0;
            wait = 0;
            flags[idx] = -1;
            total += 0.0;
        } else if (wait > penalty_threshold) {
            total += (double)tat + (double)(wait - penalty_threshold);
            flags[idx] = 2;
        } else if (wait > 0) {
            total += (double)tat + (double)wait * 0.5;
            flags[idx] = 1;
        } else {
            total += (double)tat;
            flags[idx] = 0;
        }

        i++;
    }

    i = 1;
    while (i < n) {
        int idx = i * stride;
        int prev = idx - stride;
        if (flags[idx] > flags[prev] + 1) {
            flags[idx] = flags[prev] + 1;
        }
        i++;
    }

    return (float)(total / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float compute_penalized_turnaround(const int *arrival, const int *completion, const int *burst, int n, int stride,
                                  int penalty_threshold, int *flags)
{
    if (!arrival || !completion || !burst || !flags || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    const size_t nn = (size_t)n;
    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1(nn);
    vfloat64m2_t v_sum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    if (stride == 1) {
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);

            vint32m1_t v_arr = __riscv_vle32_v_i32m1((const int32_t *)(arrival + i), vl);
            vint32m1_t v_comp = __riscv_vle32_v_i32m1((const int32_t *)(completion + i), vl);
            vint32m1_t v_burst = __riscv_vle32_v_i32m1((const int32_t *)(burst + i), vl);

            vint32m1_t v_tat = __riscv_vsub_vv_i32m1(v_comp, v_arr, vl);
            vint32m1_t v_wait = __riscv_vsub_vv_i32m1(v_tat, v_burst, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_tat, 0, vl);
            vbool32_t m_nonneg = __riscv_vmnot_m_b32(m_neg, vl);

            vbool32_t m_pen = __riscv_vmsgt_vx_i32m1_b32(v_wait, penalty_threshold, vl);
            m_pen = __riscv_vmand_mm_b32(m_pen, m_nonneg, vl);

            vbool32_t m_waitpos = __riscv_vmsgt_vx_i32m1_b32(v_wait, 0, vl);
            m_waitpos = __riscv_vmand_mm_b32(m_waitpos, m_nonneg, vl);
            vbool32_t m_not_pen = __riscv_vmnot_m_b32(m_pen, vl);
            m_waitpos = __riscv_vmand_mm_b32(m_waitpos, m_not_pen, vl);

            vint32m1_t v_flags = __riscv_vmv_v_x_i32m1(0, vl);
            v_flags = __riscv_vmerge_vxm_i32m1(v_flags, 1, m_waitpos, vl);
            v_flags = __riscv_vmerge_vxm_i32m1(v_flags, 2, m_pen, vl);
            v_flags = __riscv_vmerge_vxm_i32m1(v_flags, -1, m_neg, vl);
            __riscv_vse32_v_i32m1((int32_t *)(flags + i), v_flags, vl);

            vfloat64m2_t vt = __riscv_vfwcvt_f_x_v_f64m2(v_tat, vl);
            vfloat64m2_t vw = __riscv_vfwcvt_f_x_v_f64m2(v_wait, vl);
            vfloat64m2_t v_contrib = vt;

            vfloat64m2_t v_wait_contrib =
                __riscv_vfadd_vv_f64m2(vt, __riscv_vfmul_vf_f64m2(vw, 0.5, vl), vl);
            v_contrib = __riscv_vmerge_vvm_f64m2(v_contrib, v_wait_contrib, m_waitpos, vl);

            vfloat64m2_t v_th = __riscv_vfmv_v_f_f64m2((double)penalty_threshold, vl);
            vfloat64m2_t v_pen_contrib = __riscv_vfadd_vv_f64m2(vt, __riscv_vfsub_vv_f64m2(vw, v_th, vl), vl);
            v_contrib = __riscv_vmerge_vvm_f64m2(v_contrib, v_pen_contrib, m_pen, vl);

            vfloat64m2_t v_zero = __riscv_vfmv_v_f_f64m2(0.0, vl);
            v_contrib = __riscv_vmerge_vvm_f64m2(v_contrib, v_zero, m_neg, vl);

            v_sum = __riscv_vfadd_vv_f64m2(v_sum, v_contrib, vl);
            i += vl;
        }
    } else {
        const uint32_t step_bytes = (uint32_t)stride * (uint32_t)sizeof(int32_t);
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);

            const size_t base = i * (size_t)stride;
            const int32_t *arrp = (const int32_t *)(arrival + base);
            const int32_t *compp = (const int32_t *)(completion + base);
            const int32_t *burstp = (const int32_t *)(burst + base);
            int32_t *flagsp = (int32_t *)(flags + base);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v_off = __riscv_vmul_vx_u32m1(vid, step_bytes, vl);

            vint32m1_t v_arr = __riscv_vloxei32_v_i32m1(arrp, v_off, vl);
            vint32m1_t v_comp = __riscv_vloxei32_v_i32m1(compp, v_off, vl);
            vint32m1_t v_burst = __riscv_vloxei32_v_i32m1(burstp, v_off, vl);

            vint32m1_t v_tat = __riscv_vsub_vv_i32m1(v_comp, v_arr, vl);
            vint32m1_t v_wait = __riscv_vsub_vv_i32m1(v_tat, v_burst, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_tat, 0, vl);
            vbool32_t m_nonneg = __riscv_vmnot_m_b32(m_neg, vl);

            vbool32_t m_pen = __riscv_vmsgt_vx_i32m1_b32(v_wait, penalty_threshold, vl);
            m_pen = __riscv_vmand_mm_b32(m_pen, m_nonneg, vl);

            vbool32_t m_waitpos = __riscv_vmsgt_vx_i32m1_b32(v_wait, 0, vl);
            m_waitpos = __riscv_vmand_mm_b32(m_waitpos, m_nonneg, vl);
            vbool32_t m_not_pen = __riscv_vmnot_m_b32(m_pen, vl);
            m_waitpos = __riscv_vmand_mm_b32(m_waitpos, m_not_pen, vl);

            vint32m1_t v_flags = __riscv_vmv_v_x_i32m1(0, vl);
            v_flags = __riscv_vmerge_vxm_i32m1(v_flags, 1, m_waitpos, vl);
            v_flags = __riscv_vmerge_vxm_i32m1(v_flags, 2, m_pen, vl);
            v_flags = __riscv_vmerge_vxm_i32m1(v_flags, -1, m_neg, vl);
            __riscv_vsoxei32_v_i32m1(flagsp, v_off, v_flags, vl);

            vfloat64m2_t vt = __riscv_vfwcvt_f_x_v_f64m2(v_tat, vl);
            vfloat64m2_t vw = __riscv_vfwcvt_f_x_v_f64m2(v_wait, vl);
            vfloat64m2_t v_contrib = vt;

            vfloat64m2_t v_wait_contrib =
                __riscv_vfadd_vv_f64m2(vt, __riscv_vfmul_vf_f64m2(vw, 0.5, vl), vl);
            v_contrib = __riscv_vmerge_vvm_f64m2(v_contrib, v_wait_contrib, m_waitpos, vl);

            vfloat64m2_t v_th = __riscv_vfmv_v_f_f64m2((double)penalty_threshold, vl);
            vfloat64m2_t v_pen_contrib = __riscv_vfadd_vv_f64m2(vt, __riscv_vfsub_vv_f64m2(vw, v_th, vl), vl);
            v_contrib = __riscv_vmerge_vvm_f64m2(v_contrib, v_pen_contrib, m_pen, vl);

            vfloat64m2_t v_zero = __riscv_vfmv_v_f_f64m2(0.0, vl);
            v_contrib = __riscv_vmerge_vvm_f64m2(v_contrib, v_zero, m_neg, vl);

            v_sum = __riscv_vfadd_vv_f64m2(v_sum, v_contrib, vl);
            i += vl;
        }
    }

    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(v_sum, v0, vlmax);
    double total = __riscv_vfmv_f_s_f64m1_f64(vred);

    int j = 1;
    while (j < n) {
        int idx = j * stride;
        int prev = idx - stride;
        if (flags[idx] > flags[prev] + 1) {
            flags[idx] = flags[prev] + 1;
        }
        j++;
    }

    return (float)(total / (double)n);
}
