/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5499
 * Dataset record id: teacher::codenet_da846b3e3918fa01_variant_a::grounded_direct_v1
 * sample_id: codenet_da846b3e3918fa01_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double accumulate_strided_clamped_diff(const double *a, const double *b, double *prefix_sum, int n, int stride, double clamp_val) {
    double total = 0.0;
    int out_idx = 0;

    if (!a || !b || !prefix_sum || n <= 0 || stride <= 0) {
        return 0.0;
    }

    for (int i = 0; i < n; i += stride) {
        double v = a[i] - b[i];
        if (v > clamp_val) {
            v = clamp_val;
        } else if (v < -clamp_val) {
            v = -clamp_val;
        }
        total += v;
        prefix_sum[out_idx++] = total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_strided_clamped_diff(const double *a, const double *b, double *prefix_sum, int n, int stride, double clamp_val)
{
    if (!a || !b || !prefix_sum || n <= 0 || stride <= 0) {
        return 0.0;
    }

    const int count = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    const double neg_clamp = -clamp_val;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    double base = 0.0;

    for (int idx = 0; idx < count; ) {
        const size_t vl = __riscv_vsetvl_e64m1((size_t)(count - idx));
        const double *pa = a + (ptrdiff_t)idx * (ptrdiff_t)stride;
        const double *pb = b + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vfloat64m1_t va = __riscv_vlse64_v_f64m1(pa, byte_stride, vl);
        vfloat64m1_t vb = __riscv_vlse64_v_f64m1(pb, byte_stride, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(va, vb, vl);

        vbool64_t m_hi = __riscv_vmfgt_vf_f64m1_b64(vdiff, clamp_val, vl);
        vbool64_t m_lo = __riscv_vmflt_vf_f64m1_b64(vdiff, neg_clamp, vl);
        m_lo = __riscv_vmand_mm_b64(m_lo, __riscv_vmnot_m_b64(m_hi, vl), vl);

        vfloat64m1_t vclamped = __riscv_vfmerge_vfm_f64m1(vdiff, clamp_val, m_hi, vl);
        vclamped = __riscv_vfmerge_vfm_f64m1(vclamped, neg_clamp, m_lo, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, vclamped, vl);

        vfloat64m1_t pref = vclamped;
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vfloat64m1_t slid = __riscv_vslideup_vx_f64m1(vzero, pref, shift, vl);
            pref = __riscv_vfadd_vv_f64m1(pref, slid, vl);
        }

        vfloat64m1_t vout = __riscv_vfadd_vf_f64m1(pref, base, vl);
        __riscv_vse64_v_f64m1(prefix_sum + idx, vout, vl);

        base = prefix_sum[idx + (int)vl - 1];
        idx += (int)vl;
    }

    vfloat64m1_t vred =
        __riscv_vfredusum_vs_f64m1_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
    double total = __riscv_vfmv_f_s_f64m1_f64(vred);
    if (total != total) {
        return total;
    }
    return base;
}
