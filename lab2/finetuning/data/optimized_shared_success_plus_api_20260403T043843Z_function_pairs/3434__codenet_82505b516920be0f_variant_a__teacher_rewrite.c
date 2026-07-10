/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3434
 * Dataset record id: teacher::codenet_82505b516920be0f_variant_a::grounded_direct_v1
 * sample_id: codenet_82505b516920be0f_variant_a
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
double strided_quadratic_accumulate(float *values, int length, int step, float clamp) {
    double total = 0.0;

    if (values == 0 || length <= 0 || step <= 0) {
        return 0.0;
    }

    for (int i = 1; step * i <= length - step; ++i) {
        int idx = step * i;
        float v = values[idx];
        float delta = v - clamp;
        long long q = (long long)idx * (long long)idx;

        if (delta > 0.0f) {
            values[idx] = v - 0.5f * clamp;
            total += (double)delta * (double)q;
        } else {
            values[idx] = v + 0.25f * clamp;
            total += (double)(-delta) * (double)(q + step);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double strided_quadratic_accumulate(float *values, int length, int step, float clamp)
{
    if (values == 0 || length <= 0 || step <= 0) {
        return 0.0;
    }

    int max_i = (length - step) / step;
    if (max_i < 1) {
        return 0.0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);
    const float quarter_clamp = 0.25f * clamp;
    const float out_diff = -0.75f * clamp;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)max_i);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 1; i <= max_i; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_i - i + 1));
        int idx0 = step * i;

        vfloat32m1_t v = __riscv_vlse32_v_f32m1(values + idx0, byte_stride, vl);
        vfloat32m1_t delta = __riscv_vfsub_vf_f32m1(v, clamp, vl);
        vbool32_t m_pos = __riscv_vmfgt_vf_f32m1_b32(delta, 0.0f, vl);

        vfloat32m1_t vout = __riscv_vfadd_vf_f32m1(v, quarter_clamp, vl);
        vout = __riscv_vfadd_vf_f32m1_m(m_pos, vout, out_diff, vl);
        __riscv_vsse32_v_f32m1(values + idx0, byte_stride, vout, vl);

        vfloat32m1_t absd = __riscv_vfabs_v_f32m1(delta, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
        vuint64m2_t idx = __riscv_vwmulu_vx_u64m2(vi, (unsigned int)step, vl);
        vuint64m2_t q = __riscv_vmul_vv_u64m2(idx, idx, vl);

        vfloat64m2_t qd = __riscv_vfcvt_f_xu_v_f64m2(q, vl);
        vfloat64m2_t q_plus = __riscv_vfadd_vf_f64m2(qd, (double)step, vl);
        vfloat64m2_t factor = __riscv_vmerge_vvm_f64m2(q_plus, qd, m_pos, vl);

        vfloat64m2_t absd64 = __riscv_vfwcvt_f_f_v_f64m2(absd, vl);
        vfloat64m2_t contrib = __riscv_vfmul_vv_f64m2(absd64, factor, vl);
        vacc = __riscv_vfadd_vv_f64m2_tu(vacc, vacc, contrib, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
