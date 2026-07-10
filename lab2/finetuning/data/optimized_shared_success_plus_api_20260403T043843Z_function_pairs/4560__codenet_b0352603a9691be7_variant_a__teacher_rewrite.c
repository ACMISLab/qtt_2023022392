/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4560
 * Dataset record id: teacher::codenet_b0352603a9691be7_variant_a::grounded_direct_v1
 * sample_id: codenet_b0352603a9691be7_variant_a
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
int strided_delta_filter(const int *baseline, const int *probe, int n, int step, int gain, int *accum_out) {
    int i;
    int accepted = 0;
    int accum = 0;

    if (n <= 0 || step <= 0) {
        if (accum_out) {
            *accum_out = 0;
        }
        return 0;
    }

    for (i = 0; i < n; ++i) {
        int idx = i * step;
        int delta = probe[idx] - baseline[idx];

        if (delta > gain) {
            accum += delta;
            accepted++;
        } else if (delta < -gain) {
            accum -= (-delta - gain);
        } else {
            accum += gain - delta;
        }
    }

    if (accum_out) {
        *accum_out = accum;
    }
    return accepted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_delta_filter(const int *baseline, const int *probe, int n, int step, int gain, int *accum_out)
{
    if (n <= 0 || step <= 0) {
        if (accum_out) {
            *accum_out = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vgain = __riscv_vmv_v_x_i32m1((int32_t)gain, vlmax);

    const int ngain = -gain;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vprobe = __riscv_vlse32_v_i32m1(probe + (ptrdiff_t)i * (ptrdiff_t)step, byte_stride, vl);
        vint32m1_t vbase = __riscv_vlse32_v_i32m1(baseline + (ptrdiff_t)i * (ptrdiff_t)step, byte_stride, vl);

        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vprobe, vbase, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, gain, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdelta, ngain, vl);

        vbool32_t m_not_gt = __riscv_vmnot_m_b32(m_gt, vl);
        vbool32_t m_lt_only = __riscv_vmand_mm_b32(m_lt, m_not_gt, vl);

        vint32m1_t vcontrib = __riscv_vsub_vv_i32m1(vgain, vdelta, vl);
        vint32m1_t v2delta = __riscv_vadd_vv_i32m1(vdelta, vdelta, vl);

        vcontrib = __riscv_vadd_vv_i32m1_m(m_lt_only, vcontrib, v2delta, vl);

        vint32m1_t v2delta_minus_gain = __riscv_vsub_vv_i32m1(v2delta, vgain, vl);
        vcontrib = __riscv_vadd_vv_i32m1_m(m_gt, vcontrib, v2delta_minus_gain, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(m_gt, vcnt, 1, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    vint32m1_t vcntsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);

    int accum = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    int accepted = (int)__riscv_vmv_x_s_i32m1_i32(vcntsum);

    if (accum_out) {
        *accum_out = accum;
    }
    return accepted;
}
