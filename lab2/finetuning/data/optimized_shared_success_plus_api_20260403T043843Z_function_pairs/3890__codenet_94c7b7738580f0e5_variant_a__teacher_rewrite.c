/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3890
 * Dataset record id: teacher::codenet_94c7b7738580f0e5_variant_a::grounded_direct_v1
 * sample_id: codenet_94c7b7738580f0e5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int smooth_strided_series(const int *a, int *out, int n, int stride, int limit) {
    if (a == 0 || out == 0 || n <= 0 || stride <= 0) return 0;

    int i = 0;
    int prev = a[0];
    int acc = 0;

    while (i < n) {
        int cur = a[i * stride];
        int blended = cur + prev;

        if (blended > limit) {
            out[i] = limit + (blended - limit) / 2;
        } else if (blended < -limit) {
            out[i] = -limit + (blended + limit) / 2;
        } else {
            out[i] = blended;
        }

        if ((i & 1) == 1 && out[i] > out[i - 1]) {
            out[i] = out[i - 1];
        }

        acc += out[i];
        prev = cur;
        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_strided_series(const int *a, int *out, int n, int stride, int limit)
{
    if (a == 0 || out == 0 || n <= 0 || stride <= 0) return 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 0;
    int prev = a[0];
    int prev_out = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    int32_t acc_buf[vlmax];
    vint32m1_t vacc_init = __riscv_vmv_v_x_i32m1(0, vlmax);
    __riscv_vse32_v_i32m1((int32_t *)acc_buf, vacc_init, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *a_ptr = (const int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(a_ptr, byte_stride, vl);
        vint32m1_t vprevcur = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
        vint32m1_t vblended = __riscv_vadd_vv_i32m1(vcur, vprevcur, vl);

        vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg_limit = __riscv_vsub_vv_i32m1(vzero_i, vlimit, vl);

        vbool32_t m_hi = __riscv_vmslt_vv_i32m1_b32(vlimit, vblended, vl);
        vbool32_t m_lo = __riscv_vmslt_vv_i32m1_b32(vblended, vneg_limit, vl);

        vint32m1_t vdiff_hi = __riscv_vsub_vv_i32m1(vblended, vlimit, vl);
        vint32m1_t vhalf_hi = __riscv_vsra_vx_i32m1(vdiff_hi, 1, vl);
        vint32m1_t vval_hi = __riscv_vadd_vv_i32m1(vlimit, vhalf_hi, vl);

        vint32m1_t vdiff_lo = __riscv_vadd_vv_i32m1(vblended, vlimit, vl);
        vint32m1_t vhalf_lo = __riscv_vsra_vx_i32m1(vdiff_lo, 1, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vdiff_lo, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff_lo, 0, vl);
        vbool32_t m_corr = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
        vhalf_lo = __riscv_vadd_vx_i32m1_m(m_corr, vhalf_lo, 1, vl);
        vint32m1_t vval_lo = __riscv_vadd_vv_i32m1(vneg_limit, vhalf_lo, vl);

        vint32m1_t vout = vblended;
        vout = __riscv_vmerge_vvm_i32m1(vout, vval_hi, m_hi, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vval_lo, m_lo, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vindex, 1u, vl);
        vint32m1_t vpar_i = __riscv_vreinterpret_v_u32m1_i32m1(vpar);
        vbool32_t m_odd_idx = __riscv_vmsne_vx_i32m1_b32(vpar_i, 0, vl);

        vint32m1_t vprev_out = __riscv_vslide1up_vx_i32m1(vout, prev_out, vl);
        vbool32_t m_prev_lt = __riscv_vmslt_vv_i32m1_b32(vprev_out, vout, vl);
        vbool32_t m_adjust = __riscv_vmand_mm_b32(m_odd_idx, m_prev_lt, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vprev_out, m_adjust, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)acc_buf, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
        __riscv_vse32_v_i32m1((int32_t *)acc_buf, vacc, vl);

        vint32m1_t vcur_last = __riscv_vslidedown_vx_i32m1(vcur, (size_t)(vl - 1), vl);
        prev = __riscv_vmv_x_s_i32m1_i32(vcur_last);

        vint32m1_t vout_last = __riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl);
        prev_out = __riscv_vmv_x_s_i32m1_i32(vout_last);

        i += (int)vl;
    }

    vint32m1_t vacc_full = __riscv_vle32_v_i32m1((const int32_t *)acc_buf, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc_full, vacc_init, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
