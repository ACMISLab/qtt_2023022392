/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1861
 * Dataset record id: teacher::codenet_4298a59385bd349e_variant_a::grounded_direct_v1
 * sample_id: codenet_4298a59385bd349e_variant_a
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
int count_strided_quadruples(const int *values, int len, int stride, int target, int *delta_hist, int hist_len) {
    if (!values || !delta_hist || len <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int h = 0; h < hist_len; ++h) {
        delta_hist[h] = 0;
    }

    int matches = 0;
    for (int i = 0; i < len; i += stride) {
        int s1 = *(values + i);
        for (int j = i + stride; j < len; j += stride) {
            int s2 = s1 + values[j];
            for (int k = j + stride; k < len; k += stride) {
                int s3 = s2 + values[k];
                for (int m = k + stride; m < len; m += stride) {
                    int sum = s3 + values[m];
                    int diff = sum - target;

                    if (diff == 0) {
                        matches++;
                    }

                    int adiff = diff >= 0 ? diff : -diff;
                    if (adiff < hist_len) {
                        delta_hist[adiff] += (diff > 0) ? 1 : ((diff < 0) ? -1 : 2);
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruples(const int *values, int len, int stride, int target, int *delta_hist, int hist_len)
{
    if (!values || !delta_hist || len <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int h = 0; h < hist_len; ++h) {
        delta_hist[h] = 0;
    }

    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < len; i += stride) {
        int s1 = values[i];
        for (int j = i + stride; j < len; j += stride) {
            int s2 = s1 + values[j];
            for (int k = j + stride; k < len; k += stride) {
                int s3 = s2 + values[k];
                int m_start = k + stride;
                if (m_start >= len) {
                    continue;
                }

                int count = ((len - 1) - m_start) / stride + 1;
                const int *m_ptr = values + m_start;
                for (int t = 0; t < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));

                    vint32m1_t vm = __riscv_vlse32_v_i32m1(m_ptr, byte_stride, vl);
                    m_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                    t += (int)vl;

                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vm, s3, vl);
                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vl);

                    vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
                    matches += (int)__riscv_vcpop_m_b32(m_zero, vl);

                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);

                    vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                    vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

                    vbool32_t m_in = __riscv_vmslt_vx_i32m1_b32(vabs, hist_len, vl);

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_pos, vl);
                    vinc = __riscv_vmerge_vxm_i32m1(vinc, -1, m_neg, vl);
                    vinc = __riscv_vmerge_vxm_i32m1(vinc, 2, m_zero, vl);

                    vbool32_t m_act = m_in;
                    for (;;) {
                        long first = __riscv_vfirst_m_b32(m_act, vl);
                        if (first < 0) break;

                        vint32m1_t vabs_first = __riscv_vslidedown_vx_i32m1(vabs, (size_t)first, vl);
                        int idx = __riscv_vmv_x_s_i32m1_i32(vabs_first);

                        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vabs, idx, vl);
                        m_eq = __riscv_vmand_mm_b32(m_eq, m_act, vl);

                        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vinc, m_eq, vl);
                        vint32m1_t vdelta = __riscv_vredsum_vs_i32m1_i32m1(vsel, vzero, vl);
                        delta_hist[idx] += __riscv_vmv_x_s_i32m1_i32(vdelta);

                        m_act = __riscv_vmand_mm_b32(m_act, __riscv_vmnot_m_b32(m_eq, vl), vl);
                    }
                }
            }
        }
    }

    return matches;
}
