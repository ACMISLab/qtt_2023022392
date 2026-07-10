/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6438
 * Dataset record id: teacher::codenet_8661953ca8e12cdc_variant_a::spill_safe_v1
 * sample_id: codenet_8661953ca8e12cdc_variant_a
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
int strided_conditional_update(const int *src, int *dst, int n, int stride, int bias)
{
    if (src == 0 || dst == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = 0;
    int changed = 0;

    for (int start = 0; start < stride && start < n; ++start) {
        int lane_acc = 0;
        for (int i = start; i < n; i += stride) {
            int v = src[i];
            if (v > bias) {
                dst[i] = v - bias;
                lane_acc += dst[i];
                ++changed;
            } else {
                dst[i] = v + start;
                lane_acc -= dst[i];
            }
        }
        total += lane_acc;
    }

    return total + changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_update(const int *src, int *dst, int n, int stride, int bias)
{
    if (src == 0 || dst == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = 0;
    int changed = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int start = 0; start < stride && start < n; ++start) {
        int count = ((n - 1 - start) / stride) + 1;
        int processed = 0;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;
        vint32m1_t vcnt = vzero;

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            const int *src_ptr = src + start + processed * stride;
            int *dst_ptr = dst + start + processed * stride;

            vint32m1_t vs = __riscv_vlse32_v_i32m1(src_ptr, byte_stride, vl);
            vint32m1_t vbias = __riscv_vmv_v_x_i32m1(bias, vl);
            vbool32_t m_gt_bias = __riscv_vmslt_vv_i32m1_b32(vbias, vs, vl);

            vint32m1_t vadd_start = __riscv_vadd_vx_i32m1(vs, start, vl);
            vint32m1_t vsub_bias = __riscv_vsub_vx_i32m1(vs, bias, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vadd_start, vsub_bias, m_gt_bias, vl);
            __riscv_vsse32_v_i32m1(dst_ptr, byte_stride, vout, vl);

            vint32m1_t vneg_out = __riscv_vsub_vv_i32m1(vzero, vout, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg_out, vout, m_gt_bias, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

            vint32m1_t vdelta = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt_bias, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vdelta, vl);

            processed += (int)vl;
        }

        vint32m1_t vacc1 = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int lane_acc = __riscv_vmv_x_s_i32m1_i32(vacc1);
        vint32m1_t vcnt1 = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
        changed += __riscv_vmv_x_s_i32m1_i32(vcnt1);
        total += lane_acc;
    }

    return total + changed;
}
