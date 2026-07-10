/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0428
 * Dataset record id: teacher::codenet_09df61bc2edd7f8f_variant_a::grounded_direct_v1
 * sample_id: codenet_09df61bc2edd7f8f_variant_a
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
int stabilize_stride_sum(int *seq, int n, int stride, int cap) {
    if (seq == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int all_minus = 1;
    int min_val = seq[0];
    for (int i = 0; i < n; ++i) {
        if (seq[i] >= 0) {
            all_minus = 0;
        }
        if (seq[i] < min_val) {
            min_val = seq[i];
        }
    }

    int sum = 0;
    if (all_minus) {
        int shift = -min_val;
        for (int i = 0; i < n; i += stride) {
            int v = seq[i] + shift;
            if (v > cap) {
                v = cap;
            }
            seq[i] = v;
            sum += v;
        }
        return -sum;
    }

    int peak = 0;
    for (int i = 0; i < n; i += stride) {
        int v = seq[i];
        if (v < 0) {
            v = 0;
        } else if (v > cap) {
            v = cap;
        }
        seq[i] = v;
        sum += v;
        if (v > peak) {
            peak = v;
        }
    }

    return sum + peak;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_stride_sum(int *seq, int n, int stride, int cap)
{
    if (seq == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int all_minus = 1;
    int min_val = seq[0];
    for (int i = 0; i < n; ++i) {
        int v = seq[i];
        if (v >= 0) {
            all_minus = 0;
        }
        if (v < min_val) {
            min_val = v;
        }
    }

    int count = ((n - 1) / stride) + 1;
    int sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (all_minus) {
        int shift = -min_val;
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int *basep = seq + (ptrdiff_t)i * (ptrdiff_t)stride;

            vint32m1_t vs = __riscv_vlse32_v_i32m1(basep, byte_stride, vl);
            vint32m1_t vshift = __riscv_vadd_vx_i32m1(vs, shift, vl);

            vbool32_t m_gtcap = __riscv_vmsgt_vx_i32m1_b32(vshift, cap, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vshift, cap, m_gtcap, vl);

            __riscv_vsse32_v_i32m1(basep, byte_stride, vout, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vout, vzero, vl);
            sum += __riscv_vmv_x_s_i32m1_i32(vred);

            i += (int)vl;
        }
        return -sum;
    }

    int peak = 0;
    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        int *basep = seq + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(basep, byte_stride, vl);

        vbool32_t m_gtcap = __riscv_vmsgt_vx_i32m1_b32(vs, cap, vl);
        vint32m1_t vclamp = __riscv_vmerge_vxm_i32m1(vs, cap, m_gtcap, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vclamp, 0, m_neg, vl);

        __riscv_vsse32_v_i32m1(basep, byte_stride, vout, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vout, vzero, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vred);

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(peak, vl);
        vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vout, vinit, vl);
        peak = __riscv_vmv_x_s_i32m1_i32(vmax);
        i += (int)vl;
    }

    return sum + peak;
}
