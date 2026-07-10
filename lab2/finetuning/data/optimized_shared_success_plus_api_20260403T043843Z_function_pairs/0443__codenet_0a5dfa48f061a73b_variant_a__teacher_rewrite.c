/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0443
 * Dataset record id: teacher::codenet_0a5dfa48f061a73b_variant_a::grounded_direct_v1
 * sample_id: codenet_0a5dfa48f061a73b_variant_a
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
int rebalance_strided_pairs(int *arr, int size, int passes, int threshold, int *positive_sum)
{
    int pass;
    int changes = 0;
    int sum = 0;

    if (arr == 0 || size <= 0 || passes <= 0) {
        if (positive_sum != 0) {
            *positive_sum = 0;
        }
        return 0;
    }

    for (pass = 0; pass < passes; ++pass) {
        int start = pass & 1;
        int i;

        for (i = start; i + 1 < size; i += 2) {
            int *a = arr + i;
            int *b = a + 1;
            int delta = *a - *b;

            if (delta > threshold) {
                int step = (delta - threshold + 1) / 2;
                *a -= step;
                *b += step;
                ++changes;
            } else if (delta < -threshold) {
                int step = ((-delta) - threshold + 1) / 2;
                *a += step;
                *b -= step;
                ++changes;
            }
        }

        for (i = start; i < size; i += 2) {
            if (arr[i] > 0) {
                sum += arr[i];
            }
        }
    }

    if (positive_sum != 0) {
        *positive_sum = sum;
    }

    return changes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_pairs(int *arr, int size, int passes, int threshold, int *positive_sum)
{
    int pass;
    int changes = 0;
    int sum = 0;

    if (arr == 0 || size <= 0 || passes <= 0) {
        if (positive_sum != 0) {
            *positive_sum = 0;
        }
        return 0;
    }

    for (pass = 0; pass < passes; ++pass) {
        int start = pass & 1;
        int neg_threshold = -threshold;
        ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

        int pair_count = (size - start) / 2;
        int processed_pairs = 0;
        while (processed_pairs < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - processed_pairs));

            int *a_base = arr + start + processed_pairs * 2;
            int *b_base = a_base + 1;

            vint32m1_t va = __riscv_vlse32_v_i32m1(a_base, byte_stride, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(b_base, byte_stride, vl);
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(va, vb, vl);

            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vdelta, threshold, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vdelta, neg_threshold, vl);
            vbool32_t m_chg = __riscv_vmor_mm_b32(m_hi, m_lo, vl);
            changes += (int)__riscv_vcpop_m_b32(m_chg, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vtmp_hi = __riscv_vadd_vv_i32m1(__riscv_vsub_vx_i32m1(vdelta, threshold, vl), vone, vl);
            vint32m1_t vstep_hi = __riscv_vsra_vx_i32m1(vtmp_hi, 1, vl);

            vint32m1_t vneg_delta = __riscv_vneg_v_i32m1(vdelta, vl);
            vint32m1_t vtmp_lo = __riscv_vadd_vv_i32m1(__riscv_vsub_vx_i32m1(vneg_delta, threshold, vl), vone, vl);
            vint32m1_t vstep_lo = __riscv_vsra_vx_i32m1(vtmp_lo, 1, vl);

            vint32m1_t va_hi = __riscv_vsub_vv_i32m1(va, vstep_hi, vl);
            vint32m1_t vb_hi = __riscv_vadd_vv_i32m1(vb, vstep_hi, vl);
            vint32m1_t va_new = __riscv_vmerge_vvm_i32m1(va, va_hi, m_hi, vl);
            vint32m1_t vb_new = __riscv_vmerge_vvm_i32m1(vb, vb_hi, m_hi, vl);

            vint32m1_t va_lo = __riscv_vadd_vv_i32m1(va, vstep_lo, vl);
            vint32m1_t vb_lo = __riscv_vsub_vv_i32m1(vb, vstep_lo, vl);
            va_new = __riscv_vmerge_vvm_i32m1(va_new, va_lo, m_lo, vl);
            vb_new = __riscv_vmerge_vvm_i32m1(vb_new, vb_lo, m_lo, vl);

            __riscv_vsse32_v_i32m1(a_base, byte_stride, va_new, vl);
            __riscv_vsse32_v_i32m1(b_base, byte_stride, vb_new, vl);

            processed_pairs += (int)vl;
        }

        int sum_count = (size - start + 1) / 2;
        int processed_sum = 0;
        while (processed_sum < sum_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sum_count - processed_sum));
            int *base = arr + start + processed_sum * 2;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_pos = __riscv_vmerge_vvm_i32m1(v_zero, v, m_pos, vl);
            vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_pos, v_zero, vl);
            sum += __riscv_vmv_x_s_i32m1_i32(v_sum);
            processed_sum += (int)vl;
        }
    }

    if (positive_sum != 0) {
        *positive_sum = sum;
    }

    return changes;
}
