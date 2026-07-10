/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4018
 * Dataset record id: teacher::codenet_9ae8241b12f94ad5_variant_a::grounded_direct_v1
 * sample_id: codenet_9ae8241b12f94ad5_variant_a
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
int compare_half_reduction(const int *data, int length, int stride, int threshold) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    long long half_sum = 0;
    long long running_sum = 0;
    int half_captured = 0;

    for (int i = 0; i < length; ++i) {
        int v = *(data + (long long)i * stride);

        if (v >= threshold) {
            running_sum += (long long)(v - threshold + 1);
        } else if (v <= -threshold) {
            running_sum -= (long long)(-v - threshold + 1);
        }

        if (!half_captured && 2 * (i + 1) >= length) {
            half_sum = running_sum;
            half_captured = 1;
        }
    }

    return half_sum * 2 == running_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compare_half_reduction(const int *data, int length, int stride, int threshold) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int mid = (length + 1) >> 1;
    int count2 = length - mid;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

    int bias = threshold - 1;
    int neg_thr = -threshold;

    long long sums[2] = {0, 0};
    for (int seg = 0; seg < 2; ++seg) {
        int count = (seg == 0) ? mid : count2;
        if (count <= 0) {
            continue;
        }

        const int32_t *base = (const int32_t *)(data + (long long)(seg ? mid : 0) * stride);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        for (int i = 0; i < count; i += (int)vl) {
            vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vind, (uint32_t)count, vl);

            const int32_t *ptr = base + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_active, ptr, byte_stride, vl);

            vbool32_t m_pos = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);
            vbool32_t m_neg_raw = __riscv_vmsle_vx_i32m1_b32(v, neg_thr, vl);
            vbool32_t m_not_pos = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
            vbool32_t m_neg = __riscv_vmand_mm_b32(m_not_pos, m_neg_raw, vl);

            vint32m1_t vpos = __riscv_vsub_vx_i32m1(v, bias, vl);
            vint32m1_t vneg = __riscv_vadd_vx_i32m1(v, bias, vl);

            vint32m1_t vcontrib = vzero32;
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vpos, m_pos, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, m_neg, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vzero32, vcontrib, m_active, vl);

            vacc = __riscv_vwadd_wv_i64m2(vacc, vcontrib, vl);
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vl);
        int64_t lane0 = 0;
        __riscv_vse64_v_i64m1(&lane0, red, 1);
        sums[seg] = (long long)lane0;
    }

    return sums[0] == sums[1];
}
