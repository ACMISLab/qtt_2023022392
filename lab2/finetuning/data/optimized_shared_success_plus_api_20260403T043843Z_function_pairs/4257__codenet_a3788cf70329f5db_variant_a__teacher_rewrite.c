/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4257
 * Dataset record id: teacher::codenet_a3788cf70329f5db_variant_a::grounded_direct_v1
 * sample_id: codenet_a3788cf70329f5db_variant_a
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
int validate_interleaved_histogram(const int *word1Counts, const int *word2Counts, int charLength, int stride, int tolerance) {
    if (!word1Counts || !word2Counts || charLength <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    long long totalGap = 0;
    int violations = 0;

    for (int phase = 0; phase < stride; ++phase) {
        int prefix1 = 0;
        int prefix2 = 0;

        for (int i = phase; i < charLength; i += stride) {
            int a = word1Counts[i];
            int b = word2Counts[i];

            int gap = a - b;
            if (gap < 0) {
                gap = -gap;
            }
            totalGap += gap;
            if (gap > tolerance) {
                ++violations;
            }

            prefix1 += a;
            prefix2 += b;

            int drift = prefix1 - prefix2;
            if (drift < 0) {
                drift = -drift;
            }
            if (drift > tolerance) {
                ++violations;
            }
        }
    }

    return (violations == 0 && totalGap <= (long long)tolerance * charLength) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_interleaved_histogram(const int *word1Counts, const int *word2Counts, int charLength, int stride, int tolerance)
{
    if (!word1Counts || !word2Counts || charLength <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    long long totalGap = 0;
    int violations = 0;
    const int32_t *p1 = (const int32_t *)word1Counts;
    const int32_t *p2 = (const int32_t *)word2Counts;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)charLength);
    vint64m2_t gap_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < charLength; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(charLength - i));

        vint32m1_t v1 = __riscv_vle32_v_i32m1(p1 + i, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(p2 + i, vl);
        vint32m1_t diff = __riscv_vsub_vv_i32m1(v1, v2, vl);

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t negdiff = __riscv_vsub_vv_i32m1(vzero, diff, vl);
        vint32m1_t gap = __riscv_vmerge_vvm_i32m1(diff, negdiff, neg, vl);

        vbool32_t mask_gap = __riscv_vmsgt_vx_i32m1_b32(gap, tolerance, vl);
        violations += (int)__riscv_vcpop_m_b32(mask_gap, vl);

        vint64m2_t gap64 = __riscv_vwadd_vx_i64m2(gap, 0, vl);
        gap_acc = __riscv_vadd_vv_i64m2(gap_acc, gap64, vl);

        i += (int)vl;
    }

    vint64m1_t gap_init = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t gap_sum = __riscv_vredsum_vs_i64m2_i64m1(gap_acc, gap_init, vlmax);
    totalGap = (long long)__riscv_vmv_x_s_i64m1_i64(gap_sum);

    for (int phase = 0; phase < stride; ++phase) {
        int prefixDiff = 0;
        for (int i = phase; i < charLength; i += stride) {
            prefixDiff += word1Counts[i] - word2Counts[i];
            int drift = prefixDiff;
            if (drift < 0) {
                drift = -drift;
            }
            if (drift > tolerance) {
                ++violations;
            }
        }
    }

    return (violations == 0 && totalGap <= (long long)tolerance * (long long)charLength) ? 1 : 0;
}
