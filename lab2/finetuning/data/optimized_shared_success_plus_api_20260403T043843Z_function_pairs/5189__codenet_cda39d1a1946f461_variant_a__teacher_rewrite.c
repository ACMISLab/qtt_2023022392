/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5189
 * Dataset record id: teacher::codenet_cda39d1a1946f461_variant_a::grounded_direct_v1
 * sample_id: codenet_cda39d1a1946f461_variant_a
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
int reduce_strided_with_marks(const int *arr, int length, int stride, int threshold, int penalty, int *marks, int marks_len)
{
    long long score = 0;
    int idx = 0;
    int out_i = 0;

    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    while (idx < length) {
        int v = arr[idx];

        if (v >= threshold) {
            score += (long long)(v - threshold);
        } else {
            score -= (long long)(threshold - v) * penalty;
        }

        if (out_i > 0 && idx - stride >= 0) {
            int prev = arr[idx - stride];
            if (v > prev) {
                score += (long long)(v - prev);
            } else if (v < prev) {
                score -= (long long)(prev - v);
            }
        }

        if (marks != 0 && out_i < marks_len) {
            marks[out_i] = (v >= threshold) ? 1 : 0;
        }

        idx += stride;
        out_i++;
    }

    if (score > 2147483647LL) {
        score = 2147483647LL;
    } else if (score < -2147483647LL - 1LL) {
        score = -2147483647LL - 1LL;
    }

    return (int)score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_with_marks(const int *arr, int length, int stride, int threshold, int penalty, int *marks, int marks_len)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = 1 + (length - 1) / stride;
    int mark_count = 0;
    if (marks != 0 && marks_len > 0) {
        mark_count = (marks_len < count) ? marks_len : count;
    }

    long long score = 0;
    int prev_last = 0;
    if (count > 0) {
        int v0 = arr[0];
        int diff0 = v0 - threshold;
        score += (long long)diff0 * (long long)((v0 >= threshold) ? 1 : penalty);
        if (mark_count > 0) {
            marks[0] = (v0 >= threshold) ? 1 : 0;
        }
        prev_last = v0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    (void)__riscv_vsetvl_e32m1(vlmax);

    int i = 1;
    if (i < mark_count) {
        while (i < mark_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(mark_count - i));
            const int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t vcur = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vint32m1_t vdiff_thr = __riscv_vsub_vx_i32m1(vcur, threshold, vl);
            vacc = __riscv_vwmacc_vx_i64m2(vacc, penalty, vdiff_thr, vl);
            vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vcur, threshold, vl);
            int32_t corr = 1 - penalty;
            vacc = __riscv_vwmacc_vx_i64m2_m(mge, vacc, corr, vdiff_thr, vl);

            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev_last, vl);
            vint32m1_t vdiff_prev = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vacc = __riscv_vwmacc_vx_i64m2(vacc, 1, vdiff_prev, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero, 1, mge, vl);
            __riscv_vse32_v_i32m1(marks + i, vmark, vl);

            const int *last = base + ((ptrdiff_t)vl - 1) * (ptrdiff_t)stride;
            prev_last = *last;
            i += (int)vl;
        }
    }

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vdiff_thr = __riscv_vsub_vx_i32m1(vcur, threshold, vl);
        vacc = __riscv_vwmacc_vx_i64m2(vacc, penalty, vdiff_thr, vl);
        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vcur, threshold, vl);
        int32_t corr = 1 - penalty;
        vacc = __riscv_vwmacc_vx_i64m2_m(mge, vacc, corr, vdiff_thr, vl);

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev_last, vl);
        vint32m1_t vdiff_prev = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
        vacc = __riscv_vwmacc_vx_i64m2(vacc, 1, vdiff_prev, vl);

        const int *last = base + ((ptrdiff_t)vl - 1) * (ptrdiff_t)stride;
        prev_last = *last;
        i += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl1);
    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);
    score += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    if (score > (long long)INT32_MAX) {
        score = (long long)INT32_MAX;
    } else if (score < (long long)INT32_MIN) {
        score = (long long)INT32_MIN;
    }

    return (int)score;
}
