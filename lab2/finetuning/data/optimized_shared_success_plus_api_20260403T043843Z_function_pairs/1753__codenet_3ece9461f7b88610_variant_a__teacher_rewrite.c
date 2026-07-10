/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1753
 * Dataset record id: teacher::codenet_3ece9461f7b88610_variant_a::grounded_direct_v1
 * sample_id: codenet_3ece9461f7b88610_variant_a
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
int find_weighted_stride_split(const int *nums, int numsSize, int stride, int limit, long long *gap_out) {
    if (nums == 0 || numsSize <= 0) return -1;
    if (stride <= 0) stride = 1;
    if (limit < 0) limit = -limit;

    long long total = 0;
    int used = 0;
    for (int i = 0; i < numsSize; i += stride) {
        int v = *(nums + i);
        if (v > limit) {
            v = limit + (v - limit) / 3;
        } else if (v < -limit) {
            v = -limit + (v + limit) / 3;
        }
        total += (long long)v;
        used++;
    }
    if (used == 0) return -1;

    long long prefix = 0;
    long long bestGap = 0;
    int bestIndex = 0;
    int leftCount = 0;
    int hasBest = 0;

    for (int i = 0; i < numsSize; i += stride) {
        int v = nums[i];
        if (v > limit) {
            v = limit + (v - limit) / 3;
        } else if (v < -limit) {
            v = -limit + (v + limit) / 3;
        }

        prefix += (long long)v;
        leftCount++;

        int rightCount = used - leftCount;
        long long leftMean = prefix / leftCount;
        long long rightMean = rightCount > 0 ? (total - prefix) / rightCount : 0;
        long long gap = leftMean - rightMean;
        if (gap < 0) gap = -gap;

        if (!hasBest || gap < bestGap || (gap == bestGap && i < bestIndex)) {
            bestGap = gap;
            bestIndex = i;
            hasBest = 1;
        }
    }

    if (gap_out != 0) {
        *gap_out = bestGap;
    }
    return bestIndex;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_weighted_stride_split(const int *nums, int numsSize, int stride, int limit, long long *gap_out)
{
    if (nums == 0 || numsSize <= 0) return -1;
    if (stride <= 0) stride = 1;
    if (limit < 0) limit = -limit;

    long long total = 0;
    int used = (numsSize - 1) / stride + 1;

    const int32_t *nums32 = (const int32_t *)nums;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    int neg_limit = -limit;

    size_t vl = __riscv_vsetvlmax_e32mf2();
    vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);
    vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vl);

    size_t vl64 = __riscv_vsetvlmax_e64m1();
    vint64m1_t vacc64 = __riscv_vmv_v_x_i64m1(0, vl64);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl64);

    for (int k = 0; k < used; k += (int)vl) {
        size_t remaining = (size_t)(used - k);
        __riscv_vsetvl_e32mf2(vl);
        vbool64_t m_active = __riscv_vmsltu_vx_u32mf2_b64(vid, remaining, vl);

        const int32_t *base = nums32 + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32mf2_t vx = __riscv_vlse32_v_i32mf2_m(m_active, base, byte_stride, vl);

        vbool64_t m_hi = __riscv_vmsgt_vx_i32mf2_b64(vx, limit, vl);
        vbool64_t m_lo = __riscv_vmslt_vx_i32mf2_b64(vx, neg_limit, vl);
        m_hi = __riscv_vmand_mm_b64(m_active, m_hi, vl);
        m_lo = __riscv_vmand_mm_b64(m_active, m_lo, vl);

        vint32mf2_t v_hi = __riscv_vsub_vx_i32mf2(vx, limit, vl);
        v_hi = __riscv_vdiv_vx_i32mf2(v_hi, 3, vl);
        v_hi = __riscv_vadd_vx_i32mf2(v_hi, limit, vl);

        vint32mf2_t v_lo = __riscv_vadd_vx_i32mf2(vx, limit, vl);
        v_lo = __riscv_vdiv_vx_i32mf2(v_lo, 3, vl);
        v_lo = __riscv_vadd_vx_i32mf2(v_lo, neg_limit, vl);

        vint32mf2_t vres = __riscv_vmerge_vvm_i32mf2(vx, v_hi, m_hi, vl);
        vres = __riscv_vmerge_vvm_i32mf2(vres, v_lo, m_lo, vl);
        vres = __riscv_vmerge_vvm_i32mf2(vzero32, vres, m_active, vl);

        __riscv_vsetvl_e64m1(vl64);
        vint64m1_t vext = __riscv_vsext_vf2_i64m1(vres, vl64);
        vacc64 = __riscv_vadd_vv_i64m1(vacc64, vext, vl64);
    }

    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc64, vzero64, vl64);
    total = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    if (used == 0) return -1;

    long long prefix = 0;
    long long bestGap = 0;
    int bestIndex = 0;
    int leftCount = 0;
    int hasBest = 0;

    for (int i = 0; i < numsSize; i += stride) {
        int v = nums[i];
        if (v > limit) {
            v = limit + (v - limit) / 3;
        } else if (v < -limit) {
            v = -limit + (v + limit) / 3;
        }

        prefix += (long long)v;
        leftCount++;

        int rightCount = used - leftCount;
        long long leftMean = prefix / leftCount;
        long long rightMean = rightCount > 0 ? (total - prefix) / rightCount : 0;
        long long gap = leftMean - rightMean;
        if (gap < 0) gap = -gap;

        if (!hasBest || gap < bestGap || (gap == bestGap && i < bestIndex)) {
            bestGap = gap;
            bestIndex = i;
            hasBest = 1;
        }
    }

    if (gap_out != 0) {
        *gap_out = bestGap;
    }
    return bestIndex;
}
