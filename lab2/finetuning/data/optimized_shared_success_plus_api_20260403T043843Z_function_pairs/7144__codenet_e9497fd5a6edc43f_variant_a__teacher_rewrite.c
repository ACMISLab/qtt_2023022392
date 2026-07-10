/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7144
 * Dataset record id: teacher::codenet_e9497fd5a6edc43f_variant_a::grounded_direct_v1
 * sample_id: codenet_e9497fd5a6edc43f_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_tail_adjust_reduce(const int *src, int n, int stride, int threshold, int *dst, long long *penalty_sum) {
    int i;
    int changed = 0;
    long long sum = 0;

    if (penalty_sum) {
        *penalty_sum = 0;
    }
    if (src == 0 || dst == 0 || penalty_sum == 0 || n <= 0 || stride <= 0 || threshold < 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        dst[i] = *(src + i);
    }

    for (i = n - 1; i >= 0; i -= stride) {
        int current = *(src + i);
        int neighbor = (i + 1 < n) ? *(src + i + 1) : current;
        int delta = current - neighbor;

        if (delta > threshold) {
            *(dst + i) = current - threshold;
            changed++;
            sum += (long long)(delta - threshold);
        } else if (delta < -threshold) {
            *(dst + i) = current + threshold;
            changed++;
            sum += (long long)((-delta) - threshold);
        }
    }

    *penalty_sum = sum;
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_tail_adjust_reduce(const int *src, int n, int stride, int threshold, int *dst, long long *penalty_sum)
{
    if (penalty_sum) {
        *penalty_sum = 0;
    }
    if (src == 0 || dst == 0 || penalty_sum == 0 || n <= 0 || stride <= 0 || threshold < 0) {
        return 0;
    }

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), v, vl);
            i += (int)vl;
        }
    }

    const int r = (n - 1) % stride;
    const int count = (n - r + stride - 1) / stride;
    const int count_adj = count - 1; /* skip i = n-1 where delta is always 0 */

    if (count_adj <= 0) {
        return 0;
    }

    const int neg_threshold = -threshold;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t remaining = (size_t)count_adj;
    const int32_t *base_cur = (const int32_t *)(src + r);
    const int32_t *base_nei = base_cur + 1;
    int32_t *base_dst = (int32_t *)(dst + r);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vchanged = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint64m2_t vsum = __riscv_vmv_v_x_u64m2(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        const vint32m1_t vcur = __riscv_vlse32_v_i32m1(base_cur, byte_stride, vl);
        const vint32m1_t vnei = __riscv_vlse32_v_i32m1(base_nei, byte_stride, vl);
        const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcur, vnei, vl);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, threshold, vl);
        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdelta, neg_threshold, vl);
        const vbool32_t m_adj = __riscv_vmor_mm_b32(m_gt, m_lt, vl);

        vint32m1_t vout = vcur;
        vout = __riscv_vsub_vx_i32m1_m(m_gt, vout, threshold, vl);
        vout = __riscv_vadd_vx_i32m1_m(m_lt, vout, threshold, vl);
        __riscv_vsse32_v_i32m1(base_dst, byte_stride, vout, vl);

        vchanged = __riscv_vadd_vx_u32m1_m(m_gt, vchanged, 1u, vl);
        vchanged = __riscv_vadd_vx_u32m1_m(m_lt, vchanged, 1u, vl);

        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
        const vint32m1_t vabs =
            __riscv_vmerge_vvm_i32m1(vdelta, __riscv_vneg_v_i32m1(vdelta, vl), m_neg, vl);
        vuint32m1_t vabs_u = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
        vuint32m1_t vpen = __riscv_vsub_vx_u32m1(vabs_u, (uint32_t)threshold, vl);
        const vuint64m2_t vpen64 = __riscv_vwaddu_vx_u64m2(vpen, 0u, vl);
        vsum = __riscv_vadd_vv_u64m2_m(m_adj, vsum, vpen64, vl);

        base_cur += (ptrdiff_t)vl * (ptrdiff_t)stride;
        base_nei += (ptrdiff_t)vl * (ptrdiff_t)stride;
        base_dst += (ptrdiff_t)vl * (ptrdiff_t)stride;
        remaining -= vl;
    }

    const vuint32m1_t vchg_red =
        __riscv_vredsum_vs_u32m1_u32m1(vchanged, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    const int changed = (int)__riscv_vmv_x_s_u32m1_u32(vchg_red);

    const vuint64m1_t vsum_red = __riscv_vredsum_vs_u64m2_u64m1(vsum, __riscv_vmv_v_x_u64m1(0, 1), vlmax);
    *penalty_sum = (long long)__riscv_vmv_x_s_u64m1_u64(vsum_red);
    return changed;
}
