/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4858
 * Dataset record id: teacher::codenet_be2320db17eea650_variant_a::grounded_direct_v1
 * sample_id: codenet_be2320db17eea650_variant_a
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
int count_strided_windows_by_rank(const int *arr, int len, int stride, int window, int need, int target) {
    if (!arr || len <= 0 || stride <= 0 || window <= 0 || window > len || need < 0 || need > window) {
        return 0;
    }

    int ret = 0;
    for (int start = 0; start + window <= len; ++start) {
        int chosen = 0;
        int rank_sum = 0;
        const int *base = arr + start * stride;

        for (int i = 0; i < window; ++i) {
            int v = *(base + i * stride);
            if (v >= 0 && (v % 3 == 0 || v > target)) {
                ++chosen;
                rank_sum += i;
            } else if (v < 0) {
                rank_sum -= (i & 1);
            }
        }

        if (chosen == need && rank_sum == target) {
            ++ret;
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_windows_by_rank(const int *arr, int len, int stride, int window, int need, int target)
{
    if (!arr || len <= 0 || stride <= 0 || window <= 0 || window > len || need < 0 || need > window) {
        return 0;
    }

    int ret = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int start = 0; start + window <= len; ++start) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)window);
        vint32m1_t vchosen_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vrank_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < window; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - i));
            vint32m1_t v = __riscv_vlse32_v_i32m1(arr + (start + i) * stride, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx_u32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u32);

            vbool32_t m_nonneg = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
            vint32m1_t rem = __riscv_vrem_vx_i32m1(v, 3, vl);
            vbool32_t m_div3 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, target, vl);
            vbool32_t m_or = __riscv_vmor_mm_b32(m_div3, m_gt, vl);
            vbool32_t m_good = __riscv_vmand_mm_b32(m_nonneg, m_or, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            vint32m1_t vchosen = __riscv_vmerge_vvm_i32m1(vzero, vone, m_good, vl);
            vchosen_acc = __riscv_vadd_vv_i32m1(vchosen_acc, vchosen, vl);

            vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, idx, m_good, vl);
            vint32m1_t parity = __riscv_vand_vx_i32m1(idx, 1, vl);
            vint32m1_t neg_parity = __riscv_vsub_vv_i32m1(vzero, parity, vl);
            vint32m1_t vneg = __riscv_vmerge_vvm_i32m1(vzero, neg_parity, m_neg, vl);
            vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vpos, vneg, vl);
            vrank_acc = __riscv_vadd_vv_i32m1(vrank_acc, vcontrib, vl);

            i += (int)vl;
        }

        vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vchosen_sum = __riscv_vredsum_vs_i32m1_i32m1(vchosen_acc, vacc0, vlmax);
        vint32m1_t vrank_sum = __riscv_vredsum_vs_i32m1_i32m1(vrank_acc, vacc0, vlmax);

        int tmp[1];
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(tmp, vchosen_sum, vl1);
        int chosen = tmp[0];
        __riscv_vse32_v_i32m1(tmp, vrank_sum, vl1);
        int rank_sum = tmp[0];

        if (chosen == need && rank_sum == target) {
            ++ret;
        }
    }

    return ret;
}
