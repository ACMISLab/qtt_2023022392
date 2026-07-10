/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6550
 * Dataset record id: teacher::codenet_1fa2e1d2d46a9f11_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1fa2e1d2d46a9f11_variant_a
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
int compute_stride_reduction(const int *nums, int numsSize, int stride, int cap, int *first_repeat_index)
{
    int score = 0;
    int first_repeat = -1;
    int repeat_hits = 0;

    if (nums == 0 || numsSize <= 0) {
        if (first_repeat_index != 0) {
            *first_repeat_index = -1;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < numsSize; i += stride) {
        int cur = *(nums + i);

        if (i >= stride) {
            int prev = *(nums + i - stride);
            if (cur == prev) {
                if (first_repeat < 0) {
                    first_repeat = i;
                }
                repeat_hits++;
                score -= cur;
                continue;
            }
        }

        if (cur > cap) {
            score += cap;
        } else if (cur < -cap) {
            score -= cap;
        } else {
            score += cur;
        }
    }

    for (int i = 1; i < stride && i < numsSize; ++i) {
        int tail = *(nums + i);
        if (tail >= 0) {
            score += tail / 2;
        } else {
            score -= (-tail) / 2;
        }
    }

    if (first_repeat_index != 0) {
        *first_repeat_index = first_repeat;
    }

    return score - repeat_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_stride_reduction(const int *nums, int numsSize, int stride, int cap, int *first_repeat_index)
{
    if (nums == 0 || numsSize <= 0) {
        if (first_repeat_index != 0) {
            *first_repeat_index = -1;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int neg_cap = -cap;

    int sample_count = ((numsSize - 1) / stride) + 1;
    int score = 0;

    int first_cur = nums[0];
    if (first_cur > cap) {
        score += cap;
    } else if (first_cur < neg_cap) {
        score += neg_cap;
    } else {
        score += first_cur;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vrep = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int k = 1; k < sample_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - k));
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(nums + k * stride, byte_stride, vl);
        vint32m1_t vprev = __riscv_vlse32_v_i32m1(nums + (k - 1) * stride, byte_stride, vl);

        vbool32_t mrep = __riscv_vmseq_vv_i32m1_b32(vcur, vprev, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vcur, cap, vl);
        vbool32_t mlt_raw = __riscv_vmslt_vx_i32m1_b32(vcur, neg_cap, vl);
        vbool32_t mnot_gt = __riscv_vmnot_m_b32(mgt, vl);
        vbool32_t mlt = __riscv_vmand_mm_b32(mlt_raw, mnot_gt, vl);

        vint32m1_t vclamp = vcur;
        vclamp = __riscv_vmerge_vxm_i32m1(vclamp, cap, mgt, vl);
        vclamp = __riscv_vmerge_vxm_i32m1(vclamp, neg_cap, mlt, vl);

        vint32m1_t vneg = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vcur, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vclamp, vneg, mrep, vl);

        vscore = __riscv_vadd_vv_i32m1(vscore, vcontrib, vl);
        vuint32m1_t vadd = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1, mrep, vl);
        vrep = __riscv_vadd_vv_u32m1(vrep, vadd, vl);

        k += (int)vl;
    }

    vint32m1_t vscore_red = __riscv_vredsum_vs_i32m1_i32m1(vscore, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    vuint32m1_t vrep_red = __riscv_vredsum_vs_u32m1_u32m1(vrep, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    score += __riscv_vmv_x_s_i32m1_i32(vscore_red);
    int repeat_hits = (int)__riscv_vmv_x_s_u32m1_u32(vrep_red);

    for (int i = 1; i < stride && i < numsSize; ++i) {
        int tail = *(nums + i);
        if (tail >= 0) {
            score += tail / 2;
        } else {
            score -= (-tail) / 2;
        }
    }

    int first_repeat = -1;
    for (int i = stride; i < numsSize; i += stride) {
        if (nums[i] == nums[i - stride]) {
            first_repeat = i;
            break;
        }
    }

    if (first_repeat_index != 0) {
        *first_repeat_index = first_repeat;
    }

    return score - repeat_hits;
}
