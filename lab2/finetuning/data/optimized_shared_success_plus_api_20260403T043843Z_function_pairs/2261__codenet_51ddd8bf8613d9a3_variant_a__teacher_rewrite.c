/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2261
 * Dataset record id: teacher::codenet_51ddd8bf8613d9a3_variant_a::grounded_direct_v1
 * sample_id: codenet_51ddd8bf8613d9a3_variant_a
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
void pick_best_pair_strided(const int *nums, int numsSize, int target, int step, int ret[2], int *returnSize)
{
    int i, j;
    long long bestGap = 9223372036854775807LL;
    int bestI = -1;
    int bestJ = -1;

    if (!nums || !ret || !returnSize || numsSize < 2) {
        if (returnSize) {
            *returnSize = 0;
        }
        return;
    }

    if (step <= 0) {
        step = 1;
    }

    for (i = 0; i < numsSize - 1; i += step) {
        int left = nums[i];
        for (j = i + step; j < numsSize; j += step) {
            long long sum = (long long)left + (long long)nums[j];
            long long gap = (long long)target - sum;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap < bestGap || (gap == bestGap && (j - i) > (bestJ - bestI))) {
                bestGap = gap;
                bestI = i;
                bestJ = j;
            }
        }
    }

    if (bestI >= 0) {
        ret[0] = bestI;
        ret[1] = bestJ;
        *returnSize = 2;
    } else {
        *returnSize = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pick_best_pair_strided(const int *nums, int numsSize, int target, int step, int ret[2], int *returnSize)
{
    int bestI = -1;
    int bestJ = -1;
    uint64_t bestKey = ~(uint64_t)0;

    if (!nums || !ret || !returnSize || numsSize < 2) {
        if (returnSize) {
            *returnSize = 0;
        }
        return;
    }

    if (step <= 0) {
        step = 1;
    }

    long stride_bytes = (long)step * (long)sizeof(int);

    for (int i = 0; i < numsSize - 1; i += step) {
        int j0 = i + step;
        if (j0 >= numsSize) {
            continue;
        }

        int left = nums[i];
        int count = (numsSize - j0 + step - 1) / step;
        if (count <= 0) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(~(uint64_t)0, vlmax);

        int processed = 0;
        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

            const int *basep = nums + (j0 + processed * step);
            vint32m1_t vj32 = __riscv_vlse32_v_i32m1((const int32_t *)basep, stride_bytes, vl);

            vint64m2_t vj64 = __riscv_vwadd_vx_i64m2(vj32, 0, vl);
            vint64m2_t vsum = __riscv_vadd_vx_i64m2(vj64, (int64_t)left, vl);
            vint64m2_t vdiff = __riscv_vrsub_vx_i64m2(vsum, (int64_t)target, vl);

            vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(vdiff, 0, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(vdiff, vl);
            vint64m2_t vgap = __riscv_vmerge_vvm_i64m2(vdiff, vneg, neg, vl);

            vuint64m2_t ugap = __riscv_vreinterpret_v_i64m2_u64m2(vgap);
            vuint64m2_t key_hi = __riscv_vsll_vx_u64m2(ugap, 31, vl);

            uint32_t dist_base = (uint32_t)(j0 + processed * step - i);
            vuint32m1_t lane = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vdist = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(lane, (uint32_t)step, vl), dist_base, vl);
            vuint32m1_t vrev = __riscv_vrsub_vx_u32m1(vdist, 0x7fffffffU, vl);

            vint32m1_t vrev_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vrev);
            vint64m2_t vrev_i64 = __riscv_vwadd_vx_i64m2(vrev_i32, 0, vl);
            vuint64m2_t rev64 = __riscv_vreinterpret_v_i64m2_u64m2(vrev_i64);

            vuint64m2_t key = __riscv_vor_vv_u64m2(key_hi, rev64, vl);
            vbest = __riscv_vminu_vv_u64m2_tu(vbest, vbest, key, vl);

            processed += (int)vl;
        }

        vuint64m1_t red = __riscv_vredminu_vs_u64m2_u64m1(vbest, __riscv_vmv_v_x_u64m1(~(uint64_t)0, 1), vlmax);
        uint64_t key_min = __riscv_vmv_x_s_u64m1_u64(red);

        if (key_min < bestKey) {
            bestKey = key_min;
            bestI = i;
            int dist = (int)(0x7fffffffU - (uint32_t)(key_min & 0x7fffffffULL));
            bestJ = i + dist;
        }
    }

    if (bestI >= 0) {
        ret[0] = bestI;
        ret[1] = bestJ;
        *returnSize = 2;
    } else {
        *returnSize = 0;
    }
}
