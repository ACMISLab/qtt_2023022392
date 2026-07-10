/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6610
 * Dataset record id: teacher::codenet_01208e9d9391f786_variant_a::grounded_direct_v1
 * sample_id: codenet_01208e9d9391f786_variant_a
 * split: val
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
int reduce_nonzero_blocks(const int *nums, int numsSize, int *blockScore, int maxBlocks, int strideWeight) {
    if (nums == 0 || blockScore == 0 || numsSize <= 0 || maxBlocks <= 0) {
        return 0;
    }

    int i = 0;
    int blocks = 0;

    while (i < numsSize && blocks < maxBlocks) {
        while (i < numsSize && nums[i] == 0) {
            i++;
        }
        if (i >= numsSize) {
            break;
        }

        int local = 0;
        int step = 0;
        while (i < numsSize && nums[i] != 0) {
            int v = nums[i];
            if ((step % 2) == 0) {
                local += v;
            } else if (v > 0) {
                local += v * strideWeight;
            } else {
                local -= (-v + strideWeight);
            }
            i++;
            step++;
        }

        blockScore[blocks] = local;
        blocks++;
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_nonzero_blocks(const int *nums, int numsSize, int *blockScore, int maxBlocks, int strideWeight)
{
    if (nums == 0 || blockScore == 0 || numsSize <= 0 || maxBlocks <= 0) {
        return 0;
    }

    int i = 0;
    int blocks = 0;

    while (i < numsSize && blocks < maxBlocks) {
        while (i < numsSize && nums[i] == 0) {
            i++;
        }
        if (i >= numsSize) {
            break;
        }

        int start = i;
        while (i < numsSize && nums[i] != 0) {
            i++;
        }
        int end = i;

        int step_base = 0;
        int pos = start;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(end - start));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (pos < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - pos));

            vint32m1_t v = __riscv_vle32_v_i32m1(nums + pos, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)step_base, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t odd = __riscv_vmseq_vx_u32m1_b32(parity, 1u, vl);

            vint32m1_t v_mul = __riscv_vmul_vx_i32m1(v, strideWeight, vl);
            vint32m1_t v_minus = __riscv_vadd_vx_i32m1(v, -strideWeight, vl); // v - strideWeight

            vbool32_t v_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t odd_contrib = __riscv_vmerge_vvm_i32m1(v_minus, v_mul, v_pos, vl);

            vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(v, odd_contrib, odd, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

            pos += (int)vl;
            step_base += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int local = __riscv_vmv_x_s_i32m1_i32(vred);

        blockScore[blocks] = local;
        blocks++;
    }

    return blocks;
}
