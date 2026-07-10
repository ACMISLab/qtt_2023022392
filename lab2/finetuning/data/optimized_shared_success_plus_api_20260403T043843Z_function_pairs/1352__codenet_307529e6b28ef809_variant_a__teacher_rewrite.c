/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1352
 * Dataset record id: teacher::codenet_307529e6b28ef809_variant_a::grounded_direct_v1
 * sample_id: codenet_307529e6b28ef809_variant_a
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
int summarize_nonzero_blocks(const int *nums, int numsSize, int stride, int *blockSums, int maxBlocks) {
    int i = 0;
    int blocks = 0;

    if (nums == 0 || blockSums == 0 || numsSize <= 0 || stride <= 0 || maxBlocks <= 0) {
        return 0;
    }

    while (i < numsSize && blocks < maxBlocks) {
        int runSum = 0;
        int runLen = 0;
        int penalty = 0;

        while (i < numsSize) {
            int v = nums[i * stride];
            if (v == 0) {
                break;
            }

            runSum += v;
            if (runLen > 0 && v < nums[(i - 1) * stride]) {
                penalty += nums[(i - 1) * stride] - v;
            }

            runLen++;
            i++;
        }

        if (runLen > 0) {
            blockSums[blocks] = runSum - penalty;
            blocks++;
        }

        while (i < numsSize && nums[i * stride] == 0) {
            i++;
        }
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_nonzero_blocks(const int *nums, int numsSize, int stride, int *blockSums, int maxBlocks)
{
    if (nums == 0 || blockSums == 0 || numsSize <= 0 || stride <= 0 || maxBlocks <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int i = 0;
    int blocks = 0;

    while (i < numsSize && blocks < maxBlocks) {
        int runLen = 0;
        int prevVal = 0;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(numsSize - i));
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum_acc = vzero;
        vint32m1_t vpen_acc = vzero;

        while (i < numsSize) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(numsSize - i));
            const int32_t *base = (const int32_t *)(nums + (ptrdiff_t)i * (ptrdiff_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            const vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            const long first_zero = __riscv_vfirst_m_b32(mz, vl);
            const size_t k = (first_zero < 0) ? vl : (size_t)first_zero;

            if (k == 0) {
                break;
            }

            const vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)k, vl);

            vsum_acc = __riscv_vadd_vv_i32m1_m(mprefix, vsum_acc, v, vl);

            const vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, prevVal, vl);
            const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, v, vl);
            const vbool32_t mdec = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);
            vbool32_t mpen = __riscv_vmand_mm_b32(mprefix, mdec, vl);
            if (runLen == 0) {
                const vbool32_t mgt0 = __riscv_vmsgtu_vx_u32m1_b32(vid, 0u, vl);
                mpen = __riscv_vmand_mm_b32(mpen, mgt0, vl);
            }
            vpen_acc = __riscv_vadd_vv_i32m1_m(mpen, vpen_acc, vdiff, vl);

            const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, (size_t)(k - 1), vl);
            prevVal = (int)__riscv_vmv_x_s_i32m1_i32(vlast);

            i += (int)k;
            runLen += (int)k;
            if (k != vl) {
                break;
            }
        }

        if (runLen > 0) {
            const vint32m1_t vred_sum = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
            const vint32m1_t vred_pen = __riscv_vredsum_vs_i32m1_i32m1(vpen_acc, vzero, vlmax);
            const int runSum = (int)__riscv_vmv_x_s_i32m1_i32(vred_sum);
            const int penalty = (int)__riscv_vmv_x_s_i32m1_i32(vred_pen);

            blockSums[blocks] = runSum - penalty;
            blocks++;
        }

        while (i < numsSize) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(numsSize - i));
            const int32_t *base = (const int32_t *)(nums + (ptrdiff_t)i * (ptrdiff_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            long first_nz = __riscv_vfirst_m_b32(mnz, vl);
            if (first_nz < 0) {
                i += (int)vl;
                continue;
            }
            i += (int)first_nz;
            break;
        }
    }

    return blocks;
}
