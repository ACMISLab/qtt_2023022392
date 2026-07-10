/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2999
 * Dataset record id: teacher::codenet_6f624da5ac09a072_variant_a::grounded_direct_v1
 * sample_id: codenet_6f624da5ac09a072_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_strided_bucket_profile(const int *data, int n, int stride, int groups,
                                   int *depth, int *maxElement, int *minElement, int *setSize) {
    if (!data || !depth || !maxElement || !minElement || !setSize) {
        return 0;
    }
    if (n <= 0 || stride <= 0 || groups <= 0) {
        return 0;
    }

    for (int g = 0; g < groups; ++g) {
        depth[g] = 0;
        maxElement[g] = -1;
        minElement[g] = -1;
        setSize[g] = 0;
    }

    for (int offset = 0; offset < stride; ++offset) {
        int prev = 0;
        int hasPrev = 0;

        for (int idx = offset, lane = 0; idx < n; idx += stride, ++lane) {
            int g = lane % groups;
            int v = *(data + idx);

            if (setSize[g] == 0) {
                maxElement[g] = idx;
                minElement[g] = idx;
            } else {
                if (v > *(data + maxElement[g])) {
                    maxElement[g] = idx;
                }
                if (v < *(data + minElement[g])) {
                    minElement[g] = idx;
                }
            }

            setSize[g] += 1;

            if (hasPrev) {
                int delta = v - prev;
                if (delta < 0) {
                    delta = -delta;
                }
                depth[g] += delta;
            }

            prev = v;
            hasPrev = 1;
        }
    }

    int score = 0;
    for (int g = 0; g < groups; ++g) {
        if (setSize[g] > 0) {
            int span = *(data + maxElement[g]) - *(data + minElement[g]);
            int avgDepth = depth[g] / setSize[g];
            if (span >= avgDepth) {
                score += span - avgDepth;
            } else {
                score -= avgDepth - span;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_strided_bucket_profile(const int *data, int n, int stride, int groups, int *depth, int *maxElement, int *minElement, int *setSize)
{
    if (!data || !depth || !maxElement || !minElement || !setSize) {
        return 0;
    }
    if (n <= 0 || stride <= 0 || groups <= 0) {
        return 0;
    }

    for (int g = 0; g < groups; ++g) {
        depth[g] = 0;
        maxElement[g] = -1;
        minElement[g] = -1;
        setSize[g] = 0;
    }

    int maxVal[groups];
    int minVal[groups];
    for (int g = 0; g < groups; ++g) {
        maxVal[g] = 0;
        minVal[g] = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int offset = 0; offset < stride; ++offset) {
        if (offset >= n) {
            break;
        }

        int prev = 0;
        int hasPrev = 0;
        int count = ((n - 1) - offset) / stride + 1;

        for (int lane_base = 0; lane_base < count; lane_base += groups) {
            int block_len = count - lane_base;
            if (block_len > groups) {
                block_len = groups;
            }

            int g0 = 0;
            while (g0 < block_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_len - g0));
                const int *base = data + offset + (lane_base + g0) * stride;
                vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                uint32_t idx_base = (uint32_t)(offset + (lane_base + g0) * stride);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(
                    __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl), idx_base, vl);

                vint32m1_t vsize =
                    __riscv_vle32_v_i32m1((const int32_t *)(setSize + g0), vl);
                vbool32_t minit = __riscv_vmseq_vx_i32m1_b32(vsize, 0, vl);

                vint32m1_t vmaxv =
                    __riscv_vle32_v_i32m1((const int32_t *)(maxVal + g0), vl);
                vint32m1_t vminv =
                    __riscv_vle32_v_i32m1((const int32_t *)(minVal + g0), vl);
                vuint32m1_t vmaxIdx =
                    __riscv_vle32_v_u32m1((const uint32_t *)(maxElement + g0), vl);
                vuint32m1_t vminIdx =
                    __riscv_vle32_v_u32m1((const uint32_t *)(minElement + g0), vl);

                vmaxv = __riscv_vmerge_vvm_i32m1(vmaxv, v, minit, vl);
                vminv = __riscv_vmerge_vvm_i32m1(vminv, v, minit, vl);
                vmaxIdx = __riscv_vmerge_vvm_u32m1(vmaxIdx, vidx, minit, vl);
                vminIdx = __riscv_vmerge_vvm_u32m1(vminIdx, vidx, minit, vl);

                vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(v, vmaxv, vl);
                vmaxv = __riscv_vmerge_vvm_i32m1(vmaxv, v, mgt, vl);
                vmaxIdx = __riscv_vmerge_vvm_u32m1(vmaxIdx, vidx, mgt, vl);

                vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(v, vminv, vl);
                vminv = __riscv_vmerge_vvm_i32m1(vminv, v, mlt, vl);
                vminIdx = __riscv_vmerge_vvm_u32m1(vminIdx, vidx, mlt, vl);

                __riscv_vse32_v_i32m1((int32_t *)(maxVal + g0), vmaxv, vl);
                __riscv_vse32_v_i32m1((int32_t *)(minVal + g0), vminv, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(maxElement + g0), vmaxIdx, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(minElement + g0), vminIdx, vl);

                vsize = __riscv_vadd_vx_i32m1(vsize, 1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(setSize + g0), vsize, vl);

                vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, prev, vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v, vprev, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vbool32_t mneg = __riscv_vmslt_vv_i32m1_b32(vdiff, vzero, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
                vint32m1_t vdelta;
                if (!hasPrev) {
                    vbool32_t mdelta = __riscv_vmsne_vx_u32m1_b32(vid, 0, vl);
                    vdelta = __riscv_vmerge_vvm_i32m1(vzero, vabs, mdelta, vl);
                } else {
                    vdelta = vabs;
                }

                vint32m1_t vdepth =
                    __riscv_vle32_v_i32m1((const int32_t *)(depth + g0), vl);
                vdepth = __riscv_vadd_vv_i32m1(vdepth, vdelta, vl);
                __riscv_vse32_v_i32m1((int32_t *)(depth + g0), vdepth, vl);

                prev = base[(ptrdiff_t)((int)vl - 1) * (ptrdiff_t)stride];
                hasPrev = 1;
                g0 += (int)vl;
            }
        }
    }

    int score = 0;
    for (int g = 0; g < groups; ++g) {
        if (setSize[g] > 0) {
            int span = *(data + maxElement[g]) - *(data + minElement[g]);
            int avgDepth = depth[g] / setSize[g];
            if (span >= avgDepth) {
                score += span - avgDepth;
            } else {
                score -= avgDepth - span;
            }
        }
    }

    return score;
}
