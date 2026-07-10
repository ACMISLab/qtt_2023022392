/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6620
 * Dataset record id: teacher::codenet_0365f68256d5257a_variant_a::grounded_direct_v1
 * sample_id: codenet_0365f68256d5257a_variant_a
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
int longest_rotated_non_decreasing_run(const int *nums, int count, int stride) {
    if (nums == 0 || count <= 0 || stride <= 0) {
        return 0;
    }
    if (count == 1) {
        return 1;
    }

    int drops = 0;
    int run = 1;
    int best = 1;
    int prefix = count;
    int suffix = 1;

    for (int i = 1; i < count; ++i) {
        int prev = nums[(i - 1) * stride];
        int cur = nums[i * stride];

        if (cur >= prev) {
            run += 1;
        } else {
            drops += 1;
            if (drops == 1) {
                prefix = i;
            }
            run = 1;
        }

        if (drops > 0) {
            suffix = run;
        }
        if (run > best) {
            best = run;
        }
    }

    if (drops == 0) {
        return count;
    }

    if (drops == 1 && nums[0] >= nums[(count - 1) * stride]) {
        int merged = prefix + suffix;
        if (merged > best) {
            best = merged;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_rotated_non_decreasing_run(const int *nums, int count, int stride)
{
    if (nums == 0 || count <= 0 || stride <= 0) {
        return 0;
    }
    if (count == 1) {
        return 1;
    }

    int drops = 0;
    int best = 1;
    int first_drop = count;
    int prev_drop = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 1; i < count;) {
        size_t rem = (size_t)(count - i);
        size_t vl = rem > vlmax ? vlmax : rem;

        const int32_t *prevp = (const int32_t *)(nums + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride);
        const int32_t *curp = (const int32_t *)(nums + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vprev = __riscv_vlse32_v_i32m1(prevp, byte_stride, vl);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(curp, byte_stride, vl);

        vbool32_t mdrop = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
        int block_drops = (int)__riscv_vcpop_m_b32(mdrop, vl);
        drops += block_drops;

        if (block_drops) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            while (block_drops--) {
                long lane = __riscv_vfirst_m_b32(mdrop, vl);
                int drop_pos = i + (int)lane;
                if (first_drop == count) {
                    first_drop = drop_pos;
                }
                int gap = drop_pos - prev_drop;
                if (gap > best) {
                    best = gap;
                }
                prev_drop = drop_pos;
                vbool32_t msingle = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)lane, vl);
                mdrop = __riscv_vmxor_mm_b32(mdrop, msingle, vl);
            }
        }

        i += (int)vl;
    }

    int tail_gap = count - prev_drop;
    if (tail_gap > best) {
        best = tail_gap;
    }

    if (drops == 0) {
        return count;
    }
    if (drops == 1 && nums[0] >= nums[(count - 1) * stride]) {
        return count;
    }
    (void)first_drop;
    return best;
}
