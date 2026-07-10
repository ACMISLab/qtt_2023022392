/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3188
 * Dataset record id: teacher::codenet_78dcf4ee9702ae82_variant_a::grounded_direct_v1
 * sample_id: codenet_78dcf4ee9702ae82_variant_a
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
int collect_strided_prefix_events(const int *input, int n, int stride, int trigger, int *output)
{
    int i;
    int score = 0;
    int count = 0;

    if (input == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; i += stride) {
        int v = *(input + i);
        if (v >= 0) {
            score += v;
        } else {
            score -= (-v) / 2;
        }
        if (score >= trigger) {
            count++;
        }
    }

    if (output == 0) {
        return count;
    }

    score = 0;
    {
        int w = 0;
        for (i = 0; i < n; i += stride) {
            int v = *(input + i);
            int prev = (i >= stride) ? *(input + i - stride) : 0;
            if (v >= 0) {
                score += v;
            } else {
                score -= (-v) / 2;
            }
            if (score >= trigger) {
                *(output + w) = score - prev;
                w++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_prefix_events(const int *input, int n, int stride, int trigger, int *output)
{
    int score = 0;
    int count = 0;

    if (input == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int sample_count = (n - 1) / stride + 1;
    long byte_stride = (long)stride * (long)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < sample_count;) {
        size_t blk = (size_t)(sample_count - k);
        if (blk > vlmax) {
            blk = vlmax;
        }

        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)blk, vlmax);
        const int *base = input + (long)k * (long)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(mvalid, base, byte_stride, vlmax);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vlmax);
        vint32m1_t half = __riscv_vsra_vx_i32m1(vneg, 1, vlmax);
        vint32m1_t dneg = __riscv_vneg_v_i32m1(half, vlmax);
        vint32m1_t delta = __riscv_vmerge_vvm_i32m1(v, dneg, mneg, vlmax);

        vint32m1_t prefix = delta;
        for (size_t off = 1; off < vlmax; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, prefix, off, vlmax);
            prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vlmax);
        }

        vint32m1_t scores = __riscv_vadd_vx_i32m1(prefix, score, vlmax);
        vbool32_t mhit = __riscv_vmsge_vx_i32m1_b32(scores, trigger, vlmax);
        mhit = __riscv_vmand_mm_b32(mhit, mvalid, vlmax);
        count += (int)__riscv_vcpop_m_b32(mhit, vlmax);

        vint32m1_t lastp = __riscv_vslidedown_vx_i32m1(prefix, blk - 1, vlmax);
        score += __riscv_vmv_x_s_i32m1_i32(lastp);
        k += (int)blk;
    }

    if (output == 0) {
        return count;
    }

    score = 0;
    int w = 0;
    int prev_sample = 0;

    for (int k = 0; k < sample_count;) {
        size_t blk = (size_t)(sample_count - k);
        if (blk > vlmax) {
            blk = vlmax;
        }

        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)blk, vlmax);
        const int *base = input + (long)k * (long)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(mvalid, base, byte_stride, vlmax);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vlmax);
        vint32m1_t half = __riscv_vsra_vx_i32m1(vneg, 1, vlmax);
        vint32m1_t dneg = __riscv_vneg_v_i32m1(half, vlmax);
        vint32m1_t delta = __riscv_vmerge_vvm_i32m1(v, dneg, mneg, vlmax);

        vint32m1_t prefix = delta;
        for (size_t off = 1; off < vlmax; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, prefix, off, vlmax);
            prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vlmax);
        }

        vint32m1_t scores = __riscv_vadd_vx_i32m1(prefix, score, vlmax);
        vbool32_t mhit = __riscv_vmsge_vx_i32m1_b32(scores, trigger, vlmax);
        mhit = __riscv_vmand_mm_b32(mhit, mvalid, vlmax);

        vint32m1_t vprev = __riscv_vmv_v_x_i32m1(prev_sample, vlmax);
        vprev = __riscv_vslideup_vx_i32m1(vprev, v, 1, vlmax);
        vint32m1_t outv = __riscv_vsub_vv_i32m1(scores, vprev, vlmax);

        size_t pop = __riscv_vcpop_m_b32(mhit, vlmax);
        if (pop != 0) {
            vint32m1_t comp = __riscv_vcompress_vm_i32m1(outv, mhit, vlmax);
            __riscv_vse32_v_i32m1(output + w, comp, pop);
            w += (int)pop;
        }

        vint32m1_t lastp = __riscv_vslidedown_vx_i32m1(prefix, blk - 1, vlmax);
        score += __riscv_vmv_x_s_i32m1_i32(lastp);

        vint32m1_t lastv = __riscv_vslidedown_vx_i32m1(v, blk - 1, vlmax);
        prev_sample = __riscv_vmv_x_s_i32m1_i32(lastv);

        k += (int)blk;
    }

    return count;
}
