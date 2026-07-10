/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7281
 * Dataset record id: teacher::codenet_7101937dac72acae_variant_a::grounded_direct_v1
 * sample_id: codenet_7101937dac72acae_variant_a
 * split: test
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
int dpcm_encode_repair(const int *pcm, int *coded, int len, int stride, int max_step, long long *decode_error)
{
    if (!pcm || !coded || len <= 0 || stride <= 0 || max_step < 0) {
        if (decode_error) {
            *decode_error = 0;
        }
        return -1;
    }

    int src = 0;
    int prev = pcm[src];
    coded[0] = prev;
    int clipped = 0;

    for (int i = 1; i < len; ++i) {
        src += stride;
        int cur = pcm[src];
        long long raw_delta = (long long)cur - (long long)prev;
        int delta;

        if (raw_delta > (long long)max_step) {
            delta = max_step;
            clipped++;
        } else if (raw_delta < -(long long)max_step) {
            delta = -max_step;
            clipped++;
        } else {
            delta = (int)raw_delta;
        }

        coded[i] = delta;
        prev = cur;
    }

    long long total_error = 0;
    int mismatches = 0;
    long long recon = coded[0];
    src = stride;

    for (int i = 1; i < len; ++i) {
        recon += coded[i];
        long long target = pcm[src];
        long long err = target - recon;

        if (err != 0) {
            mismatches++;
            total_error += (err < 0) ? -err : err;

            if (err > 0 && coded[i] < max_step) {
                coded[i] += 1;
            } else if (err < 0 && coded[i] > -max_step) {
                coded[i] -= 1;
            }
        }

        src += stride;
    }

    if (decode_error) {
        *decode_error = total_error;
    }

    return mismatches + clipped;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dpcm_encode_repair(const int *pcm, int *coded, int len, int stride, int max_step, long long *decode_error)
{
    if (!pcm || !coded || len <= 0 || stride <= 0 || max_step < 0) {
        if (decode_error) {
            *decode_error = 0;
        }
        return -1;
    }

    int prev = pcm[0];
    coded[0] = prev;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vclipped_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 1; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        const int *base_prev = pcm + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride;
        const int *base_cur = pcm + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vprev = __riscv_vlse32_v_i32m1(base_prev, byte_stride, vl);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(base_cur, byte_stride, vl);
        vint64m2_t vraw = __riscv_vwsub_vv_i64m2(vcur, vprev, vl);
        long long maxs = (long long)max_step;
        long long mins = -maxs;

        vbool32_t mpos = __riscv_vmsgt_vx_i64m2_b32(vraw, maxs, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vraw, mins, vl);
        vbool32_t mclip = __riscv_vmor_mm_b32(mpos, mneg, vl);

        vuint32m1_t vinc = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1u, mclip, vl);
        vclipped_acc = __riscv_vadd_vv_u32m1(vclipped_acc, vinc, vl);

        vraw = __riscv_vmax_vx_i64m2(vraw, mins, vl);
        vraw = __riscv_vmin_vx_i64m2(vraw, maxs, vl);
        vint32m1_t vdelta = __riscv_vnsra_wx_i32m1(vraw, 0, vl);
        __riscv_vse32_v_i32m1(coded + i, vdelta, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vclipped_acc, vzero, vlmax);
    int clipped = (int)__riscv_vmv_x_s_u32m1_u32(vsum);

    long long total_error = 0;
    int mismatches = 0;
    long long recon = coded[0];
    int src = stride;

    for (int i = 1; i < len; ++i) {
        recon += coded[i];
        long long target = pcm[src];
        long long err = target - recon;

        if (err != 0) {
            mismatches++;
            total_error += (err < 0) ? -err : err;

            if (err > 0 && coded[i] < max_step) {
                coded[i] += 1;
            } else if (err < 0 && coded[i] > -max_step) {
                coded[i] -= 1;
            }
        }

        src += stride;
    }

    if (decode_error) {
        *decode_error = total_error;
    }

    return mismatches + clipped;
}
