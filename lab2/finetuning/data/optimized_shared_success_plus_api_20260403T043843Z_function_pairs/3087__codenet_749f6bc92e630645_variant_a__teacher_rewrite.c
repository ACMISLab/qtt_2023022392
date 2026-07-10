/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3087
 * Dataset record id: teacher::codenet_749f6bc92e630645_variant_a::grounded_direct_v1
 * sample_id: codenet_749f6bc92e630645_variant_a
 * split: train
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
int fuse_stream_with_rollback(const int *input, int n, int stride, int rollback_code, int *buffer, int *prefix_sum)
{
    if (input == 0 || buffer == 0 || prefix_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int len = 0;
    int running = 0;

    for (int i = 0; i < n; ++i) {
        int v = *(input + i * stride);

        if (v == rollback_code) {
            if (len > 0) {
                --len;
                running -= buffer[len];
            }
            continue;
        }

        if ((i & 1) && v < 0) {
            v = -v;
        }

        if (len > 0 && buffer[len - 1] > v) {
            v += (buffer[len - 1] - v) / 2;
        }

        buffer[len] = v;
        running += v;
        prefix_sum[len] = running;
        ++len;
    }

    int weighted = 0;
    for (int j = 0; j < len; ++j) {
        int cur = buffer[j];
        if ((j % 3) == 2) {
            weighted += cur / 2;
        } else {
            weighted += cur;
        }
        if (j > 0 && buffer[j - 1] < cur) {
            weighted += (cur - buffer[j - 1]) / 3;
        }
    }

    if (len > 0) {
        prefix_sum[len - 1] = weighted;
    }

    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_stream_with_rollback(const int *input, int n, int stride, int rollback_code, int *buffer, int *prefix_sum)
{
    if (input == 0 || buffer == 0 || prefix_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int len = 0;
    int running = 0;

    for (int i = 0; i < n; ++i) {
        int v = *(input + (ptrdiff_t)i * (ptrdiff_t)stride);

        if (v == rollback_code) {
            if (len > 0) {
                --len;
                running -= buffer[len];
            }
            continue;
        }

        if ((i & 1) && v < 0) {
            v = -v;
        }

        if (len > 0 && buffer[len - 1] > v) {
            v += (buffer[len - 1] - v) / 2;
        }

        buffer[len] = v;
        running += v;
        prefix_sum[len] = running;
        ++len;
    }

    int weighted = 0;
    if (len > 0) {
        weighted = buffer[0];

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        int j = 1;
        int vec_end = len - ((len - 1) % (int)vlmax);
        if (vec_end < 1) {
            vec_end = 1;
        }

        for (; j + (int)vlmax <= len; j += (int)vlmax) {
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(buffer + j), vlmax);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(buffer + (j - 1)), vlmax);

            vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vlmax);
            vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vindex, 3u, vlmax);
            vbool32_t mm3_2 = __riscv_vmseq_vx_u32m1_b32(vrem, 2u, vlmax);

            vint32m1_t vshift = __riscv_vsra_vx_i32m1(vcur, 1, vlmax);
            vint32m1_t voddbit = __riscv_vand_vx_i32m1(vcur, 1, vlmax);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcur, 0, vlmax);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(voddbit, 0, vlmax);
            vbool32_t mcorr = __riscv_vmand_mm_b32(mneg, modd, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
            vint32m1_t vcorr = __riscv_vmerge_vvm_i32m1(vzero, vone, mcorr, vlmax);
            vint32m1_t vdiv2 = __riscv_vadd_vv_i32m1(vshift, vcorr, vlmax);

            vint32m1_t vbase = __riscv_vmerge_vvm_i32m1(vcur, vdiv2, mm3_2, vlmax);

            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vprev, vcur, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vlmax);
            vint32m1_t vdiff3 = __riscv_vdiv_vx_i32m1(vdiff, 3, vlmax);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vdiff3, mlt, vlmax);

            vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vbase, vinc, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vlmax);
        }

        for (size_t off = 1; off < vlmax; off <<= 1) {
            vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vsum, off, vlmax);
            vint32m1_t vadd = __riscv_vadd_vv_i32m1(vsum, vshift, vlmax);
            vbool32_t mm = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)(vlmax - off), vlmax);
            vsum = __riscv_vmerge_vvm_i32m1(vsum, vadd, mm, vlmax);
        }

        weighted += __riscv_vmv_x_s_i32m1_i32(vsum);

        for (; j < len; ++j) {
            int cur = buffer[j];
            if ((j % 3) == 2) {
                weighted += cur / 2;
            } else {
                weighted += cur;
            }
            if (buffer[j - 1] < cur) {
                weighted += (cur - buffer[j - 1]) / 3;
            }
        }

        prefix_sum[len - 1] = weighted;
    }

    return len;
}
