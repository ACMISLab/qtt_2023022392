/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0459
 * Dataset record id: teacher::codenet_0b490ce6eb6777aa_variant_a::grounded_direct_v1
 * sample_id: codenet_0b490ce6eb6777aa_variant_a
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
int select_best_stride_match(const int *signal, int signal_len,
                             const int *pattern, int pattern_len,
                             int stride, int tolerance,
                             int *best_score_out, int *match_flags) {
    if (signal == 0 || pattern == 0 || signal_len <= 0 || pattern_len <= 0 || stride <= 0) {
        if (best_score_out) {
            *best_score_out = 0;
        }
        return -1;
    }

    int max_start = signal_len - (pattern_len - 1) * stride - 1;
    if (max_start < 0) {
        if (best_score_out) {
            *best_score_out = 0;
        }
        return -1;
    }

    int best_start = -1;
    int best_score = -2147483647;

    for (int start = 0; start <= max_start; ++start) {
        const int *base = signal + start;
        int score = 0;
        int hit_count = 0;

        for (int k = 0; k < pattern_len; ++k) {
            int v = base[k * stride];
            int diff = v - pattern[k];
            if (diff < 0) {
                diff = -diff;
            }

            if (diff <= tolerance) {
                score += 12;
                hit_count += 1;
            } else {
                score -= diff;
            }

            if (k > 0) {
                int prev = base[(k - 1) * stride];
                if (v < prev) {
                    score -= (prev - v) / 2;
                }
            }
        }

        score += hit_count * 3;

        if (score > best_score) {
            best_score = score;
            best_start = start;
        }
    }

    if (match_flags && best_start >= 0) {
        const int *base = signal + best_start;
        for (int k = 0; k < pattern_len; ++k) {
            int diff = base[k * stride] - pattern[k];
            if (diff < 0) {
                diff = -diff;
            }
            match_flags[k] = (diff <= tolerance) ? 1 : 0;
        }
    }

    if (best_score_out) {
        *best_score_out = (best_start >= 0) ? best_score : 0;
    }

    return best_start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_best_stride_match(const int *signal, int signal_len, const int *pattern, int pattern_len, int stride, int tolerance, int *best_score_out, int *match_flags)
{
    if (signal == 0 || pattern == 0 || signal_len <= 0 || pattern_len <= 0 || stride <= 0) {
        if (best_score_out) {
            *best_score_out = 0;
        }
        return -1;
    }

    int max_start = signal_len - (pattern_len - 1) * stride - 1;
    if (max_start < 0) {
        if (best_score_out) {
            *best_score_out = 0;
        }
        return -1;
    }

    int best_start = -1;
    int best_score = -2147483647;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int start = 0; start <= max_start; ++start) {
        const int *base = signal + start;
        int score = 0;
        int hit_count = 0;

        {
            int v0 = base[0];
            int diff0 = v0 - pattern[0];
            if (diff0 < 0) {
                diff0 = -diff0;
            }
            if (diff0 <= tolerance) {
                score += 12;
                hit_count += 1;
            } else {
                score -= diff0;
            }
        }

        int k = 1;
        while (k < pattern_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pattern_len - k));

            const int32_t *sig_ptr = (const int32_t *)(base + (ptrdiff_t)k * (ptrdiff_t)stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(sig_ptr, byte_stride, vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pattern + k), vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vs, vp, vl);
            {
                vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vdiff_neg, vneg, vl);
            }

            vbool32_t vmatch = __riscv_vmsle_vx_i32m1_b32(vdiff, tolerance, vl);

            vint32m1_t vscore = __riscv_vneg_v_i32m1(vdiff, vl);
            vscore = __riscv_vmerge_vxm_i32m1(vscore, 12, vmatch, vl);

            vint32m1_t vprev = __riscv_vlse32_v_i32m1((const int32_t *)(base + (ptrdiff_t)(k - 1) * (ptrdiff_t)stride), byte_stride, vl);
            vbool32_t vdesc = __riscv_vmslt_vv_i32m1_b32(vs, vprev, vl);
            vint32m1_t vpen = __riscv_vsub_vv_i32m1(vprev, vs, vl);
            vpen = __riscv_vsra_vx_i32m1(vpen, 1, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vpen_masked = __riscv_vmerge_vvm_i32m1(vzero, vpen, vdesc, vl);
            vscore = __riscv_vsub_vv_i32m1(vscore, vpen_masked, vl);

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vscore, vacc, vl);
            int partial = 0;
            __riscv_vse32_v_i32m1(&partial, vred, 1);
            score += partial;

            vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, vmatch, vl);
            vred = __riscv_vredsum_vs_i32m1_i32m1(vhit, vacc, vl);
            __riscv_vse32_v_i32m1(&partial, vred, 1);
            hit_count += partial;

            k += (int)vl;
        }

        score += hit_count * 3;

        if (score > best_score) {
            best_score = score;
            best_start = start;
        }
    }

    if (match_flags && best_start >= 0) {
        const int *base = signal + best_start;

        for (int k = 0; k < pattern_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pattern_len - k));
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(base + (ptrdiff_t)k * (ptrdiff_t)stride), byte_stride, vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pattern + k), vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vs, vp, vl);
            {
                vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vdiff_neg, vneg, vl);
            }

            vbool32_t vmatch = __riscv_vmsle_vx_i32m1_b32(vdiff, tolerance, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, vmatch, vl);
            __riscv_vse32_v_i32m1((int32_t *)(match_flags + k), vflag, vl);
            k += (int)vl;
        }
    }

    if (best_score_out) {
        *best_score_out = (best_start >= 0) ? best_score : 0;
    }

    return best_start;
}
