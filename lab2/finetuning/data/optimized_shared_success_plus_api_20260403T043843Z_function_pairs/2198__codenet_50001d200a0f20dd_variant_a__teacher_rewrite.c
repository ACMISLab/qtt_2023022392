/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2198
 * Dataset record id: teacher::codenet_50001d200a0f20dd_variant_a::grounded_direct_v1
 * sample_id: codenet_50001d200a0f20dd_variant_a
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
int build_prefix_alignment_profile(const int *series, int n, int stride, int max_skips, int *profile, int *best_shift) {
    if (!series || !profile || !best_shift || n <= 0 || stride <= 0 || max_skips < 0) {
        return -1;
    }

    profile[0] = n;
    *best_shift = 0;

    int shift = 1;
    int best_len = 0;
    int total = 0;

    while (shift < n) {
        int ref = 0;
        int cur = shift;
        int skips = 0;
        int matches = 0;

        while (ref < n && cur < n) {
            int a = series[ref * stride];
            int b = series[cur * stride];

            if (a == b) {
                matches++;
                ref++;
                cur++;
            } else if (skips < max_skips && cur + 1 < n && series[ref * stride] == series[(cur + 1) * stride]) {
                skips++;
                cur++;
            } else if (skips < max_skips && ref + 1 < n && series[(ref + 1) * stride] == series[cur * stride]) {
                skips++;
                ref++;
            } else {
                break;
            }
        }

        profile[shift] = matches;
        total += matches;

        if (matches > best_len) {
            best_len = matches;
            *best_shift = shift;
        }

        shift++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prefix_alignment_profile(const int *series, int n, int stride, int max_skips, int *profile, int *best_shift)
{
    if (!series || !profile || !best_shift || n <= 0 || stride <= 0 || max_skips < 0) {
        return -1;
    }

    profile[0] = n;
    *best_shift = 0;

    int best_len = 0;
    int total = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int shift = 1; shift < n; ++shift) {
        int ref = 0;
        int cur = shift;
        int skips = 0;
        int matches = 0;

        while (ref < n && cur < n) {
            int remaining = n - ref;
            int cur_remaining = n - cur;
            if (cur_remaining < remaining) {
                remaining = cur_remaining;
            }
            if (remaining <= 0) {
                break;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const int *pref = series + (size_t)ref * (size_t)stride;
            const int *pcur = series + (size_t)cur * (size_t)stride;
            vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)pref, byte_stride, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)pcur, byte_stride, vl);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            vbool32_t mm = __riscv_vmnot_m_b32(meq, vl);
            long first_mismatch = __riscv_vfirst_m_b32(mm, vl);

            if (first_mismatch < 0) {
                int adv = (int)vl;
                ref += adv;
                cur += adv;
                matches += adv;
                continue;
            }

            if (first_mismatch > 0) {
                int adv = (int)first_mismatch;
                ref += adv;
                cur += adv;
                matches += adv;
            }

            if (ref >= n || cur >= n) {
                break;
            }

            int a0 = series[(size_t)ref * (size_t)stride];
            int b0 = series[(size_t)cur * (size_t)stride];

            if (a0 == b0) {
                ref++;
                cur++;
                matches++;
            } else if (skips < max_skips && cur + 1 < n &&
                       series[(size_t)ref * (size_t)stride] == series[(size_t)(cur + 1) * (size_t)stride]) {
                skips++;
                cur++;
            } else if (skips < max_skips && ref + 1 < n &&
                       series[(size_t)(ref + 1) * (size_t)stride] == series[(size_t)cur * (size_t)stride]) {
                skips++;
                ref++;
            } else {
                break;
            }
        }

        profile[shift] = matches;
        total += matches;

        if (matches > best_len) {
            best_len = matches;
            *best_shift = shift;
        }
    }

    return total;
}
