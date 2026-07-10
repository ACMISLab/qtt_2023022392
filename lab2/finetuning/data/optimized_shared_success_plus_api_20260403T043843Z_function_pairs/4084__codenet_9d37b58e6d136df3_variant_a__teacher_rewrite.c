/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4084
 * Dataset record id: teacher::codenet_9d37b58e6d136df3_variant_a::grounded_direct_v1
 * sample_id: codenet_9d37b58e6d136df3_variant_a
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
int longest_budgeted_decline_span(const int *samples, int n, int stride, int max_total_drop, int *end_idx) {
    if (samples == 0 || end_idx == 0 || n <= 0 || stride <= 0 || max_total_drop < 0) {
        return 0;
    }

    int best = 1;
    for (int i = 0; i < n; ++i) {
        int budget = max_total_drop;
        int end = i;

        for (int j = i + 1; j < n; ++j) {
            int prev = samples[(j - 1) * stride];
            int curr = samples[j * stride];

            if (curr < prev) {
                budget -= (prev - curr);
                if (budget < 0) {
                    break;
                }
            }

            end = j;
        }

        end_idx[i] = end;
        if (end - i + 1 > best) {
            best = end - i + 1;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_budgeted_decline_span(const int *samples, int n, int stride, int max_total_drop, int *end_idx)
{
    if (samples == 0 || end_idx == 0 || n <= 0 || stride <= 0 || max_total_drop < 0) {
        return 0;
    }

    if (n == 1) {
        end_idx[0] = 0;
        return 1;
    }

    int best = 1;
    int drops[n];
    long long prefix[n];
    drops[0] = 0;
    prefix[0] = 0;

    if (stride == 1) {
        for (int k = 1; k < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(samples + (k - 1), vl);
            vint32m1_t vcurr = __riscv_vle32_v_i32m1(samples + k, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, vcurr, vl);
            vint32m1_t vdrop = __riscv_vmax_vx_i32m1(vdiff, 0, vl);
            __riscv_vse32_v_i32m1(drops + k, vdrop, vl);
            k += (int)vl;
        }
    } else {
        long byte_stride = (long)stride * (long)sizeof(int);
        for (int k = 1; k < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vint32m1_t vprev =
                __riscv_vlse32_v_i32m1(samples + (k - 1) * stride, byte_stride, vl);
            vint32m1_t vcurr = __riscv_vlse32_v_i32m1(samples + k * stride, byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, vcurr, vl);
            vint32m1_t vdrop = __riscv_vmax_vx_i32m1(vdiff, 0, vl);
            __riscv_vse32_v_i32m1(drops + k, vdrop, vl);
            k += (int)vl;
        }
    }

    long long run = 0;
    for (int k = 1; k < n; ++k) {
        run += (long long)drops[k];
        prefix[k] = run;
    }

    int j = 0;
    for (int i = 0; i < n; ++i) {
        if (j < i) {
            j = i;
        }
        long long target = prefix[i] + (long long)max_total_drop;
        while ((j + 1) < n && prefix[j + 1] <= target) {
            ++j;
        }
        end_idx[i] = j;
        int len = (j - i) + 1;
        if (len > best) {
            best = len;
        }
    }

    return best;
}
