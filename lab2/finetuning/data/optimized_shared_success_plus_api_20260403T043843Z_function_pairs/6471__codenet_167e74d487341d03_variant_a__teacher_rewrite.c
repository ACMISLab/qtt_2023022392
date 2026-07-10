/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6471
 * Dataset record id: teacher::codenet_167e74d487341d03_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_167e74d487341d03_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_strided_increasing_masks(const int *a, int n, int stride, int *best_sum) {
    int m = 0;
    int idx;
    int valid_count = 0;
    int local_best = 0;
    int has_best = 0;

    if (a == 0 || best_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (idx = 0; idx < n && m < 20; idx += stride) {
        ++m;
    }

    if (m == 0) {
        *best_sum = 0;
        return 0;
    }

    {
        unsigned int mask_limit = 1u << m;
        unsigned int mask;
        for (mask = 1; mask < mask_limit; ++mask) {
            int sum = 0;
            int last = 0;
            int started = 0;
            int ok = 1;
            int pos = 0;

            for (idx = 0; idx < n && pos < m; idx += stride, ++pos) {
                if ((mask & (1u << pos)) == 0u) {
                    continue;
                }

                {
                    int v = a[idx];
                    if (!started || v > last) {
                        last = v;
                        sum += v;
                        started = 1;
                    } else {
                        ok = 0;
                        break;
                    }
                }
            }

            if (ok && started) {
                ++valid_count;
                if (!has_best || sum > local_best) {
                    local_best = sum;
                    has_best = 1;
                }
            }
        }
    }

    *best_sum = has_best ? local_best : 0;
    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_increasing_masks(const int *a, int n, int stride, int *best_sum)
{
    if (a == 0 || best_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int m = (n - 1) / stride + 1;
    if (m > 20) {
        m = 20;
    }
    if (m <= 0) {
        *best_sum = 0;
        return 0;
    }

    int sampled[20];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(a + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(sampled + i, vs, vl);
        i += (int)vl;
    }

    int count_end[20];
    int best_end[20];

    int valid_count = 0;
    int local_best = sampled[0];

    for (int i = 0; i < m; ++i) {
        int vi = sampled[i];
        int ci = 1;
        int bi = vi;

        for (int j = 0; j < i; ++j) {
            if (sampled[j] < vi) {
                ci += count_end[j];
                int cand = best_end[j] + vi;
                if (cand > bi) {
                    bi = cand;
                }
            }
        }

        count_end[i] = ci;
        best_end[i] = bi;
        valid_count += ci;
        if (bi > local_best) {
            local_best = bi;
        }
    }

    *best_sum = local_best;
    return valid_count;
}
