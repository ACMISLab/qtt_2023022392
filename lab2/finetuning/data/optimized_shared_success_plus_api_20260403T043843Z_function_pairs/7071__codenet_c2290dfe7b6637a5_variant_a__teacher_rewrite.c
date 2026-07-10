/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7071
 * Dataset record id: teacher::codenet_c2290dfe7b6637a5_variant_a::grounded_direct_v1
 * sample_id: codenet_c2290dfe7b6637a5_variant_a
 * split: val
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
int build_prime_prefix_profile(const int *is_composite, int n, int stride,
                               int *prime_prefix, int *gap_bins, int bin_count) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < bin_count; ++i) {
        gap_bins[i] = 0;
    }

    int prime_count = 0;
    int prev_prime = -1;
    int gap_sum = 0;
    int composite_run = 0;
    int composite_run_penalty = 0;

    for (int i = 0; i < n; ++i) {
        int value = i + 1;
        int composite = is_composite[i * stride];

        if (value >= 2 && composite == 0) {
            ++prime_count;
            if (prev_prime >= 0) {
                int gap = i - prev_prime;
                gap_sum += gap;
                if (bin_count > 0) {
                    int bin = (gap < bin_count) ? gap : (bin_count - 1);
                    gap_bins[bin] += 1;
                }
            }
            prev_prime = i;
            composite_run = 0;
        } else {
            ++composite_run;
            if (composite_run > 3 && (i % 2 == 0)) {
                composite_run_penalty += composite_run - 3;
            }
        }

        prime_prefix[i] = prime_count;
    }

    return gap_sum - composite_run_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_prefix_profile(const int *is_composite, int n, int stride, int *prime_prefix, int *gap_bins, int bin_count)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int z = 0;
    for (int i = 0; i < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(z, vl);
        __riscv_vse32_v_i32m1(gap_bins + i, vz, vl);
        i += (int)vl;
    }

    int prime_count = 0;
    int prev_prime = -1;
    int gap_sum = 0;
    int composite_run = 0;
    int composite_run_penalty = 0;

    const int *p = is_composite;
    for (int idx = 0; idx < n; ++idx, p += stride) {
        int composite = *p;
        if (idx >= 1 && composite == 0) {
            ++prime_count;
            if (prev_prime >= 0) {
                int gap = idx - prev_prime;
                gap_sum += gap;
                if (bin_count > 0) {
                    int bin = (gap < bin_count) ? gap : (bin_count - 1);
                    gap_bins[bin] += 1;
                }
            }
            prev_prime = idx;
            composite_run = 0;
        } else {
            ++composite_run;
            if (composite_run > 3 && ((idx & 1) == 0)) {
                composite_run_penalty += composite_run - 3;
            }
        }
        prime_prefix[idx] = prime_count;
    }

    return gap_sum - composite_run_penalty;
}
