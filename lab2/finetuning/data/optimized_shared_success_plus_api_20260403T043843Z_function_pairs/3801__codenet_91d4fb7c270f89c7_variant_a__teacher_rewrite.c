/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3801
 * Dataset record id: teacher::codenet_91d4fb7c270f89c7_variant_a::grounded_direct_v1
 * sample_id: codenet_91d4fb7c270f89c7_variant_a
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
int count_weighted_subset_matches(const int *arr, int len, int stride, int n, int target, int *hist, int hist_len) {
    if (!arr || !hist || len <= 0 || stride <= 0 || hist_len <= 0 || n < 0) {
        return 0;
    }

    for (int i = 0; i < hist_len; ++i) {
        hist[i] = 0;
    }

    int exact_count = 0;
    for (int mask = 0; mask < (1 << 10); ++mask) {
        int bitcnt = 0;
        int sum = 0;

        for (int j = 0; j < 10; ++j) {
            if (mask & (1 << j)) {
                int idx = (j * stride) % len;
                bitcnt++;
                sum += arr[idx] + j;
            }
        }

        if (bitcnt == n) {
            int delta = sum - target;
            if (delta < 0) {
                delta = -delta;
            }

            if (delta < hist_len) {
                hist[delta] += 1;
            } else {
                hist[hist_len - 1] += 1;
            }

            if (sum == target) {
                exact_count++;
            }
        }
    }

    return exact_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_subset_matches(const int *arr, int len, int stride, int n, int target, int *hist, int hist_len)
{
    if (!arr || !hist || len <= 0 || stride <= 0 || hist_len <= 0 || n < 0) {
        return 0;
    }

    int hz = 0;
    while (hz < hist_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - hz));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hist + hz, zeros, vl);
        hz += (int)vl;
    }

    int base_vals[10];
    for (int j = 0; j < 10; ++j) {
        int idx = (j * stride) % len;
        base_vals[j] = arr[idx] + j;
    }

    int sums[1024];
    int counts[1024];
    sums[0] = 0;
    counts[0] = 0;

    for (int j = 0; j < 10; ++j) {
        int span = 1 << j;
        int k = 0;
        while (k < span) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(span - k));

            vint32m1_t v_sum = __riscv_vle32_v_i32m1(sums + k, vl);
            vint32m1_t v_sum_new = __riscv_vadd_vx_i32m1(v_sum, base_vals[j], vl);
            __riscv_vse32_v_i32m1(sums + span + k, v_sum_new, vl);

            vint32m1_t v_cnt = __riscv_vle32_v_i32m1(counts + k, vl);
            vint32m1_t v_cnt_new = __riscv_vadd_vx_i32m1(v_cnt, 1, vl);
            __riscv_vse32_v_i32m1(counts + span + k, v_cnt_new, vl);

            k += (int)vl;
        }
    }

    const int hist_last = hist_len - 1;
    int exact_count = 0;
    for (int mask = 0; mask < (1 << 10); ++mask) {
        if (counts[mask] == n) {
            int sum = sums[mask];
            int delta = sum - target;
            if (delta < 0) {
                delta = -delta;
            }

            hist[(delta < hist_len) ? delta : hist_last] += 1;
            exact_count += (sum == target);
        }
    }

    return exact_count;
}
