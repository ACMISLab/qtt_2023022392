/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3872
 * Dataset record id: teacher::codenet_9407cbd29b5db839_variant_a::grounded_direct_v1
 * sample_id: codenet_9407cbd29b5db839_variant_a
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
int count_unique_desc_sums(int num, int target, int max_value, int stride,
                           int *dp, int dp_len, int *samples, int samples_len) {
    if (!dp || num < 0 || target < 0 || max_value < 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long rows = (long long)num + 1;
    long long cols = (long long)target + 1;
    long long need_ll = rows * cols;
    if (need_ll <= 0 || need_ll > dp_len) {
        return 0;
    }

    int need = (int)need_ll;
    for (int i = 0; i < need; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int value = 0; value <= max_value; ++value) {
        int max_pick = value + 1;
        if (max_pick > num) {
            max_pick = num;
        }
        for (int pick = max_pick; pick >= 1; --pick) {
            int base = pick * (target + 1);
            int prev = (pick - 1) * (target + 1);
            for (int sum = target; sum >= value; --sum) {
                int add = dp[prev + (sum - value)];
                if (add != 0) {
                    dp[base + sum] += add;
                }
            }
        }
    }

    if (samples && samples_len > 0) {
        int row = num * (target + 1);
        int out = 0;
        int running = 0;
        for (int pos = 0; pos <= target && out < samples_len; pos += stride) {
            int v = dp[row + pos];
            if (((pos / stride) & 1) == 0) {
                running += v;
            } else if (running > v) {
                running -= v;
            } else {
                running = 0;
            }
            samples[out++] = running;
        }
    }

    return dp[num * (target + 1) + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_unique_desc_sums(int num, int target, int max_value, int stride, int *dp, int dp_len, int *samples, int samples_len)
{
    if (!dp || num < 0 || target < 0 || max_value < 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long rows = (long long)num + 1;
    long long cols = (long long)target + 1;
    long long need_ll = rows * cols;
    if (need_ll <= 0 || need_ll > (long long)dp_len) {
        return 0;
    }

    int need = (int)need_ll;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)need);
    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < need; ) {
        size_t remaining = (size_t)(need - i);
        size_t vl = remaining < vlmax ? remaining : vlmax;
        __riscv_vse32_v_i32m1(dp + i, vz, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    int row_width = target + 1;
    for (int value = 0; value <= max_value; ++value) {
        int max_pick = value + 1;
        if (max_pick > num) {
            max_pick = num;
        }
        for (int pick = max_pick; pick >= 1; --pick) {
            int base = pick * row_width;
            int prev = (pick - 1) * row_width;
            int *dst_row = dp + base;
            const int *src_row = dp + prev;
            for (int sum = target; sum >= value; ) {
                size_t remaining = (size_t)(sum - value + 1);
                size_t vl = remaining < vlmax ? remaining : vlmax;
                int start = sum - (int)vl + 1;
                int *dst_ptr = dst_row + start;
                const int *src_ptr = src_row + (start - value);

                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst_ptr, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_ptr, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);
                __riscv_vse32_v_i32m1_m(nz, dst_ptr, vout, vl);

                sum -= (int)vl;
            }
        }
    }

    if (samples && samples_len > 0) {
        int row = num * row_width;
        int out = 0;
        int running = 0;
        for (int pos = 0; pos <= target && out < samples_len; pos += stride) {
            int v = dp[row + pos];
            if (((pos / stride) & 1) == 0) {
                running += v;
            } else if (running > v) {
                running -= v;
            } else {
                running = 0;
            }
            samples[out++] = running;
        }
    }

    return dp[num * row_width + target];
}
