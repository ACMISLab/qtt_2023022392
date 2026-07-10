/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4603
 * Dataset record id: teacher::codenet_b24e3323371f2bbd_variant_a::grounded_direct_v1
 * sample_id: codenet_b24e3323371f2bbd_variant_a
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
int count_digit_subset_sums(int choose_count, int target_sum, int *sum_profile) {
    if (choose_count < 0 || choose_count > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int dp[(10 + 1) * (45 + 1)];
    for (int i = 0; i < (10 + 1) * (45 + 1); ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int max_pick = choose_count < (digit + 1) ? choose_count : (digit + 1);
        for (int picked = max_pick; picked >= 1; --picked) {
            int *row = dp + picked * (45 + 1);
            int *prev = dp + (picked - 1) * (45 + 1);
            for (int sum = 45; sum >= digit; --sum) {
                int add = prev[sum - digit];
                if (add != 0) {
                    row[sum] += add;
                }
            }
        }
    }

    if (sum_profile != 0) {
        int *final_row = dp + choose_count * (45 + 1);
        for (int sum = 0; sum <= 45; ++sum) {
            sum_profile[sum] = final_row[sum];
        }
    }

    return dp[choose_count * (45 + 1) + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_subset_sums(int choose_count, int target_sum, int *sum_profile)
{
    if (choose_count < 0 || choose_count > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int dp[(10 + 1) * (45 + 1)];
    const int total = (10 + 1) * (45 + 1);
    size_t init_vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, init_vlmax);
    int i = 0;
    for (; i + (int)init_vlmax <= total; i += (int)init_vlmax) {
        __riscv_vse32_v_i32m1(dp + i, vzero, init_vlmax);
    }
    if (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        __riscv_vse32_v_i32m1(dp + i, vzero, vl);
    }
    dp[0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int max_pick = choose_count < (digit + 1) ? choose_count : (digit + 1);
        int span = (45 + 1) - digit;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
        for (int picked = max_pick; picked >= 1; --picked) {
            int *row = dp + picked * (45 + 1);
            int *prev = dp + (picked - 1) * (45 + 1);
            int *row_d = row + digit;

            int k = 0;
            for (; k + (int)vlmax <= span; k += (int)vlmax) {
                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_d + k, vlmax);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + k, vlmax);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vrow, vprev, vlmax);
                __riscv_vse32_v_i32m1(row_d + k, vout, vlmax);
            }
            if (k < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - k));
                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_d + k, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + k, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vrow, vprev, vl);
                __riscv_vse32_v_i32m1(row_d + k, vout, vl);
            }
        }
    }

    if (sum_profile != 0) {
        int *final_row = dp + choose_count * (45 + 1);
        const int len = (45 + 1);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        int sum = 0;
        for (; sum + (int)vlmax <= len; sum += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(final_row + sum, vlmax);
            __riscv_vse32_v_i32m1(sum_profile + sum, v, vlmax);
        }
        if (sum < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - sum));
            vint32m1_t v = __riscv_vle32_v_i32m1(final_row + sum, vl);
            __riscv_vse32_v_i32m1(sum_profile + sum, v, vl);
        }
    }

    return dp[choose_count * (45 + 1) + target_sum];
}
