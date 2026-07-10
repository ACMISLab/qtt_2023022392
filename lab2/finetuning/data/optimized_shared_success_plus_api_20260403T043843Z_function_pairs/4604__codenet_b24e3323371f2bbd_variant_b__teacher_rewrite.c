/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4604
 * Dataset record id: teacher::codenet_b24e3323371f2bbd_variant_b::grounded_direct_v1
 * sample_id: codenet_b24e3323371f2bbd_variant_b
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
int count_distinct_digit_sum_paths(int pick_count, int target_sum) {
    if (pick_count < 0 || pick_count > 10) return 0;
    if (target_sum < 0 || target_sum > 45) return 0;

    int ways[11][46];
    for (int used = 0; used <= 10; ++used) {
        for (int sum = 0; sum <= 45; ++sum) {
            ways[used][sum] = 0;
        }
    }
    ways[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        for (int used = pick_count; used >= 1; --used) {
            for (int sum = target_sum; sum >= digit; --sum) {
                ways[used][sum] += ways[used - 1][sum - digit];
            }
        }
    }

    return ways[pick_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_distinct_digit_sum_paths(int pick_count, int target_sum)
{
    if (pick_count < 0 || pick_count > 10) return 0;
    if (target_sum < 0 || target_sum > 45) return 0;

    int ways[11][46];

    const int cols = 46;
    size_t init_vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, init_vlmax);
    for (int used = 0; used <= pick_count; ++used) {
        int sum = 0;
        for (; sum + (int)init_vlmax <= cols; sum += (int)init_vlmax) {
            __riscv_vse32_v_i32m1(&ways[used][sum], vzero, init_vlmax);
        }
        if (sum < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - sum));
            __riscv_vse32_v_i32m1(&ways[used][sum], vzero, vl);
        }
    }

    ways[0][0] = 1;

    for (int digit = 0; digit <= 9 && digit <= target_sum; ++digit) {
        int max_used = pick_count < (digit + 1) ? pick_count : (digit + 1);
        int span = target_sum - digit + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);

        for (int used = max_used; used >= 1; --used) {
            int *dst = &ways[used][digit];
            int *src = &ways[used - 1][0];

            int k = 0;
            for (; k + (int)vlmax <= span; k += (int)vlmax) {
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + k, vlmax);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + k, vlmax);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, vsrc, vlmax);
                __riscv_vse32_v_i32m1(dst + k, vout, vlmax);
            }
            if (k < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - k));
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + k, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + k, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1(dst + k, vout, vl);
            }
        }
    }

    return ways[pick_count][target_sum];
}
