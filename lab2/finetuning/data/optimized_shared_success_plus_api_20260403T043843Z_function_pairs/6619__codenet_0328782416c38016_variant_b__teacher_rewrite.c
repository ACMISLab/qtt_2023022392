/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6619
 * Dataset record id: teacher::codenet_0328782416c38016_variant_b::grounded_direct_v1
 * sample_id: codenet_0328782416c38016_variant_b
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
int count_digit_combination_sums(int pick_count, int target_sum) {
    if (pick_count < 0 || pick_count > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int ways[10][46];
    for (int i = 0; i <= 9; ++i) {
        for (int s = 0; s <= 45; ++s) {
            ways[i][s] = 0;
        }
    }

    ways[0][0] = 1;

    for (int digit = 1; digit <= 9; ++digit) {
        for (int used = pick_count; used >= 1; --used) {
            for (int s = target_sum; s >= digit; --s) {
                ways[used][s] += ways[used - 1][s - digit];
            }
        }
    }

    return ways[pick_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_combination_sums(int pick_count, int target_sum)
{
    if (pick_count < 0 || pick_count > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int ways[10][46] = {0};

    ways[0][0] = 1;

    for (int digit = 1; digit <= 9; ++digit) {
        int used_max = pick_count < digit ? pick_count : digit;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        for (int used = used_max; used >= 1; --used) {
            int *dst = ways[used];
            const int *src = ways[used - 1];
            for (int s = digit; s <= target_sum;) {
                size_t rem = (size_t)(target_sum - s + 1);
                size_t vl = rem > vlmax ? vlmax : rem;
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + s, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + (s - digit), vl);
                __riscv_vse32_v_i32m1(dst + s, __riscv_vadd_vv_i32m1(vdst, vsrc, vl), vl);
                s += (int)vl;
            }
        }
    }

    return ways[pick_count][target_sum];
}
