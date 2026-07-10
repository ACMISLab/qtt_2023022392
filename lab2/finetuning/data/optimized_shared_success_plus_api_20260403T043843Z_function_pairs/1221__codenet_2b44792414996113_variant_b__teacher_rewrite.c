/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1221
 * Dataset record id: teacher::codenet_2b44792414996113_variant_b::grounded_direct_v1
 * sample_id: codenet_2b44792414996113_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int count_digit_combo_matrix(int choose_count, int target_sum, int start_digit, int max_sum, int ways[11][max_sum + 1]) {
    if (choose_count < 0 || choose_count > 10 || start_digit < 0 || start_digit > 10) return 0;
    if (target_sum < 0 || target_sum > max_sum) return 0;
    if (choose_count > 10 - start_digit) return 0;

    for (int r = 0; r < 11; ++r) {
        for (int c = 0; c <= max_sum; ++c) {
            ways[r][c] = 0;
        }
    }
    ways[0][0] = 1;

    for (int digit = start_digit; digit < 10; ++digit) {
        int available = digit - start_digit + 1;
        int pick_limit = choose_count < available ? choose_count : available;

        for (int picks = pick_limit; picks >= 1; --picks) {
            int *curr_row = ways[picks];
            int *prev_row = ways[picks - 1];

            for (int block_hi = max_sum; block_hi >= digit; block_hi -= 16) {
                int block_lo = block_hi - 15;
                if (block_lo < digit) block_lo = digit;

                for (int sum = block_hi; sum >= block_lo; --sum) {
                    curr_row[sum] += prev_row[sum - digit];
                }
            }
        }
    }

    return ways[choose_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_combo_matrix(int choose_count, int target_sum, int start_digit, int max_sum, int ways[11][max_sum + 1])
{
    if (choose_count < 0 || choose_count > 10 || start_digit < 0 || start_digit > 10) return 0;
    if (target_sum < 0 || target_sum > max_sum) return 0;
    if (choose_count > 10 - start_digit) return 0;

    for (int r = 0; r < 11; ++r) {
        int c = 0;
        while (c <= max_sum) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_sum + 1 - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&ways[r][c], vz, vl);
            c += (int)vl;
        }
    }
    ways[0][0] = 1;

    for (int digit = start_digit; digit < 10; ++digit) {
        int available = digit - start_digit + 1;
        int pick_limit = choose_count < available ? choose_count : available;

        if (digit > max_sum) continue;
        int span = max_sum - digit + 1;

        for (int picks = pick_limit; picks >= 1; --picks) {
            int *curr_row = ways[picks];
            int *prev_row = ways[picks - 1];

            int idx = 0;
            while (idx < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - idx));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(&curr_row[digit + idx], vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(&prev_row[idx], vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                __riscv_vse32_v_i32m1(&curr_row[digit + idx], vsum, vl);
                idx += (int)vl;
            }
        }
    }

    return ways[choose_count][target_sum];
}
