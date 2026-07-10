/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4359
 * Dataset record id: teacher::codenet_a79cf60371f5ab3f_variant_b::grounded_direct_v1
 * sample_id: codenet_a79cf60371f5ab3f_variant_b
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
int count_strict_digit_combinations(int choose_count, int target_sum, int table[10][46]) {
    int d, s, digit;
    if (choose_count < 0 || choose_count > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    for (d = 0; d <= 9; ++d) {
        for (s = 0; s <= 45; ++s) {
            table[d][s] = 0;
        }
    }

    table[0][0] = 1;

    for (digit = 1; digit <= 9; ++digit) {
        for (d = choose_count; d >= 1; --d) {
            int *row = table[d];
            int *prev = table[d - 1];
            for (s = target_sum; s >= digit; --s) {
                row[s] += prev[s - digit];
            }
        }
    }

    return table[choose_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_combinations(int choose_count, int target_sum, int table[10][46]) {
    int d, s, digit;
    if (choose_count < 0 || choose_count > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    for (d = 0; d <= 9; ++d) {
        int *row = table[d];
        int idx = 0;
        while (idx < 46) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(46 - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + idx), vz, vl);
            idx += (int)vl;
        }
    }

    table[0][0] = 1;

    for (digit = 1; digit <= 9; ++digit) {
        for (d = choose_count; d >= 1; --d) {
            int *row = table[d];
            int *prev = table[d - 1];

            int start = digit;
            while (start <= target_sum) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target_sum - start + 1));

                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&row[start], vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)&prev[start - digit], vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vrow, vprev, vl);
                __riscv_vse32_v_i32m1((int32_t *)&row[start], vsum, vl);

                start += (int)vl;
            }
        }
    }

    return table[choose_count][target_sum];
}
