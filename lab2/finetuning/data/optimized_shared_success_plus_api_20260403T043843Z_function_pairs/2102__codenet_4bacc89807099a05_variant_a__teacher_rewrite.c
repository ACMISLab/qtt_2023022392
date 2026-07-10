/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2102
 * Dataset record id: teacher::codenet_4bacc89807099a05_variant_a::grounded_direct_v1
 * sample_id: codenet_4bacc89807099a05_variant_a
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
int choose_unique_digits_strided(const int *arr, int len, int stride, int pick_count, int target_sum, int *flags) {
    if (arr == 0 || flags == 0 || len <= 0 || stride <= 0 || pick_count < 0) {
        return 0;
    }

    int used[10] = {0};
    for (int i = 0; i < len; ++i) {
        flags[i] = 0;
    }

    int picked = 0;
    int sum = 0;

    for (int i = 0; i < len && picked < pick_count; i += stride) {
        int digit = arr[i] % 10;
        if (digit < 0) {
            digit += 10;
        }

        if (used[digit] == 0) {
            used[digit] = 1;
            flags[i] = 1;
            sum += digit;
            ++picked;
        } else if (i + 1 < len) {
            int alt = arr[i + 1] % 10;
            if (alt < 0) {
                alt += 10;
            }
            if (used[alt] == 0) {
                used[alt] = 1;
                flags[i + 1] = 1;
                sum += alt;
                ++picked;
            }
        }
    }

    if (picked != pick_count) {
        return 0;
    }

    int negative_penalty = 0;
    for (int i = 0; i < len; ++i) {
        if (flags[i] != 0 && arr[i] < 0) {
            ++negative_penalty;
        }
    }

    return (sum - negative_penalty) == target_sum ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_unique_digits_strided(const int *arr, int len, int stride, int pick_count, int target_sum, int *flags)
{
    if (arr == 0 || flags == 0 || len <= 0 || stride <= 0 || pick_count < 0) {
        return 0;
    }

    int used[10] = {0};
    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flags + i, vzero, vl);
        i += (int)vl;
    }

    int picked = 0;
    int sum = 0;
    int negative_penalty = 0;

    for (int i = 0; i < len && picked < pick_count; i += stride) {
        int digit = arr[i] % 10;
        if (digit < 0) {
            digit += 10;
        }

        if (used[digit] == 0) {
            used[digit] = 1;
            flags[i] = 1;
            sum += digit;
            if (arr[i] < 0) {
                ++negative_penalty;
            }
            ++picked;
        } else if (i + 1 < len) {
            int alt = arr[i + 1] % 10;
            if (alt < 0) {
                alt += 10;
            }
            if (used[alt] == 0) {
                used[alt] = 1;
                flags[i + 1] = 1;
                sum += alt;
                if (arr[i + 1] < 0) {
                    ++negative_penalty;
                }
                ++picked;
            }
        }
    }

    if (picked != pick_count) {
        return 0;
    }

    return (sum - negative_penalty) == target_sum ? 1 : 0;
}
