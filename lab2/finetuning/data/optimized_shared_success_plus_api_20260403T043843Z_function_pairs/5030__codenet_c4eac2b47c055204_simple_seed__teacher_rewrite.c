/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5030
 * Dataset record id: teacher::codenet_c4eac2b47c055204_simple_seed::grounded_direct_v1
 * sample_id: codenet_c4eac2b47c055204_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void build_a_b_from_digits(int *restrict digits, int n, int *restrict a_out, int *restrict b_out) {
    for (int i = 0; i < n - 1; ++i) {
        for (int j = 0; j < n - 1 - i; ++j) {
            int x = digits[j];
            int y = digits[j + 1];
            int swap = x > y;
            digits[j] = swap ? y : x;
            digits[j + 1] = swap ? x : y;
        }
    }

    int a = 0;
    int b = 0;
    for (int i = 0; i < n; ++i) {
        a = a * 10 + digits[n - 1 - i];
        b = b * 10 + digits[i];
    }

    *a_out = a;
    *b_out = b;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_a_b_from_digits(int *restrict digits, int n, int *restrict a_out, int *restrict b_out)
{
    if (n <= 0) {
        *a_out = 0;
        *b_out = 0;
        return;
    }

    int all_small_digits = 1;
    for (int i = 0; i < n; ++i) {
        int d = digits[i];
        if ((unsigned)d > 9u) {
            all_small_digits = 0;
            break;
        }
    }

    if (all_small_digits) {
        int counts[10] = {0};
        for (int i = 0; i < n; ++i) {
            counts[digits[i]]++;
        }

        int pos = 0;
        for (int v = 0; v < 10; ++v) {
            int rem = counts[v];
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)rem);
                vint32m8_t vv = __riscv_vmv_v_x_i32m8((int32_t)v, vl);
                __riscv_vse32_v_i32m8((int32_t *)(digits + pos), vv, vl);
                pos += (int)vl;
                rem -= (int)vl;
            }
        }
    } else {
        for (int i = 0; i < n - 1; ++i) {
            for (int j = 0; j < n - 1 - i; ++j) {
                int x = digits[j];
                int y = digits[j + 1];
                int swap = x > y;
                digits[j] = swap ? y : x;
                digits[j + 1] = swap ? x : y;
            }
        }
    }

    int a = 0;
    int b = 0;
    for (int i = 0; i < n; ++i) {
        a = a * 10 + digits[n - 1 - i];
        b = b * 10 + digits[i];
    }

    *a_out = a;
    *b_out = b;
}
