/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4392
 * Dataset record id: teacher::codenet_a9954e301026b798_variant_a::grounded_direct_v1
 * sample_id: codenet_a9954e301026b798_variant_a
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
long long accumulate_divisor_gains(const int *input, int n, int min_base, unsigned char *blocked, int *gains) {
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        blocked[i] = 0;
        gains[i] = 0;
    }

    long long total_gain = 0;

    for (int i = 2; i < n; ++i) {
        if (blocked[i] || input[i] < min_base) {
            continue;
        }

        int base = input[i];
        int local_gain = 0;

        for (int j = i + i; j < n; j += i) {
            int diff = input[j] - base;
            if (diff >= 0) {
                blocked[j] = 1;
                local_gain += diff;
            } else if (((j / i) & 1) == 0) {
                blocked[j] = 0;
                local_gain -= diff;
            }
        }

        gains[i] = local_gain;
        total_gain += (long long)local_gain;
    }

    return total_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_divisor_gains(const int *input, int n, int min_base, unsigned char *blocked, int *gains)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vzero_u8 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(blocked + i), vzero_u8, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(gains + i), vzero_i32, vl);
        i += (int)vl;
    }

    long long total_gain = 0;

    for (int i = 2; i < n; ++i) {
        if (blocked[i] || input[i] < min_base) {
            continue;
        }

        int base = input[i];
        int local_gain = 0;

        for (int j = i + i; j < n; j += i) {
            int diff = input[j] - base;
            if (diff >= 0) {
                blocked[j] = 1;
                local_gain += diff;
            } else if (((j / i) & 1) == 0) {
                blocked[j] = 0;
                local_gain -= diff;
            }
        }

        gains[i] = local_gain;
        total_gain += (long long)local_gain;
    }

    return total_gain;
}
