/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2805
 * Dataset record id: teacher::codenet_673abc4dd18a2a4a_variant_a::grounded_direct_v1
 * sample_id: codenet_673abc4dd18a2a4a_variant_a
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
int reduce_gcd_strided(const int *data, int length, int stride, int *stable_flags) {
    if (data == 0 || stable_flags == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    long long current = 0;

    while (idx < length) {
        long long value = data[idx * stride];
        if (value < 0) {
            value = -value;
        }

        if (value == 0) {
            stable_flags[idx] = 0;
            idx++;
            continue;
        }

        if (current == 0) {
            current = value;
        } else {
            long long a = current;
            long long b = value;
            while (b != 0) {
                long long r = a % b;
                a = b;
                b = r;
            }
            current = a;
        }

        stable_flags[idx] = (current > 1) ? 1 : 0;
        if (current == 1) {
            int tail = idx + 1;
            while (tail < length) {
                stable_flags[tail] = 0;
                tail++;
            }
            return 1;
        }

        idx++;
    }

    if (current > 2147483647LL) {
        return 2147483647;
    }
    return (int)current;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_gcd_strided(const int *data, int length, int stride, int *stable_flags)
{
    if (data == 0 || stable_flags == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    long long current = 0;
    for (int idx = 0; idx < length; ++idx) {
        long long value = (long long)data[(long long)idx * (long long)stride];
        if (value < 0) {
            value = -value;
        }

        if (value == 0) {
            stable_flags[idx] = 0;
            continue;
        }

        if (current == 0) {
            current = value;
        } else {
            long long a = current;
            long long b = value;
            while (b != 0) {
                long long r = a % b;
                a = b;
                b = r;
            }
            current = a;
        }

        stable_flags[idx] = (current > 1) ? 1 : 0;
        if (current == 1) {
            int tail = idx + 1;
            while (tail < length) {
                size_t tvl = __riscv_vsetvl_e32m1((size_t)(length - tail));
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, tvl);
                __riscv_vse32_v_i32m1(stable_flags + tail, zeros, tvl);
                tail += (int)tvl;
            }
            return 1;
        }
    }

    if (current > 2147483647LL) {
        return 2147483647;
    }
    return (int)current;
}
