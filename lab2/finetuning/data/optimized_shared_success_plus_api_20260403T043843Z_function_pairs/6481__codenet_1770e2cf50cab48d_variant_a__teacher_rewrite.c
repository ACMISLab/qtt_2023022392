/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6481
 * Dataset record id: teacher::codenet_1770e2cf50cab48d_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1770e2cf50cab48d_variant_a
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
int prime_stride_accumulate(const int *values, int n, int stride, int max_value, unsigned char *prime_flags, int *prefix) {
    if (!values || !prime_flags || !prefix || n <= 0 || max_value < 2) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    prime_flags[1] = 0;

    for (int p = 2; p * p <= max_value; ++p) {
        if (prime_flags[p]) {
            for (int m = p * p; m <= max_value; m += p) {
                prime_flags[m] = 0;
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        prefix[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int v = values[i];
        if (v >= 2 && v <= max_value && prime_flags[v]) {
            acc += v;
        } else if (v >= 0) {
            acc -= (v & 1);
        }

        int end = i + stride;
        if (end > n) {
            end = n;
        }
        for (int j = i; j < end; ++j) {
            prefix[j] = acc;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_accumulate(const int *values, int n, int stride, int max_value, unsigned char *prime_flags, int *prefix)
{
    if (!values || !prime_flags || !prefix || n <= 0 || max_value < 2) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i <= max_value; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max_value + 1 - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(prime_flags + i, vone, vl);
        i += (int)vl;
    }
    prime_flags[0] = 0;
    prime_flags[1] = 0;

    for (int p = 2; p * p <= max_value; ++p) {
        if (prime_flags[p]) {
            for (int m = p * p; m <= max_value; m += p) {
                prime_flags[m] = 0;
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prefix + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; i += stride) {
        int v = values[i];
        if (v >= 2 && v <= max_value && prime_flags[v]) {
            acc += v;
        } else if (v >= 0) {
            acc -= (v & 1);
        }

        int end = i + stride;
        if (end > n) {
            end = n;
        }
        for (int j = i; j < end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(acc, vl);
            __riscv_vse32_v_i32m1(prefix + j, vacc, vl);
            j += (int)vl;
        }
    }

    return acc;
}
