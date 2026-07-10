/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2395
 * Dataset record id: teacher::codenet_56e63fb014571f26_variant_a::grounded_direct_v1
 * sample_id: codenet_56e63fb014571f26_variant_a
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
long long strided_prime_weighted_reduce(const int *data, int n, int stride, int *prime_flag, long long *running_sum) {
    if (n <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;

    for (int i = 0; i < n; ++i) {
        prime_flag[i] = 1;
    }
    prime_flag[0] = 0;
    if (n > 1) {
        prime_flag[1] = 0;
    }

    for (int i = 2; i * i < n; ++i) {
        if (!prime_flag[i]) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            prime_flag[j] = 0;
        }
    }

    long long acc = 0;
    int prev = data[0];

    for (int i = 0; i < n; i += step) {
        int v = data[i];
        if (prime_flag[i]) {
            acc += (long long)v * (i + 1);
        } else if (v >= prev) {
            acc += (long long)(v - prev);
        } else {
            acc -= (long long)(prev - v);
        }
        running_sum[i] = acc;
        prev = v;
    }

    for (int i = 1; i < n; ++i) {
        if (i % step != 0) {
            running_sum[i] = running_sum[i - 1];
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_prime_weighted_reduce(const int *data, int n, int stride, int *prime_flag, long long *running_sum)
{
    if (n <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(prime_flag + i, ones, vl);
        i += (int)vl;
    }

    prime_flag[0] = 0;
    if (n > 1) {
        prime_flag[1] = 0;
    }

    for (int i = 2; i * i < n; ++i) {
        if (!prime_flag[i]) {
            continue;
        }
        int j = i * i;
        ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        while (j < n) {
            size_t cnt = ((size_t)(n - j) + (size_t)i - 1) / (size_t)i;
            size_t vl = __riscv_vsetvl_e32m1(cnt);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(prime_flag + j), stride_bytes, vzero, vl);
            j += (int)(vl * (size_t)i);
        }
    }

    long long acc = 0;
    int prev = data[0];

    for (int i = 0; i < n; i += step) {
        int v = data[i];
        if (prime_flag[i]) {
            acc += (long long)v * (long long)(i + 1);
        } else if (v >= prev) {
            acc += (long long)(v - prev);
        } else {
            acc -= (long long)(prev - v);
        }
        running_sum[i] = acc;
        prev = v;
    }

    if (step > 1) {
        int prev_idx = 0;
        for (int next_idx = step; next_idx < n; next_idx += step) {
            long long fill_value = running_sum[prev_idx];
            int start = prev_idx + 1;
            int len = next_idx - start;
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vint64m1_t vfill = __riscv_vmv_v_x_i64m1((int64_t)fill_value, vl);
                __riscv_vse64_v_i64m1((int64_t *)(running_sum + start + off), vfill, vl);
                off += (int)vl;
            }
            prev_idx = next_idx;
        }

        int tail_start = prev_idx + 1;
        int tail_len = n - tail_start;
        if (tail_len > 0) {
            long long fill_value = running_sum[prev_idx];
            int off = 0;
            while (off < tail_len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(tail_len - off));
                vint64m1_t vfill = __riscv_vmv_v_x_i64m1((int64_t)fill_value, vl);
                __riscv_vse64_v_i64m1((int64_t *)(running_sum + tail_start + off), vfill, vl);
                off += (int)vl;
            }
        }
    }

    return acc;
}
