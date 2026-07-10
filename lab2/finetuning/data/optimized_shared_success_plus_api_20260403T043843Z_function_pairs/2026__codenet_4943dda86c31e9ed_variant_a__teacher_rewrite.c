/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2026
 * Dataset record id: teacher::codenet_4943dda86c31e9ed_variant_a::grounded_direct_v1
 * sample_id: codenet_4943dda86c31e9ed_variant_a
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
long long stride_prime_filter_reduce(int *mask, int *values, int n, int stride) {
    if (mask == 0 || values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = (i >= 2) ? 1 : 0;
    }

    for (int i = 2; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }
        if ((long long)i * i >= n) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            mask[j] = 0;
        }
    }

    for (int i = 2; i < n; ++i) {
        int pos = i * stride;
        if (pos >= n) {
            break;
        }

        int *cell = values + pos;
        int prev = (pos >= stride) ? *(cell - stride) : *cell;

        if (mask[i]) {
            if (*cell < prev) {
                *cell = prev;
            }
        } else if (((*cell) & 1) == 0) {
            *cell = *cell / 2;
        }
    }

    long long sum = 0;
    for (int pos = 0; pos < n; pos += stride) {
        sum += *(values + pos);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_prime_filter_reduce(int *mask, int *values, int n, int stride)
{
    if (mask == 0 || values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (n > 0) {
        mask[0] = 0;
    }
    if (n > 1) {
        mask[1] = 0;
    }
    for (int i = 2; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask + i, ones, vl);
        i += (int)vl;
    }

    for (int i = 2; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }
        if ((long long)i * (long long)i >= (long long)n) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            mask[j] = 0;
        }
    }

    for (int i = 2; i < n; ++i) {
        int pos = i * stride;
        if (pos >= n) {
            break;
        }

        int *cell = values + pos;
        int prev = (pos >= stride) ? *(cell - stride) : *cell;

        if (mask[i]) {
            if (*cell < prev) {
                *cell = prev;
            }
        } else if (((*cell) & 1) == 0) {
            *cell = *cell / 2;
        }
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base = values + k * stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);
        k += (int)vl;
    }

    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t r = __riscv_vredsum_vs_i64m2_i64m1(vsum, z, vlmax);
    long sum = 0;
    __riscv_vse64_v_i64m1(&sum, r, 1);
    return (long long)sum;
}
