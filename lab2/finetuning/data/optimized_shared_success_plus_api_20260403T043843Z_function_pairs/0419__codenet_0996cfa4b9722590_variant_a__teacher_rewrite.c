/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0419
 * Dataset record id: teacher::codenet_0996cfa4b9722590_variant_a::grounded_direct_v1
 * sample_id: codenet_0996cfa4b9722590_variant_a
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
int prime_stride_accumulate(int n, const int *arr, int stride, unsigned char *is_candidate) {
    if (n < 2 || arr == 0 || is_candidate == 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        is_candidate[i] = 1;
    }
    is_candidate[0] = 0;
    is_candidate[1] = 0;

    for (int p = 2; p * p <= n; ++p) {
        if (is_candidate[p]) {
            for (int j = p * p; j <= n; j += p) {
                is_candidate[j] = 0;
            }
        }
    }

    int total = 0;
    int carry = 0;
    for (int i = 2; i <= n; ++i) {
        int v = arr[i * stride];
        if (is_candidate[i]) {
            carry += v;
            total += (carry & 1) ? (v + i) : (v - i);
        } else if ((i & 1) == 0) {
            total -= v;
        }
    }

    return total + carry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_accumulate(int n, const int *arr, int stride, unsigned char *is_candidate)
{
    if (n < 2 || arr == 0 || is_candidate == 0 || stride <= 0) {
        return 0;
    }

    int len = n + 1;
    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vuint8mf4_t ones = __riscv_vmv_v_x_u8mf4(1, vl);
        __riscv_vse8_v_u8mf4((uint8_t *)(is_candidate + i), ones, vl);
        i += (int)vl;
    }
    is_candidate[0] = 0;
    is_candidate[1] = 0;

    for (int p = 2; (long long)p * (long long)p <= (long long)n; ++p) {
        if (is_candidate[p]) {
            int start = p * p;
            int remaining = (n - start) / p + 1;
            ptrdiff_t bstride = (ptrdiff_t)p;
            int j = start;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vuint8mf4_t zeros = __riscv_vmv_v_x_u8mf4(0, vl);
                __riscv_vsse8_v_u8mf4((uint8_t *)(is_candidate + j), bstride, zeros, vl);
                j += (int)vl * p;
                remaining -= (int)vl;
            }
        }
    }

    int total = 0;
    int carry = 0;
    const int *pa = arr + (ptrdiff_t)2 * (ptrdiff_t)stride;
    for (int idx = 2; idx <= n; ++idx) {
        int v = *pa;
        if (is_candidate[idx]) {
            carry += v;
            if (carry & 1) {
                total += v + idx;
            } else {
                total += v - idx;
            }
        } else if ((idx & 1) == 0) {
            total -= v;
        }
        pa += stride;
    }

    return total + carry;
}
