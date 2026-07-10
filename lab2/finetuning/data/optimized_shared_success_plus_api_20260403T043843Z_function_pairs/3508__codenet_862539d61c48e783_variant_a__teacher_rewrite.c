/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3508
 * Dataset record id: teacher::codenet_862539d61c48e783_variant_a::grounded_direct_v1
 * sample_id: codenet_862539d61c48e783_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long stride_conditional_bubble_reduce(int *data, int n, int stride, int low, int high)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    for (int pass = 0; pass < n - 1; ++pass) {
        int swapped = 0;
        for (int i = 0; i < n - pass - 1; ++i) {
            int *a = data + i * stride;
            int *b = a + stride;

            if (*a > *b) {
                int tmp = *a;
                *a = *b;
                *b = tmp;
                swapped = 1;
            }

            if (*a < low) {
                *a = low;
            } else if (*a > high) {
                *a = high;
            }
        }

        int *tail = data + (n - pass - 1) * stride;
        if (*tail < low) {
            *tail = low;
        } else if (*tail > high) {
            *tail = high;
        }

        if (!swapped) {
            break;
        }
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if ((i & 1) == 0) {
            acc += v;
        } else {
            acc -= v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_conditional_bubble_reduce(int *data, int n, int stride, int low, int high)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    for (int pass = 0; pass < n - 1; ++pass) {
        int swapped = 0;
        for (int i = 0; i < n - pass - 1; ++i) {
            int *a = data + i * stride;
            int *b = a + stride;

            if (*a > *b) {
                int tmp = *a;
                *a = *b;
                *b = tmp;
                swapped = 1;
            }

            if (*a < low) {
                *a = low;
            } else if (*a > high) {
                *a = high;
            }
        }

        int *tail = data + (n - pass - 1) * stride;
        if (*tail < low) {
            *tail = low;
        } else if (*tail > high) {
            *tail = high;
        }

        if (!swapped) {
            break;
        }
    }

    const size_t max_vl = (size_t)256;
    size_t vl = __riscv_vsetvl_e64m1(max_vl);

    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
    long long buf[256];

    int i = 0;
    while (i + (int)vl <= n) {
        for (size_t lane = 0; lane < vl; ++lane) {
            int idx = i + (int)lane;
            long long v = (long long)data[idx * stride];
            buf[lane] = ((idx & 1) == 0) ? v : -v;
        }

        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)buf, vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
        i += (int)vl;
    }

    long long tail_sum = 0;
    for (; i < n; ++i) {
        long long v = (long long)data[i * stride];
        tail_sum += ((i & 1) == 0) ? v : -v;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vl);
    long long partial[1];
    __riscv_vse64_v_i64m1((int64_t *)partial, vred, 1);
    return partial[0] + tail_sum;
}
