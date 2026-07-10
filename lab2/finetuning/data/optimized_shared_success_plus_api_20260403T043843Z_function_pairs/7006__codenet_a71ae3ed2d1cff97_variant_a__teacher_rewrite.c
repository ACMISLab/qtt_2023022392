/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7006
 * Dataset record id: teacher::codenet_a71ae3ed2d1cff97_variant_a::grounded_direct_v1
 * sample_id: codenet_a71ae3ed2d1cff97_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long enforce_stride_monotone(int *arr, int *temp, int n, int stride, int limit) {
    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    long long penalty = 0;

    for (int i = 0; i < n; ++i) {
        int candidate = arr[i];
        int ref_idx = i - stride;

        if (ref_idx >= 0) {
            int ref = temp[ref_idx];
            int diff = candidate - ref;

            if (diff > limit) {
                candidate = ref + limit;
                penalty += (long long)(diff - limit);
            } else if (diff < -limit) {
                candidate = ref - limit;
                penalty += (long long)(-limit - diff);
            }
        }

        if (i > 0 && candidate < temp[i - 1]) {
            penalty += (long long)(temp[i - 1] - candidate);
            candidate = (candidate + temp[i - 1]) / 2;
        }

        temp[i] = candidate;
    }

    for (int i = 0; i < n; ++i) {
        arr[i] = temp[i];
    }

    return penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long enforce_stride_monotone(int *arr, int *temp, int n, int stride, int limit)
{
    if (n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    long long penalty = 0;

    for (int i = 0; i < n; ++i) {
        int candidate = arr[i];
        int ref_idx = i - stride;

        if (ref_idx >= 0) {
            int ref = temp[ref_idx];
            int diff = candidate - ref;

            if (diff > limit) {
                candidate = ref + limit;
                penalty += (long long)(diff - limit);
            } else if (diff < -limit) {
                candidate = ref - limit;
                penalty += (long long)(-limit - diff);
            }
        }

        if (i > 0 && candidate < temp[i - 1]) {
            penalty += (long long)(temp[i - 1] - candidate);
            candidate = (candidate + temp[i - 1]) / 2;
        }

        temp[i] = candidate;
    }

    const int32_t *t32 = (const int32_t *)temp;
    int32_t *a32 = (int32_t *)arr;
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(t32 + i, vl);
        __riscv_vse32_v_i32m1(a32 + i, v, vl);
        i += (int)vl;
    }

    return penalty;
}
