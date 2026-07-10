/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5832
 * Dataset record id: teacher::codenet_f497c2a28ba33436_variant_a::grounded_direct_v1
 * sample_id: codenet_f497c2a28ba33436_variant_a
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
long long gap_limited_adjust_and_reduce(int *array, int len, int limit)
{
    int gap, i;
    long long sum = 0;

    if (array == 0 || len <= 0 || limit < 0) {
        return 0;
    }

    for (gap = len / 2; gap > 0; gap /= 2) {
        for (i = gap; i < len; ++i) {
            int base = *(array + i - gap);
            int value = *(array + i);
            int diff = value - base;

            if (diff > limit) {
                *(array + i) = base + limit;
            } else if (diff < -limit) {
                *(array + i) = base - limit;
            }
        }
    }

    for (i = 0; i < len; i += 2) {
        sum += *(array + i);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long gap_limited_adjust_and_reduce(int *array, int len, int limit)
{
    int gap, i;
    long long sum = 0;

    if (array == 0 || len <= 0 || limit < 0) {
        return 0;
    }

    for (gap = len / 2; gap > 0; gap /= 2) {
        for (i = gap; i < len; ++i) {
            int base = *(array + i - gap);
            int value = *(array + i);
            int diff = value - base;

            if (diff > limit) {
                *(array + i) = base + limit;
            } else if (diff < -limit) {
                *(array + i) = base - limit;
            }
        }
    }

    {
        size_t n_even = (size_t)((len + 1) / 2);
        size_t vl_max = __riscv_vsetvl_e32m1(n_even);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2((int64_t)0, vl_max);

        ptrdiff_t stride_bytes =
            (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);

        size_t idx = 0;
        while (idx < n_even) {
            size_t vl = n_even - idx;
            if (vl > vl_max) {
                vl = vl_max;
            }
            vl = __riscv_vsetvl_e32m1(vl);

            const int32_t *base =
                (const int32_t *)array + (ptrdiff_t)(idx * 2u);
            vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);

            idx += vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vl_max);
        int64_t tmp = 0;
        __riscv_vse64_v_i64m1(&tmp, vred, 1);
        sum = (long long)tmp;
    }

    return sum;
}
