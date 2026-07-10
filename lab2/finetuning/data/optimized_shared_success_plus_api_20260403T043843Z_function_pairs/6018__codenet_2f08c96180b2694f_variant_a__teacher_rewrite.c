/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6018
 * Dataset record id: teacher::codenet_2f08c96180b2694f_variant_a::whitelist_strict_v1
 * sample_id: codenet_2f08c96180b2694f_variant_a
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
long long stride_bucket_reduce(const int *data, int n, int stride,
                               const int *split, int split_count,
                               long long *bucket_sum, int *bucket_count)
{
    int i = 0;
    long long total = 0;

    if (!data || !split || !bucket_sum || !bucket_count || n <= 0 || stride <= 0 || split_count < 0) {
        return 0;
    }

    while (i < n) {
        int v = data[i * stride];
        int b = 0;

        while (b < split_count && v > split[b]) {
            b++;
        }

        bucket_sum[b] += (long long)v;
        bucket_count[b] += 1;

        if ((bucket_count[b] & 3) == 0) {
            bucket_sum[b] -= bucket_sum[b] / 16;
        }

        total += (long long)v;
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_bucket_reduce(const int *data, int n, int stride,
                               const int *split, int split_count,
                               long long *bucket_sum, int *bucket_count)
{
    if (!data || !split || !bucket_sum || !bucket_count || n <= 0 || stride <= 0 || split_count < 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        int b = 0;
        while (b < split_count && v > split[b]) {
            ++b;
        }

        bucket_sum[b] += (long long)v;
        int c = bucket_count[b] + 1;
        bucket_count[b] = c;
        if ((c & 3) == 0) {
            bucket_sum[b] -= bucket_sum[b] / 16;
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *base = (const int32_t *)data;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(vred);
}
