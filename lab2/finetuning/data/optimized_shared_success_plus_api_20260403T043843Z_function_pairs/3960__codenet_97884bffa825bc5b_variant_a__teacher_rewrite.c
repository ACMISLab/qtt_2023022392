/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3960
 * Dataset record id: teacher::codenet_97884bffa825bc5b_variant_a::grounded_direct_v1
 * sample_id: codenet_97884bffa825bc5b_variant_a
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
int build_stride_bucket_prefix(const int *values, int n, int stride, int bucket_count, int min_gain, int *bucket_owner, int *selected, int *prefix_sum) {
    if (!values || !bucket_owner || !selected || !prefix_sum || n <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bucket_count; ++b) {
        bucket_owner[b] = -1;
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        int v = values[i * stride];
        int bucket = v % bucket_count;
        if (bucket < 0) {
            bucket += bucket_count;
        }

        selected[i] = 0;
        int prev = bucket_owner[bucket];

        if (prev < 0) {
            bucket_owner[bucket] = i;
            selected[i] = 1;
            running += v;
        } else {
            int prev_v = values[prev * stride];
            if (v - prev_v >= min_gain) {
                selected[prev] = 0;
                selected[i] = 1;
                bucket_owner[bucket] = i;
                running += (v - prev_v);
            }
        }

        prefix_sum[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_bucket_prefix(const int *values, int n, int stride, int bucket_count, int min_gain, int *bucket_owner, int *selected, int *prefix_sum)
{
    if (!values || !bucket_owner || !selected || !prefix_sum || n <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    int b = 0;
    while (b < bucket_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_count - b));
        vint32m1_t minus1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(bucket_owner + b, minus1, vl);
        b += (int)vl;
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        int v = values[(ptrdiff_t)i * stride];
        int bucket = v % bucket_count;
        if (bucket < 0) {
            bucket += bucket_count;
        }

        selected[i] = 0;
        int prev = bucket_owner[bucket];

        if (prev < 0) {
            bucket_owner[bucket] = i;
            selected[i] = 1;
            running += v;
        } else {
            int prev_v = values[(ptrdiff_t)prev * stride];
            if (v - prev_v >= min_gain) {
                selected[prev] = 0;
                selected[i] = 1;
                bucket_owner[bucket] = i;
                running += (v - prev_v);
            }
        }

        prefix_sum[i] = running;
    }

    return running;
}
