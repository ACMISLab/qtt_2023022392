/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5359
 * Dataset record id: teacher::codenet_d545d35001b5cd63_variant_a::grounded_direct_v1
 * sample_id: codenet_d545d35001b5cd63_variant_a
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
long long best_unique_stride_sum(const unsigned char *arr, const int *values, int n, int stride)
{
    int last_seen[256];
    int i, j;
    int start = 0;
    int best_len = 0;
    int has_best = 0;
    long long current_sum = 0;
    long long best_sum = 0;

    if (arr == 0 || values == 0 || n <= 0 || stride <= 0)
        return 0;

    for (i = 0; i < 256; ++i)
        last_seen[i] = -1;

    for (i = 0; i < n; ++i)
    {
        int pos = i * stride;
        unsigned char key = arr[pos];
        int prev = last_seen[key];

        if (prev >= start)
        {
            for (j = start; j <= prev; ++j)
                current_sum -= (long long)values[j * stride];
            start = prev + 1;
        }

        current_sum += (long long)values[pos];
        last_seen[key] = i;

        {
            int len = i - start + 1;
            if (!has_best || len > best_len || (len == best_len && current_sum > best_sum))
            {
                best_len = len;
                best_sum = current_sum;
                has_best = 1;
            }
        }
    }

    return has_best ? best_sum : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long best_unique_stride_sum(const unsigned char *arr, const int *values, int n, int stride)
{
    int last_seen[256];
    int i;
    int start = 0;
    int best_len = 0;
    int has_best = 0;
    long long current_sum = 0;
    long long best_sum = 0;

    if (arr == 0 || values == 0 || n <= 0 || stride <= 0)
        return 0;

    int64_t history_values[n];

    for (i = 0; i < 256; ++i)
        last_seen[i] = -1;

    for (i = 0; i < n; ++i)
    {
        int pos = i * stride;
        unsigned char key = arr[pos];
        int prev = last_seen[key];
        int64_t vcur = (int64_t)values[pos];

        history_values[i] = vcur;

        if (prev >= start)
        {
            int remaining = prev - start + 1;
            const int64_t *base = history_values + start;
            ptrdiff_t byte_stride = (ptrdiff_t)sizeof(int64_t);
            int64_t removed = 0;
            int64_t lane0[1];
            vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);

            while (remaining > 0)
            {
                size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                vint64m1_t vec = __riscv_vlse64_v_i64m1(base, byte_stride, vl);
                vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vec, zero, vl);
                __riscv_vse64_v_i64m1(lane0, red, 1);
                removed += lane0[0];
                base += (int)vl;
                remaining -= (int)vl;
            }

            current_sum -= (long long)removed;
            start = prev + 1;
        }

        current_sum += (long long)vcur;
        last_seen[key] = i;

        {
            int len = i - start + 1;
            if (!has_best || len > best_len || (len == best_len && current_sum > best_sum))
            {
                best_len = len;
                best_sum = current_sum;
                has_best = 1;
            }
        }
    }

    return has_best ? best_sum : 0;
}
