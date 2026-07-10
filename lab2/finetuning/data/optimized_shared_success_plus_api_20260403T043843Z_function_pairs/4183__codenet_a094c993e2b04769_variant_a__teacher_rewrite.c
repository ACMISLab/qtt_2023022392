/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4183
 * Dataset record id: teacher::codenet_a094c993e2b04769_variant_a::grounded_direct_v1
 * sample_id: codenet_a094c993e2b04769_variant_a
 * split: train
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
int grouped_stride_reduce(int n, int *parent, const int *input, int input_len, int stride, int threshold, long long *accum) {
    int i;
    int triggered = 0;

    if (n <= 0 || input_len <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        accum[i] = 0;
    }

    for (i = 0; i < n; ++i) {
        int cur = i;
        int steps = 0;

        while (cur >= 0 && cur < n && parent[cur] != cur && steps < n) {
            cur = parent[cur];
            ++steps;
        }
        if (cur < 0 || cur >= n) {
            continue;
        }

        {
            int root = cur;
            cur = i;
            while (cur >= 0 && cur < n && parent[cur] != root) {
                int next = parent[cur];
                parent[cur] = root;
                cur = next;
            }

            {
                int idx = (i * stride) % input_len;
                int v = input[idx];
                if (v >= threshold) {
                    accum[root] += (long long)v;
                    ++triggered;
                } else {
                    accum[root] -= (long long)(threshold - v);
                }
            }
        }
    }

    return triggered;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grouped_stride_reduce(int n, int *parent, const int *input, int input_len, int stride, int threshold, long long *accum)
{
    int i;
    int triggered = 0;

    if (n <= 0 || input_len <= 0 || stride <= 0) {
        return 0;
    }

    int64_t *acc64 = (int64_t *)accum;

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1(acc64 + i, vzero, vl);
        i += (int)vl;
    }

    for (i = 0; i < n; ++i) {
        int cur = i;
        int steps = 0;

        while (cur >= 0 && cur < n && parent[cur] != cur && steps < n) {
            cur = parent[cur];
            ++steps;
        }
        if (cur < 0 || cur >= n) {
            continue;
        }

        {
            int root = cur;
            cur = i;
            while (cur >= 0 && cur < n && parent[cur] != root) {
                int next = parent[cur];
                parent[cur] = root;
                cur = next;
            }

            {
                int idx = (i * stride) % input_len;
                int v = input[idx];
                if (v >= threshold) {
                    acc64[root] += (int64_t)v;
                    ++triggered;
                } else {
                    acc64[root] -= (int64_t)(threshold - v);
                }
            }
        }
    }

    return triggered;
}
