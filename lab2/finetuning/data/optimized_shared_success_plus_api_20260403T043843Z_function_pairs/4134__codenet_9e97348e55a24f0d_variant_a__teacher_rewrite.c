/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4134
 * Dataset record id: teacher::codenet_9e97348e55a24f0d_variant_a::grounded_direct_v1
 * sample_id: codenet_9e97348e55a24f0d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long build_strided_subtree_score(
    int n,
    const int *parent,
    const int *input,
    int stride,
    int threshold,
    int *remain_count,
    long long *subtree_sum,
    int *work_queue
) {
    if (n <= 0 || parent == 0 || input == 0 || remain_count == 0 || subtree_sum == 0 || work_queue == 0) {
        return 0LL;
    }

    int step = (stride > 0) ? stride : 1;

    for (int i = 0; i < n; ++i) {
        remain_count[i] = 0;
        subtree_sum[i] = (long long)input[i * step];
    }

    for (int i = 0; i < n; ++i) {
        int p = parent[i];
        if (p >= 0 && p < n && p != i) {
            remain_count[p] += 1;
        }
    }

    int head = 0;
    int tail = 0;
    for (int i = 0; i < n; ++i) {
        if (remain_count[i] == 0) {
            work_queue[tail++] = i;
        }
    }

    long long propagated = 0LL;
    while (head < tail) {
        int node = work_queue[head++];
        int p = parent[node];

        if (p < 0 || p >= n || p == node) {
            continue;
        }

        long long v = subtree_sum[node];
        if (v > (long long)threshold) {
            subtree_sum[p] += v;
            propagated += v;
        } else if (v > 0LL) {
            long long half = v >> 1;
            subtree_sum[p] += half;
            propagated += half;
        }

        remain_count[p] -= 1;
        if (remain_count[p] == 0) {
            work_queue[tail++] = p;
        }
    }

    long long root_total = 0LL;
    int i = 0;
    while (i < n) {
        int p = parent[i];
        if (p == i || p < 0 || p >= n) {
            root_total += subtree_sum[i];
        }
        i += 1;
    }

    return root_total + propagated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_strided_subtree_score(int n, const int *parent, const int *input, int stride, int threshold, int *remain_count, long long *subtree_sum, int *work_queue)
{
    if (n <= 0 || parent == 0 || input == 0 || remain_count == 0 || subtree_sum == 0 || work_queue == 0) {
        return 0LL;
    }

    int step = (stride > 0) ? stride : 1;

    int i = 0;
    while (i < n) {
        int chunk = n - i;
        if (chunk > 1024) {
            chunk = 1024;
        }
        size_t vl = __riscv_vsetvl_e64m1((size_t)chunk);
        int64_t tmp64[1024];

        for (size_t j = 0; j < vl; ++j) {
            int idx = i + (int)j;
            remain_count[idx] = 0;
            tmp64[j] = (int64_t)input[idx * step];
        }

        vint64m1_t vin = __riscv_vle64_v_i64m1(tmp64, vl);
        __riscv_vse64_v_i64m1((int64_t *)(subtree_sum + i), vin, vl);
        i += (int)vl;
    }

    for (int k = 0; k < n; ++k) {
        int p = parent[k];
        if (p >= 0 && p < n && p != k) {
            remain_count[p] += 1;
        }
    }

    int head = 0;
    int tail = 0;
    for (int k = 0; k < n; ++k) {
        if (remain_count[k] == 0) {
            work_queue[tail++] = k;
        }
    }

    long long propagated = 0LL;
    while (head < tail) {
        int node = work_queue[head++];
        int p = parent[node];

        if (p < 0 || p >= n || p == node) {
            continue;
        }

        long long v = subtree_sum[node];
        if (v > (long long)threshold) {
            subtree_sum[p] += v;
            propagated += v;
        } else if (v > 0LL) {
            long long half = v >> 1;
            subtree_sum[p] += half;
            propagated += half;
        }

        remain_count[p] -= 1;
        if (remain_count[p] == 0) {
            work_queue[tail++] = p;
        }
    }

    long long root_total = 0LL;
    i = 0;
    while (i < n) {
        int chunk = n - i;
        if (chunk > 1024) {
            chunk = 1024;
        }
        size_t vl = __riscv_vsetvl_e64m1((size_t)chunk);
        int64_t roots64[1024];

        for (size_t j = 0; j < vl; ++j) {
            int idx = i + (int)j;
            int p = parent[idx];
            if (p == idx || p < 0 || p >= n) {
                roots64[j] = (int64_t)subtree_sum[idx];
            } else {
                roots64[j] = 0;
            }
        }

        vint64m1_t vroot = __riscv_vle64_v_i64m1(roots64, vl);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vroot, vacc, vl);

        int64_t red_out = 0;
        __riscv_vse64_v_i64m1(&red_out, vred, 1);
        root_total += (long long)red_out;

        i += (int)vl;
    }

    return root_total + propagated;
}
