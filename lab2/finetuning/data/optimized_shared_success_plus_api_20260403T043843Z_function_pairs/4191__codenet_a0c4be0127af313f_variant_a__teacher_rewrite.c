/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4191
 * Dataset record id: teacher::codenet_a0c4be0127af313f_variant_a::grounded_direct_v1
 * sample_id: codenet_a0c4be0127af313f_variant_a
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
int optimize_strided_partition(const int *src, int n, int parts, int stride,
                               const int *len_penalty, int *cost_table, int *split_table)
{
    if (src == 0 || cost_table == 0 || split_table == 0 || n <= 0 || parts <= 0 || stride <= 0) {
        return -1;
    }

    if (parts > n) {
        parts = n;
    }

    const int width = n + 1;
    const int inf = 0x3f3f3f3f;

    for (int p = 0; p <= parts; ++p) {
        for (int i = 0; i <= n; ++i) {
            cost_table[p * width + i] = inf;
            split_table[p * width + i] = -1;
        }
    }
    cost_table[0] = 0;

    for (int p = 1; p <= parts; ++p) {
        cost_table[p * width] = 0;
        for (int i = 1; i <= n; ++i) {
            int best_cost = inf;
            int best_cut = -1;

            for (int j = p - 1; j < i; ++j) {
                int prev = cost_table[(p - 1) * width + j];
                if (prev >= inf) {
                    continue;
                }

                int stride_sum = 0;
                for (int t = j; t < i; t += stride) {
                    stride_sum += src[t];
                }

                int span = i - j;
                int edge_delta = src[i - 1] - src[j];
                if (edge_delta < 0) {
                    edge_delta = -edge_delta;
                }

                int penalty = len_penalty ? len_penalty[span] : 0;
                int candidate = prev + stride_sum + edge_delta + penalty;

                if ((span & 1) == 0) {
                    candidate -= src[j] / 2;
                } else if (src[i - 1] > src[j]) {
                    candidate += (src[i - 1] - src[j]) / 3;
                }

                if (candidate < best_cost) {
                    best_cost = candidate;
                    best_cut = j;
                }
            }

            cost_table[p * width + i] = best_cost;
            split_table[p * width + i] = best_cut;
        }
    }

    return cost_table[parts * width + n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int optimize_strided_partition(const int *src, int n, int parts, int stride, const int *len_penalty, int *cost_table, int *split_table)
{
    if (src == 0 || cost_table == 0 || split_table == 0 || n <= 0 || parts <= 0 || stride <= 0) {
        return -1;
    }

    if (parts > n) {
        parts = n;
    }

    const int width = n + 1;
    const int inf = 0x3f3f3f3f;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int p = 0; p <= parts; ++p) {
        int base = p * width;
        for (int i = 0; i <= n; ++i) {
            cost_table[base + i] = inf;
            split_table[base + i] = -1;
        }
    }
    cost_table[0] = 0;

    for (int p = 1; p <= parts; ++p) {
        int cur_base = p * width;
        int prev_base = (p - 1) * width;
        cost_table[cur_base] = 0;

        for (int i = 1; i <= n; ++i) {
            int best_cost = inf;
            int best_cut = -1;

            for (int j = p - 1; j < i; ++j) {
                int prev = cost_table[prev_base + j];
                if (prev >= inf) {
                    continue;
                }

                int count = (i - 1 - j) / stride + 1;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (int consumed = 0; consumed < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - consumed));
                    const int32_t *base_ptr = (const int32_t *)(src + j + consumed * stride);
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vs, vl);
                    consumed += (int)vl;
                }

                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vlmax);
                int32_t stride_sum_tmp[1];
                __riscv_vse32_v_i32m1(stride_sum_tmp, reduced, 1);
                int stride_sum = (int)stride_sum_tmp[0];

                int span = i - j;
                int edge_delta = src[i - 1] - src[j];
                if (edge_delta < 0) {
                    edge_delta = -edge_delta;
                }

                int penalty = len_penalty ? len_penalty[span] : 0;
                int candidate = prev + stride_sum + edge_delta + penalty;

                if ((span & 1) == 0) {
                    candidate -= src[j] / 2;
                } else if (src[i - 1] > src[j]) {
                    candidate += (src[i - 1] - src[j]) / 3;
                }

                if (candidate < best_cost) {
                    best_cost = candidate;
                    best_cut = j;
                }
            }

            cost_table[cur_base + i] = best_cost;
            split_table[cur_base + i] = best_cut;
        }
    }

    return cost_table[parts * width + n];
}
