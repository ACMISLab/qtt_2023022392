/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3107
 * Dataset record id: teacher::codenet_751560c26d69bbd5_variant_a::grounded_direct_v1
 * sample_id: codenet_751560c26d69bbd5_variant_a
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
int condense_stride_chain(const int *x, int n, int *cost, int *split)
{
    if (x == 0 || cost == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int *cost_row = cost + i * n;
        int *split_row = split ? (split + i * n) : 0;
        for (int j = 0; j < n; ++j) {
            cost_row[j] = (i == j) ? 0 : 0x3f3f3f3f;
            if (split_row) {
                split_row[j] = -1;
            }
        }
        if (split_row) {
            split_row[i] = i;
        }
    }

    for (int cl = 1; cl < n; ++cl) {
        for (int start = 0; start + cl < n; ++start) {
            int end = start + cl;
            int edge = x[end] - x[start];
            if (edge < 0) {
                edge = -edge;
            }

            int best = 0x3f3f3f3f;
            int best_k = start;

            for (int k = start; k < end; ++k) {
                int left = cost[start * n + k];
                int right = cost[(k + 1) * n + end];

                int local = x[k + 1] - x[k];
                if (local < 0) {
                    local = -local;
                }

                int cand = left + right + edge + local;
                if (((k - start) & 1) == 0) {
                    cand += 1;
                } else {
                    cand += 3;
                }

                if (x[k] > x[end]) {
                    cand += (x[k] - x[end]) / (cl + 1);
                }

                if (cand < best) {
                    best = cand;
                    best_k = k;
                }
            }

            cost[start * n + end] = best;
            if (split) {
                split[start * n + end] = best_k;
            }
        }
    }

    int stride_acc = 0;
    for (int i = 0; i < n; i += 2) {
        int v = cost[i * n + (n - 1)];
        if (v < 0x3f3f3f3f) {
            stride_acc += (v & 15);
        }
    }

    return cost[n - 1] + stride_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int condense_stride_chain(const int *x, int n, int *cost, int *split)
{
    if (x == 0 || cost == 0 || n <= 0) {
        return 0;
    }

    {
        const int inf = 0x3f3f3f3f;
        for (int i = 0; i < n; ++i) {
            int *cost_row = cost + i * n;
            int *split_row = split ? (split + i * n) : 0;

            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
                __riscv_vse32_v_i32m1((int32_t *)(cost_row + j), vinf, vl);

                if (split_row) {
                    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(split_row + j), vneg1, vl);
                }

                j += (int)vl;
            }

            cost_row[i] = 0;
            if (split_row) {
                split_row[i] = i;
            }
        }
    }

    for (int cl = 1; cl < n; ++cl) {
        for (int start = 0; start + cl < n; ++start) {
            int end = start + cl;
            int edge = x[end] - x[start];
            if (edge < 0) {
                edge = -edge;
            }

            int best = 0x3f3f3f3f;
            int best_k = start;

            for (int k = start; k < end; ++k) {
                int left = cost[start * n + k];
                int right = cost[(k + 1) * n + end];

                int local = x[k + 1] - x[k];
                if (local < 0) {
                    local = -local;
                }

                int cand = left + right + edge + local;
                if (((k - start) & 1) == 0) {
                    cand += 1;
                } else {
                    cand += 3;
                }

                if (x[k] > x[end]) {
                    cand += (x[k] - x[end]) / (cl + 1);
                }

                if (cand < best) {
                    best = cand;
                    best_k = k;
                }
            }

            cost[start * n + end] = best;
            if (split) {
                split[start * n + end] = best_k;
            }
        }
    }

    int stride_acc = 0;
    for (int i = 0; i < n; i += 2) {
        int v = cost[i * n + (n - 1)];
        if (v < 0x3f3f3f3f) {
            stride_acc += (v & 15);
        }
    }

    return cost[n - 1] + stride_acc;
}
