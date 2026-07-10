/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0476
 * Dataset record id: teacher::codenet_0d8b20518885c8bf_variant_a::grounded_direct_v1
 * sample_id: codenet_0d8b20518885c8bf_variant_a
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
int count_strided_k_sum(const int *arr, int n, int k, int target, int stride) {
    if (arr == 0 || n <= 0 || k <= 0 || k > n || k > 64 || stride <= 0) {
        return 0;
    }

    int chosen_idx[64];
    int next_idx[64];
    for (int d = 0; d < k; ++d) {
        chosen_idx[d] = 0;
        next_idx[d] = 0;
    }

    int depth = 0;
    int sum = 0;
    int count = 0;
    next_idx[0] = 0;

    while (depth >= 0) {
        if (depth == k) {
            if (sum == target) {
                count++;
            }
            depth--;
            if (depth >= 0) {
                sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        int i = next_idx[depth];
        if (i >= n) {
            next_idx[depth] = 0;
            depth--;
            if (depth >= 0) {
                sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        next_idx[depth] = i + 1;
        if (sum + arr[i] <= target) {
            chosen_idx[depth] = i;
            sum += arr[i];
            depth++;
            if (depth < k) {
                next_idx[depth] = i + stride;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *arr, int n, int k, int target, int stride)
{
    if (arr == 0 || n <= 0 || k <= 0 || k > n || k > 64 || stride <= 0) {
        return 0;
    }

    int chosen_idx[64];
    int next_idx[64];
    for (int d = 0; d < k; ++d) {
        chosen_idx[d] = 0;
        next_idx[d] = 0;
    }

    int depth = 0;
    int sum = 0;
    int count = 0;
    next_idx[0] = 0;

    while (depth >= 0) {
        if (depth == k) {
            if (sum == target) {
                count++;
            }
            depth--;
            if (depth >= 0) {
                sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        int i = next_idx[depth];
        if (i >= n) {
            next_idx[depth] = 0;
            depth--;
            if (depth >= 0) {
                sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        int chosen = -1;
        int chosen_value = 0;
        int cursor = i;

        while (cursor < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - cursor));
            vint32m1_t v_vals = __riscv_vle32_v_i32m1((const int32_t *)(arr + cursor), vl);
            vint32m1_t v_sums = __riscv_vadd_vx_i32m1(v_vals, sum, vl);
            vbool32_t ok = __riscv_vmsle_vx_i32m1_b32(v_sums, target, vl);
            long first = __riscv_vfirst_m_b32(ok, vl);
            if (first >= 0) {
                chosen = cursor + (int)first;
                chosen_value = arr[chosen];
                break;
            }
            cursor += (int)vl;
        }

        if (chosen < 0) {
            next_idx[depth] = 0;
            depth--;
            if (depth >= 0) {
                sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        next_idx[depth] = chosen + 1;
        chosen_idx[depth] = chosen;
        sum += chosen_value;
        depth++;
        if (depth < k) {
            next_idx[depth] = chosen + stride;
        }
    }

    return count;
}
