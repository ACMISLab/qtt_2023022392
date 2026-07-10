/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4558
 * Dataset record id: teacher::codenet_b00ffce7a804ab43_variant_a::grounded_direct_v1
 * sample_id: codenet_b00ffce7a804ab43_variant_a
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
int count_strided_subset_sum(const int *arr, int logical_n, int stride, int pick, int target,
                             int *best_sum_by_depth, int best_len,
                             int *idx_stack, int *sum_stack, int *depth_stack, int stack_cap) {
    int d = 0;
    int exact_count = 0;
    int top = 0;

    if (!arr || !idx_stack || !sum_stack || !depth_stack) return 0;
    if (logical_n < 0 || stride <= 0 || pick < 0 || stack_cap <= 0) return 0;
    if (best_len > 0 && !best_sum_by_depth) return 0;

    while (d < best_len) {
        best_sum_by_depth[d] = -2147483647 - 1;
        d++;
    }
    if (best_len > 0) best_sum_by_depth[0] = 0;

    idx_stack[0] = 0;
    sum_stack[0] = 0;
    depth_stack[0] = 0;
    top = 1;

    while (top > 0) {
        int idx;
        int sum;
        int depth;

        top--;
        idx = idx_stack[top];
        sum = sum_stack[top];
        depth = depth_stack[top];

        if (depth < best_len && sum <= target && sum > best_sum_by_depth[depth]) {
            best_sum_by_depth[depth] = sum;
        }

        if (depth == pick) {
            if (sum == target) {
                exact_count++;
            }
            continue;
        }

        if (idx >= logical_n) {
            continue;
        }

        if (top < stack_cap) {
            idx_stack[top] = idx + 1;
            sum_stack[top] = sum;
            depth_stack[top] = depth;
            top++;
        }

        {
            int pos = idx * stride;
            int value = arr[pos];
            int next_sum = sum + value;

            if (top < stack_cap && (next_sum <= target || value < 0)) {
                idx_stack[top] = idx + 1;
                sum_stack[top] = next_sum;
                depth_stack[top] = depth + 1;
                top++;
            }
        }
    }

    return exact_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_subset_sum(const int *arr, int logical_n, int stride, int pick, int target, int *best_sum_by_depth, int best_len, int *idx_stack, int *sum_stack, int *depth_stack, int stack_cap)
{
    int exact_count = 0;
    int top = 0;

    if (!arr || !idx_stack || !sum_stack || !depth_stack) return 0;
    if (logical_n < 0 || stride <= 0 || pick < 0 || stack_cap <= 0) return 0;
    if (best_len > 0 && !best_sum_by_depth) return 0;

    if (best_len > 0) {
        int d = 0;
        while (d < best_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(best_len - d));
            vint32m1_t vmin = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
            __riscv_vse32_v_i32m1(best_sum_by_depth + d, vmin, vl);
            d += (int)vl;
        }
        best_sum_by_depth[0] = 0;
    }

    idx_stack[0] = 0;
    sum_stack[0] = 0;
    depth_stack[0] = 0;
    top = 1;

    while (top > 0) {
        top--;
        int idx = idx_stack[top];
        int sum = sum_stack[top];
        int depth = depth_stack[top];

        if (depth < best_len && sum <= target && sum > best_sum_by_depth[depth]) {
            best_sum_by_depth[depth] = sum;
        }

        if (depth == pick) {
            if (sum == target) {
                exact_count++;
            }
            continue;
        }

        if (idx >= logical_n) {
            continue;
        }

        if (top < stack_cap) {
            idx_stack[top] = idx + 1;
            sum_stack[top] = sum;
            depth_stack[top] = depth;
            top++;
        }

        int pos = idx * stride;
        int value = arr[pos];
        int next_sum = sum + value;

        if (top < stack_cap && (next_sum <= target || value < 0)) {
            idx_stack[top] = idx + 1;
            sum_stack[top] = next_sum;
            depth_stack[top] = depth + 1;
            top++;
        }
    }

    return exact_count;
}
