/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0397
 * Dataset record id: teacher::codenet_080f6a3779ca3162_variant_a::grounded_direct_v1
 * sample_id: codenet_080f6a3779ca3162_variant_a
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
int count_k_term_sum_paths(const int *values, int n, int k, int target, int *workspace, int workspace_len) {
    if (values == 0 || workspace == 0 || n <= 0 || k <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int required = (k + 1) * width;
    if (workspace_len < required) {
        return 0;
    }

    for (int i = 0; i < required; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int idx = 0; idx < n; ++idx) {
        int v = values[idx];
        if (v <= 0 || v > target) {
            continue;
        }

        for (int used = k - 1; used >= 0; --used) {
            int from_base = used * width;
            int to_base = (used + 1) * width;
            int max_sum = target - v;

            for (int s = 0; s <= max_sum; ++s) {
                int ways = workspace[from_base + s];
                if (ways != 0) {
                    workspace[to_base + s + v] += ways;
                }
            }
        }
    }

    return workspace[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_k_term_sum_paths(const int *values, int n, int k, int target, int *workspace, int workspace_len)
{
    if (values == 0 || workspace == 0 || n <= 0 || k <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int required = (k + 1) * width;
    if (workspace_len < required) {
        return 0;
    }

    for (int i = 0; i < required; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(required - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vzero, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int idx = 0; idx < n; ++idx) {
        int v = values[idx];
        if (v <= 0 || v > target) {
            continue;
        }

        int max_sum = target - v;
        for (int used = k - 1; used >= 0; --used) {
            int from_base = used * width;
            int to_base = (used + 1) * width;
            const int *from = workspace + from_base;
            int *to = workspace + to_base + v;

            for (int s = 0; s <= max_sum; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(max_sum - s + 1));
                vint32m1_t vways = __riscv_vle32_v_i32m1(from + s, vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(to + s, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vways, vl);
                __riscv_vse32_v_i32m1(to + s, vsum, vl);
                s += (int)vl;
            }
        }
    }

    return workspace[k * width + target];
}
