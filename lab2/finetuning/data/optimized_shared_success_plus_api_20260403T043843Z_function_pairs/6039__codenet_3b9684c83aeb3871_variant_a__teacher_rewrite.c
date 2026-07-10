/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6039
 * Dataset record id: teacher::codenet_3b9684c83aeb3871_variant_a::whitelist_strict_v1
 * sample_id: codenet_3b9684c83aeb3871_variant_a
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
int count_increasing_sum_configs(int n, int target, int min_value, int max_value, int *workspace, int workspace_len) {
    if (!workspace || n < 1 || target < 0 || min_value > max_value) return 0;

    int width = target + 1;
    if (width <= 0) return 0;

    int needed = (n + 1) * width;
    if (workspace_len < needed) return 0;

    for (int i = 0; i < needed; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int v = min_value; v <= max_value; ++v) {
        if (v > target) break;
        for (int k = n; k >= 1; --k) {
            int *curr = workspace + k * width;
            int *prev = workspace + (k - 1) * width;
            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    curr[s] += add;
                }
            }
        }
    }

    return workspace[n * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_sum_configs(int n, int target, int min_value, int max_value, int *workspace, int workspace_len)
{
    if (!workspace || n < 1 || target < 0 || min_value > max_value) return 0;

    int width = target + 1;
    if (width <= 0) return 0;

    int needed = (n + 1) * width;
    if (workspace_len < needed) return 0;

    for (int i = 0; i < needed;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(needed - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int v = min_value; v <= max_value; ++v) {
        if (v > target) break;
        for (int k = n; k >= 1; --k) {
            int *curr = workspace + k * width;
            int *prev = workspace + (k - 1) * width;
            int span = target - v + 1;
            for (int off = 0; off < span;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vc = __riscv_vle32_v_i32m1(curr + v + off, vl);
                vint32m1_t vp = __riscv_vle32_v_i32m1(prev + off, vl);
                vc = __riscv_vadd_vv_i32m1(vc, vp, vl);
                __riscv_vse32_v_i32m1(curr + v + off, vc, vl);
                off += (int)vl;
            }
        }
    }

    return workspace[n * width + target];
}
