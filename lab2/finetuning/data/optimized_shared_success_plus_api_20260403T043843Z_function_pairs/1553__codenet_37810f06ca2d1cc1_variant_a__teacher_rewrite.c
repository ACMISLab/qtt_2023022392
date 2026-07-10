/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1553
 * Dataset record id: teacher::codenet_37810f06ca2d1cc1_variant_a::grounded_direct_v1
 * sample_id: codenet_37810f06ca2d1cc1_variant_a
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
int count_k_sum_combinations(const int *values, int n, int pick_count, int target, int *workspace, int workspace_len) {
    if (values == 0 || workspace == 0 || n <= 0 || pick_count <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int needed = (pick_count + 1) * width;
    if (workspace_len < needed) {
        return 0;
    }

    for (int i = 0; i < needed; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v <= 0 || v > target) {
            continue;
        }

        for (int used = pick_count; used >= 1; --used) {
            int *cur = workspace + used * width;
            int *prev = workspace + (used - 1) * width;
            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    cur[s] += add;
                }
            }
        }
    }

    return workspace[pick_count * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_k_sum_combinations(const int *values, int n, int pick_count, int target, int *workspace, int workspace_len)
{
    if (values == 0 || workspace == 0 || n <= 0 || pick_count <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int needed = (pick_count + 1) * width;
    if (workspace_len < needed) {
        return 0;
    }

    {
        int i = 0;
        while (i < needed) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(needed - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)workspace + i, vz, vl);
            i += (int)vl;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v <= 0 || v > target) {
            continue;
        }

        for (int used = pick_count; used >= 1; --used) {
            int *cur = workspace + used * width;
            const int *prev = workspace + (used - 1) * width;

            int s = v;
            while (s <= target) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s + 1));
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(cur + s), vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1((const int32_t *)(prev + (s - v)), vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vadd, vl);
                __riscv_vse32_v_i32m1((int32_t *)(cur + s), vcur, vl);
                s += (int)vl;
            }
        }
    }

    return workspace[pick_count * width + target];
}
