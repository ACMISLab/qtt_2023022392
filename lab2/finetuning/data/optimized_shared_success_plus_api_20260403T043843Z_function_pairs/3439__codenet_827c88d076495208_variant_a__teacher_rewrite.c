/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3439
 * Dataset record id: teacher::codenet_827c88d076495208_variant_a::grounded_direct_v1
 * sample_id: codenet_827c88d076495208_variant_a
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
int count_strided_k_sum_combinations(const int *values, int n, int stride, int k, int target, int *workspace) {
    if (!values || !workspace || n <= 0 || stride <= 0 || k <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int total_cells = (k + 1) * width;
    for (int i = 0; i < total_cells; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int idx = 0; idx < n; ++idx) {
        int v = values[idx * stride];
        if (v < 0 || v > target) {
            continue;
        }

        for (int picked = k; picked >= 1; --picked) {
            int *cur = workspace + picked * width;
            int *prev = workspace + (picked - 1) * width;

            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    int old = cur[s];
                    if (old > 2147483647 - add) {
                        cur[s] = 2147483647;
                    } else {
                        cur[s] = old + add;
                    }
                }
            }
        }
    }

    return workspace[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum_combinations(const int *values, int n, int stride, int k, int target, int *workspace)
{
    if (!values || !workspace || n <= 0 || stride <= 0 || k <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int total_cells = (k + 1) * width;

    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int idx = 0; idx < n; ++idx) {
        int v = values[idx * stride];
        if (v < 0 || v > target) {
            continue;
        }

        for (int picked = k; picked >= 1; --picked) {
            int *cur = workspace + picked * width;
            int *prev = workspace + (picked - 1) * width;

            int s_hi = target + 1;
            while (s_hi > v) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(s_hi - v));
                int start = s_hi - (int)vl;

                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + start, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(prev + (start - v), vl);
                vint32m1_t vout = __riscv_vsadd_vv_i32m1(vcur, vadd, vl);
                __riscv_vse32_v_i32m1(cur + start, vout, vl);

                s_hi = start;
            }
        }
    }

    return workspace[k * width + target];
}
