/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6083
 * Dataset record id: teacher::codenet_5d4bd6960bd88c5f_variant_a::whitelist_strict_v1
 * sample_id: codenet_5d4bd6960bd88c5f_variant_a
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
int suppress_with_stride_and_reduce(int *state, const int *weight, int n, int max_step) {
    int score = 0;
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] > 0) {
            score += weight[i];
        }
    }

    if (max_step > n - 1) {
        max_step = n - 1;
    }
    if (max_step < 2) {
        return score;
    }

    for (int step = 2; step <= max_step; ++step) {
        if (state[step] <= 0) {
            continue;
        }

        for (int idx = step + step; idx < n; idx += step) {
            if (state[idx] > 0) {
                int updated = state[idx] - state[step];
                if (updated <= 0) {
                    state[idx] = 0;
                    score -= weight[idx];
                } else {
                    state[idx] = updated;
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_with_stride_and_reduce(int *state, const int *weight, int n, int max_step)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vlmax);
        vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(weight + i), vlmax);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vlmax);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vw, m, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int score = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n; ++i) {
        if (state[i] > 0) {
            score += weight[i];
        }
    }

    if (max_step > n - 1) {
        max_step = n - 1;
    }
    if (max_step < 2) {
        return score;
    }

    for (int step = 2; step <= max_step; ++step) {
        if (state[step] <= 0) {
            continue;
        }
        int pivot = state[step];

        for (int idx = step + step; idx < n; idx += step) {
            if (state[idx] > 0) {
                int updated = state[idx] - pivot;
                if (updated <= 0) {
                    state[idx] = 0;
                    score -= weight[idx];
                } else {
                    state[idx] = updated;
                }
            }
        }
    }

    return score;
}
