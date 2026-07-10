/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3440
 * Dataset record id: teacher::codenet_827c88d076495208_variant_b::grounded_direct_v1
 * sample_id: codenet_827c88d076495208_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int count_strict_digit_combinations(int depth, int target, int state[10][46]) {
    int d, s, v;
    if (depth < 0 || depth > 9 || target < 0 || target > 45) {
        return 0;
    }

    for (d = 0; d <= depth; ++d) {
        for (s = 0; s <= target; ++s) {
            state[d][s] = 0;
        }
    }

    state[0][0] = 1;

    for (v = 1; v <= 9; ++v) {
        for (d = depth; d >= 1; --d) {
            for (s = target; s >= v; --s) {
                state[d][s] += state[d - 1][s - v];
            }
        }
    }

    return state[depth][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_combinations(int depth, int target, int state[10][46])
{
    int d, s, v;
    if (depth < 0 || depth > 9 || target < 0 || target > 45) {
        return 0;
    }

    int width = target + 1;

    for (d = 0; d <= depth; ++d) {
        s = 0;
        while (s < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - s));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&state[d][s], z, vl);
            s += (int)vl;
        }
    }

    state[0][0] = 1;

    for (v = 1; v <= 9; ++v) {
        for (d = depth; d >= 1; --d) {
            s = v;
            while (s < width) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(width - s));
                vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)&state[d][s], vl);
                vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)&state[d - 1][s - v], vl);
                vint32m1_t vr = __riscv_vadd_vv_i32m1(vd, vs, vl);
                __riscv_vse32_v_i32m1((int32_t *)&state[d][s], vr, vl);
                s += (int)vl;
            }
        }
    }

    return state[depth][target];
}
