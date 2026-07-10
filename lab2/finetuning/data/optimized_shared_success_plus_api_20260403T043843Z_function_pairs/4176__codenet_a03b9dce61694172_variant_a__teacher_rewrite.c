/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4176
 * Dataset record id: teacher::codenet_a03b9dce61694172_variant_a::grounded_direct_v1
 * sample_id: codenet_a03b9dce61694172_variant_a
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
int count_digit_sum_paths(int target, int picks, int min_digit, int *workspace, int workspace_len) {
    if (target < 0 || picks < 0 || min_digit < 0 || min_digit > 9 || workspace == 0) {
        return 0;
    }

    int cols = target + 1;
    int total = (picks + 1) * cols;
    if (workspace_len < total) {
        return 0;
    }

    for (int idx = 0; idx < total; ++idx) {
        workspace[idx] = 0;
    }
    workspace[0] = 1;

    for (int digit = min_digit + 1; digit <= 9; ++digit) {
        for (int used = picks; used >= 1; --used) {
            int *row = workspace + used * cols;
            int *prev = workspace + (used - 1) * cols;
            for (int s = target; s >= digit; --s) {
                int delta = prev[s - digit];
                if (delta != 0) {
                    row[s] += delta;
                }
            }
        }
    }

    return workspace[picks * cols + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_sum_paths(int target, int picks, int min_digit, int *workspace, int workspace_len)
{
    if (target < 0 || picks < 0 || min_digit < 0 || min_digit > 9 || workspace == 0) {
        return 0;
    }

    int cols = target + 1;
    int total = (picks + 1) * cols;
    if (workspace_len < total) {
        return 0;
    }

    {
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(workspace + idx), vz, vl);
            idx += (int)vl;
        }
    }

    workspace[0] = 1;

    for (int digit = min_digit + 1; digit <= 9; ++digit) {
        for (int used = picks; used >= 1; --used) {
            int *row = workspace + used * cols;
            int *prev = workspace + (used - 1) * cols;
            int span = target - digit + 1;
            int off = 0;
            while (off < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + digit + off), vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + off), vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vprev, 0, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vrow, vprev, vl);
                __riscv_vse32_v_i32m1_m(m, (int32_t *)(row + digit + off), vsum, vl);
                off += (int)vl;
            }
        }
    }

    return workspace[picks * cols + target];
}
