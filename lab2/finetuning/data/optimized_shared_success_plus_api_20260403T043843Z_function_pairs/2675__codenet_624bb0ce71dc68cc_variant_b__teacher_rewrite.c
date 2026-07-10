/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2675
 * Dataset record id: teacher::codenet_624bb0ce71dc68cc_variant_b::grounded_direct_v1
 * sample_id: codenet_624bb0ce71dc68cc_variant_b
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
int count_cross_neighbor_sum(const int *matrix, int rows, int cols, int target)
{
    int ans = 0;
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_up = matrix + (r - 1) * cols;
        const int *row_mid = matrix + r * cols;
        const int *row_down = matrix + (r + 1) * cols;

        for (int c = 1; c < cols - 1; ++c) {
            int sum = row_up[c] + row_mid[c - 1] + row_mid[c + 1] + row_down[c];
            if (sum == target) {
                ++ans;
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_cross_neighbor_sum(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int ans = 0;
    const int interior_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row_up = (const int32_t *)(matrix + (r - 1) * cols);
        const int32_t *row_mid = (const int32_t *)(matrix + r * cols);
        const int32_t *row_down = (const int32_t *)(matrix + (r + 1) * cols);

        int idx = 0;
        int remaining = interior_cols;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining >= (int)vlmax) {
            vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + idx + 1, vlmax);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_mid + idx, vlmax);
            vint32m1_t vright = __riscv_vle32_v_i32m1(row_mid + idx + 2, vlmax);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + idx + 1, vlmax);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vleft, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vlmax);

            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
            vint32m1_t vdelta = __riscv_vmv_v_x_i32m1(0, vlmax);
            vdelta = __riscv_vmerge_vxm_i32m1(vdelta, 1, match, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vlmax);

            idx += (int)vlmax;
            remaining -= (int)vlmax;
        }

        {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            ans += __riscv_vmv_x_s_i32m1_i32(vres);
        }

        if (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + idx + 1, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_mid + idx, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(row_mid + idx + 2, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + idx + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);

            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            vint32m1_t vdelta = __riscv_vmv_v_x_i32m1(0, vl);
            vdelta = __riscv_vmerge_vxm_i32m1(vdelta, 1, match, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vdelta, vzero, vl);
            ans += __riscv_vmv_x_s_i32m1_i32(vres);
        }
    }

    return ans;
}
