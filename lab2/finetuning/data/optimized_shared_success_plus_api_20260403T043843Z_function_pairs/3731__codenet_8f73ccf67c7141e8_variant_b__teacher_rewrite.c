/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3731
 * Dataset record id: teacher::codenet_8f73ccf67c7141e8_variant_b::grounded_direct_v1
 * sample_id: codenet_8f73ccf67c7141e8_variant_b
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
int count_smooth_cells(int rows, int cols, const int grid[rows][cols], int tolerance) {
    int count = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int neighborhood_sum = 0;
            for (int di = -1; di <= 1; ++di) {
                const int *row_ptr = &grid[i + di][j - 1];
                neighborhood_sum += row_ptr[0] + row_ptr[1] + row_ptr[2];
            }

            int local_mean = neighborhood_sum / 9;
            int delta = grid[i][j] - local_mean;
            if (delta < 0) {
                delta = -delta;
            }

            if (delta <= tolerance) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_smooth_cells(int rows, int cols, const int grid[rows][cols], int tolerance)
{
    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int inner_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        const int32_t *row0 = (const int32_t *)(const void *)&grid[i - 1][0];
        const int32_t *row1 = (const int32_t *)(const void *)&grid[i][0];
        const int32_t *row2 = (const int32_t *)(const void *)&grid[i + 1][0];

        int k = 0;
        while (k < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - k));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + k, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + k + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + k + 2, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + k, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + k + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + k + 2, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + k, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + k + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + k + 2, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v22, vl);

            vint32m1_t mean = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            vint32m1_t delta = __riscv_vsub_vv_i32m1(v11, mean, vl);
            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(delta, 0, vl);
            vint32m1_t abs_delta =
                __riscv_vmerge_vvm_i32m1(delta, __riscv_vneg_v_i32m1(delta, vl), neg, vl);

            vbool32_t ok = __riscv_vmsle_vx_i32m1_b32(abs_delta, tolerance, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, ok, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, inc, vl);

            k += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
