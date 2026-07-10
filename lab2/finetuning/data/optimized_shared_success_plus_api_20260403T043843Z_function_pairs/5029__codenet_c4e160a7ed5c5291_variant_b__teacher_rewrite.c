/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5029
 * Dataset record id: teacher::codenet_c4e160a7ed5c5291_variant_b::grounded_direct_v1
 * sample_id: codenet_c4e160a7ed5c5291_variant_b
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
void weekday_tiled_blend(int rows, int cols,
                         const int input[rows][cols],
                         int output[rows][cols],
                         const int days_in_month[12],
                         int month, int day,
                         int tile_h, int tile_w) {
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int clipped_month = month;
    if (clipped_month < 1) clipped_month = 1;
    if (clipped_month > 12) clipped_month = 12;

    int day_offset = 0;
    for (int i = 0; i < clipped_month - 1; ++i) {
        day_offset += days_in_month[i];
    }
    day_offset = (day_offset + day - 1) % 7;
    if (day_offset < 0) day_offset += 7;

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) c_end = cols;

            int weighted_sum = 0;
            int weight_total = 0;

            for (int r = br; r < r_end; ++r) {
                int row_weight = ((r + day_offset) % 7 >= 5) ? 2 : 1;
                for (int c = bc; c < c_end; ++c) {
                    weighted_sum += input[r][c] * row_weight;
                    weight_total += row_weight;
                }
            }

            int block_mean = (weight_total > 0) ? (weighted_sum / weight_total) : 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    output[r][c] = (input[r][c] + block_mean) / 2;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void weekday_tiled_blend(int rows, int cols, const int input[rows][cols], int output[rows][cols], const int days_in_month[12], int month, int day, int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int clipped_month = month;
    if (clipped_month < 1) clipped_month = 1;
    if (clipped_month > 12) clipped_month = 12;

    int day_offset = 0;
    for (int i = 0; i < clipped_month - 1; ++i) {
        day_offset += days_in_month[i];
    }
    day_offset = (day_offset + day - 1) % 7;
    if (day_offset < 0) day_offset += 7;

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) c_end = cols;

            int weight_total = 0;
            size_t vlmax = __riscv_vsetvlmax_e32m1();
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = br; r < r_end; ++r) {
                int row_weight = ((r + day_offset) % 7 >= 5) ? 2 : 1;
                weight_total += row_weight * (c_end - bc);

                for (int c = bc; c < c_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v_in = __riscv_vle32_v_i32m1(&input[r][c], vl);
                    if (row_weight != 1) {
                        v_in = __riscv_vmul_vx_i32m1(v_in, row_weight, vl);
                    }
                    vacc = __riscv_vadd_vv_i32m1(vacc, v_in, vl);
                    c += (int)vl;
                }
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
            int weighted_sum = __riscv_vmv_x_s_i32m1_i32(vred);
            int block_mean = (weight_total > 0) ? (weighted_sum / weight_total) : 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v_in = __riscv_vle32_v_i32m1(&input[r][c], vl);
                    vint32m1_t v_sum = __riscv_vadd_vx_i32m1(v_in, block_mean, vl);

                    vint32m1_t v_odd = __riscv_vand_vx_i32m1(v_sum, 1, vl);
                    vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v_sum, 31, vl);
                    vint32m1_t v_bias = __riscv_vand_vv_i32m1(v_sign, v_odd, vl);
                    vint32m1_t v_adj = __riscv_vadd_vv_i32m1(v_sum, v_bias, vl);
                    vint32m1_t v_out = __riscv_vsra_vx_i32m1(v_adj, 1, vl);

                    __riscv_vse32_v_i32m1(&output[r][c], v_out, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
