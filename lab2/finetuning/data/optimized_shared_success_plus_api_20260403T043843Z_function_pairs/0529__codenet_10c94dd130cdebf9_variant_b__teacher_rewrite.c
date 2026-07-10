/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0529
 * Dataset record id: teacher::codenet_10c94dd130cdebf9_variant_b::grounded_direct_v1
 * sample_id: codenet_10c94dd130cdebf9_variant_b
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
int validate_block_neighborhood_order(const int *matrix, int rows, int cols, int stride, int block_h, int block_w) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int global_a = 0;
    int global_b = 0;
    int has_global = 0;

    for (int r = 0; r + block_h <= rows; r += block_h) {
        int lane_a = 0;
        int lane_b = 0;
        int has_lane = 0;

        for (int c = 0; c + block_w <= cols; c += block_w) {
            int block_sum = 0;
            for (int br = 0; br < block_h; ++br) {
                const int *row_ptr = matrix + (r + br) * stride + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    block_sum += row_ptr[bc];
                }
            }

            int center_r = r + block_h / 2;
            int center_c = c + block_w / 2;
            int neigh_sum = 0;

            if (center_r > 0) {
                neigh_sum += matrix[(center_r - 1) * stride + center_c];
            }
            if (center_r + 1 < rows) {
                neigh_sum += matrix[(center_r + 1) * stride + center_c];
            }
            if (center_c > 0) {
                neigh_sum += matrix[center_r * stride + center_c - 1];
            }
            if (center_c + 1 < cols) {
                neigh_sum += matrix[center_r * stride + center_c + 1];
            }

            int score = block_sum + neigh_sum;

            if (!has_lane) {
                lane_a = score;
                lane_b = score;
                has_lane = 1;
            } else if (score > lane_a) {
                lane_a = score;
            } else if (score > lane_b) {
                lane_b = score;
            } else {
                return 0;
            }
        }

        if (!has_lane) {
            continue;
        }

        int row_score = lane_a + lane_b;
        if (!has_global) {
            global_a = row_score;
            global_b = row_score;
            has_global = 1;
        } else if (row_score > global_a) {
            global_a = row_score;
        } else if (row_score > global_b) {
            global_b = row_score;
        } else {
            return 0;
        }
    }

    return has_global;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int validate_block_neighborhood_order(const int *matrix, int rows, int cols, int stride, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int global_a = 0;
    int global_b = 0;
    int has_global = 0;

    for (int r = 0; r + block_h <= rows; r += block_h) {
        int lane_a = 0;
        int lane_b = 0;
        int has_lane = 0;

        for (int c = 0; c + block_w <= cols; c += block_w) {
            int block_sum = 0;

            for (int bc = 0; bc < block_w; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - bc));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int br = 0; br < block_h; ++br) {
                    const int *row_ptr = matrix + (r + br) * stride + c + bc;
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vl), vl);
                block_sum += __riscv_vmv_x_s_i32m1_i32(red);

                bc += (int)vl;
            }

            int center_r = r + block_h / 2;
            int center_c = c + block_w / 2;
            int neigh_sum = 0;

            if (center_r > 0) {
                neigh_sum += matrix[(center_r - 1) * stride + center_c];
            }
            if (center_r + 1 < rows) {
                neigh_sum += matrix[(center_r + 1) * stride + center_c];
            }
            if (center_c > 0) {
                neigh_sum += matrix[center_r * stride + center_c - 1];
            }
            if (center_c + 1 < cols) {
                neigh_sum += matrix[center_r * stride + center_c + 1];
            }

            int score = block_sum + neigh_sum;

            if (!has_lane) {
                lane_a = score;
                lane_b = score;
                has_lane = 1;
            } else if (score > lane_a) {
                lane_a = score;
            } else if (score > lane_b) {
                lane_b = score;
            } else {
                return 0;
            }
        }

        if (!has_lane) {
            continue;
        }

        int row_score = lane_a + lane_b;
        if (!has_global) {
            global_a = row_score;
            global_b = row_score;
            has_global = 1;
        } else if (row_score > global_a) {
            global_a = row_score;
        } else if (row_score > global_b) {
            global_b = row_score;
        } else {
            return 0;
        }
    }

    return has_global;
}
