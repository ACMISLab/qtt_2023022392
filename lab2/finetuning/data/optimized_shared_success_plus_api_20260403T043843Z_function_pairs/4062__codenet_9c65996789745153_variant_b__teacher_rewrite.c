/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4062
 * Dataset record id: teacher::codenet_9c65996789745153_variant_b::grounded_direct_v1
 * sample_id: codenet_9c65996789745153_variant_b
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
void cross_block_smooth(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int block_rows, int block_cols)
{
    if (rows <= 0 || cols <= 0) return;
    if (block_rows <= 0) block_rows = rows;
    if (block_cols <= 0) block_cols = cols;

    for (int br = 0; br < rows; br += block_rows) {
        int r_limit = br + block_rows;
        if (r_limit > rows) r_limit = rows;

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_limit = bc + block_cols;
            if (c_limit > cols) c_limit = cols;

            for (int r = br; r < r_limit; ++r) {
                for (int c = bc; c < c_limit; ++c) {
                    int sum = src[r][c] * 2;
                    int weight = 2;

                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            if ((dr == 0 && dc == 0) || (dr != 0 && dc != 0)) {
                                continue;
                            }

                            int nr = r + dr;
                            int nc = c + dc;
                            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                                sum += src[nr][nc];
                                weight += 1;
                            }
                        }
                    }

                    dst[r][c] = sum / weight;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cross_block_smooth(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int block_rows, int block_cols)
{
    if (rows <= 0 || cols <= 0) return;
    if (block_rows <= 0) block_rows = rows;
    if (block_cols <= 0) block_cols = cols;

    for (int br = 0; br < rows; br += block_rows) {
        int r_limit = br + block_rows;
        if (r_limit > rows) r_limit = rows;

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_limit = bc + block_cols;
            if (c_limit > cols) c_limit = cols;

            for (int r = br; r < r_limit; ++r) {
                if (r > 0 && r < rows - 1) {
                    int c = bc;

                    if (c < c_limit && c == 0) {
                        int sum = src[r][c] * 2;
                        int weight = 2;
                        for (int dr = -1; dr <= 1; ++dr) {
                            for (int dc = -1; dc <= 1; ++dc) {
                                if ((dr == 0 && dc == 0) || (dr != 0 && dc != 0)) continue;
                                int nr = r + dr;
                                int nc = c + dc;
                                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                                    sum += src[nr][nc];
                                    weight += 1;
                                }
                            }
                        }
                        dst[r][c] = sum / weight;
                        ++c;
                    }

                    int vec_end = c_limit;
                    if (vec_end > cols - 1) vec_end = cols - 1;

                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                        vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][c], vl);
                        vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][c], vl);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c - 1], vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c + 1], vl);

                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                        vint32m1_t v_out = __riscv_vdiv_vx_i32m1(v_sum, 6, vl);
                        __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], v_out, vl);
                        c += (int)vl;
                    }

                    while (c < c_limit) {
                        int sum = src[r][c] * 2;
                        int weight = 2;
                        for (int dr = -1; dr <= 1; ++dr) {
                            for (int dc = -1; dc <= 1; ++dc) {
                                if ((dr == 0 && dc == 0) || (dr != 0 && dc != 0)) continue;
                                int nr = r + dr;
                                int nc = c + dc;
                                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                                    sum += src[nr][nc];
                                    weight += 1;
                                }
                            }
                        }
                        dst[r][c] = sum / weight;
                        ++c;
                    }
                } else {
                    for (int c = bc; c < c_limit; ++c) {
                        int sum = src[r][c] * 2;
                        int weight = 2;
                        for (int dr = -1; dr <= 1; ++dr) {
                            for (int dc = -1; dc <= 1; ++dc) {
                                if ((dr == 0 && dc == 0) || (dr != 0 && dc != 0)) continue;
                                int nr = r + dr;
                                int nc = c + dc;
                                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                                    sum += src[nr][nc];
                                    weight += 1;
                                }
                            }
                        }
                        dst[r][c] = sum / weight;
                    }
                }
            }
        }
    }
}
