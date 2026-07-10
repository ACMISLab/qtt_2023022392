/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4233
 * Dataset record id: teacher::codenet_a294dfb0ea58e209_variant_b::grounded_direct_v1
 * sample_id: codenet_a294dfb0ea58e209_variant_b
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
void accumulate_sieve_masked_neighbors(int rows, int cols,
                                       const int input[rows][cols],
                                       const int seed_mask[rows][cols],
                                       int output[rows][cols]) {
    int filtered[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            filtered[r][c] = input[r][c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (seed_mask[r][c] != 0) {
                int row_step = r + 1;
                int col_step = c + 1;

                for (int rr = 2 * row_step - 1; rr < rows; rr += row_step) {
                    filtered[rr][c] = 0;
                }
                for (int cc = 2 * col_step - 1; cc < cols; cc += col_step) {
                    filtered[r][cc] = 0;
                }
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            int r_end = br + 4;
            int c_end = bc + 4;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) continue;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) continue;
                            sum += filtered[nr][nc];
                        }
                    }
                    output[r][c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_sieve_masked_neighbors(int rows, int cols, const int input[rows][cols], const int seed_mask[rows][cols], int output[rows][cols])
{
    int filtered[rows][cols];

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&filtered[r][c], v, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (seed_mask[r][c] != 0) {
                int row_step = r + 1;
                int col_step = c + 1;

                for (int rr = 2 * row_step - 1; rr < rows; rr += row_step) {
                    filtered[rr][c] = 0;
                }
                for (int cc = 2 * col_step - 1; cc < cols; cc += col_step) {
                    filtered[r][cc] = 0;
                }
            }
        }
    }

    if (rows > 0) {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum += filtered[nr][nc];
                }
            }
            output[r][c] = sum;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        if (cols > 0) {
            int c = 0;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum += filtered[nr][nc];
                }
            }
            output[r][c] = sum;
        }

        const int32_t *row_above = (const int32_t *)&filtered[r - 1][0];
        const int32_t *row_mid = (const int32_t *)&filtered[r][0];
        const int32_t *row_below = (const int32_t *)&filtered[r + 1][0];
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int32_t *top_c = row_above + c;
            const int32_t *mid_c = row_mid + c;
            const int32_t *bot_c = row_below + c;

            const vint32m1_t vtop_l = __riscv_vle32_v_i32m1(top_c - 1, vl);
            const vint32m1_t vtop_c = __riscv_vle32_v_i32m1(top_c, vl);
            const vint32m1_t vtop_r = __riscv_vle32_v_i32m1(top_c + 1, vl);
            const vint32m1_t vmid_l = __riscv_vle32_v_i32m1(mid_c - 1, vl);
            const vint32m1_t vmid_c = __riscv_vle32_v_i32m1(mid_c, vl);
            const vint32m1_t vmid_r = __riscv_vle32_v_i32m1(mid_c + 1, vl);
            const vint32m1_t vbot_l = __riscv_vle32_v_i32m1(bot_c - 1, vl);
            const vint32m1_t vbot_c = __riscv_vle32_v_i32m1(bot_c, vl);
            const vint32m1_t vbot_r = __riscv_vle32_v_i32m1(bot_c + 1, vl);

            vint32m1_t vsum0 = __riscv_vadd_vv_i32m1(vtop_l, vtop_c, vl);
            vsum0 = __riscv_vadd_vv_i32m1(vsum0, vtop_r, vl);
            vint32m1_t vsum1 = __riscv_vadd_vv_i32m1(vmid_l, vmid_c, vl);
            vsum1 = __riscv_vadd_vv_i32m1(vsum1, vmid_r, vl);
            vint32m1_t vsum2 = __riscv_vadd_vv_i32m1(vbot_l, vbot_c, vl);
            vsum2 = __riscv_vadd_vv_i32m1(vsum2, vbot_r, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vsum0, vsum1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vsum2, vl);

            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vsum, vl);
            c += (int)vl;
        }

        if (cols > 1) {
            int c_last = cols - 1;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c_last + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum += filtered[nr][nc];
                }
            }
            output[r][c_last] = sum;
        }
    }

    if (rows > 1) {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum += filtered[nr][nc];
                }
            }
            output[r][c] = sum;
        }
    }
}
