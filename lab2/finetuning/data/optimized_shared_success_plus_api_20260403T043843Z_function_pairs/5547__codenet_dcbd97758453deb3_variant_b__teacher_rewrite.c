/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5547
 * Dataset record id: teacher::codenet_dcbd97758453deb3_variant_b::grounded_direct_v1
 * sample_id: codenet_dcbd97758453deb3_variant_b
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
int select_neighborhood_blocks(int rows, int cols, const int input[rows][cols], int score[rows][cols], unsigned char active[rows][cols], int selected[], int max_selected, int min_score) {
    int picked = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            score[r][c] = 0;
            active[r][c] = 1;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += input[r + dr][c + dc];
                }
            }
            score[r][c] = sum;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            if (active[r][c] && score[r][c] >= min_score) {
                if (picked < max_selected) {
                    selected[picked] = r * cols + c;
                }
                ++picked;

                int step_r = r;
                int step_c = c;
                for (int rr = r; rr < rows - 1; rr += step_r) {
                    for (int cc = c; cc < cols - 1; cc += step_c) {
                        active[rr][cc] = 0;
                    }
                }
            }
        }
    }

    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_neighborhood_blocks(int rows, int cols, const int input[rows][cols], int score[rows][cols], unsigned char active[rows][cols], int selected[], int max_selected, int min_score)
{
    int picked = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            score[r][c] = 0;
            active[r][c] = 1;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_up = input[r - 1];
        const int *row_mid = input[r];
        const int *row_dn = input[r + 1];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_up + c - 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_up + c, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_up + c + 1, vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_mid + c - 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_mid + c, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_mid + c + 1, vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_dn + c - 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_dn + c, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_dn + c + 1, vl), vl);

            __riscv_vse32_v_i32m1(&score[r][c], sum, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            if (active[r][c] && score[r][c] >= min_score) {
                if (picked < max_selected) {
                    selected[picked] = r * cols + c;
                }
                ++picked;

                int step_r = r;
                int step_c = c;
                for (int rr = r; rr < rows - 1; rr += step_r) {
                    for (int cc = c; cc < cols - 1; cc += step_c) {
                        active[rr][cc] = 0;
                    }
                }
            }
        }
    }

    return picked;
}
