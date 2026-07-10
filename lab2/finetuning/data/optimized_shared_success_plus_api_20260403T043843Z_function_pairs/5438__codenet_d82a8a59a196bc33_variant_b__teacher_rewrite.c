/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5438
 * Dataset record id: teacher::codenet_d82a8a59a196bc33_variant_b::grounded_direct_v1
 * sample_id: codenet_d82a8a59a196bc33_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int diagonal_block_conflict_map(int rows, int cols,
                                const int board[rows][cols],
                                int heat[rows][cols],
                                int block_h,
                                int block_w)
{
    int br, bc, r, c, i, j;
    int total = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int score = 0;

                    for (j = c - 1; j >= 0; --j) {
                        score += board[r][j];
                    }

                    for (i = r - 1, j = c - 1; i >= 0 && j >= 0; --i, --j) {
                        score += board[i][j];
                    }

                    for (i = r + 1, j = c - 1; i < rows && j >= 0; ++i, --j) {
                        score += board[i][j];
                    }

                    if (r > 0) {
                        score += board[r - 1][c];
                    }
                    if (r + 1 < rows) {
                        score += board[r + 1][c];
                    }

                    heat[r][c] = score;
                    total += score;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int diagonal_block_conflict_map(int rows, int cols, const int board[rows][cols], int heat[rows][cols], int block_h, int block_w)
{
    int br, bc, r, c;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    int left_prefix[rows][cols];
    int updiag[rows][cols];
    int downdiag[rows][cols];
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (r = 0; r < rows; ++r) {
        int run = 0;
        for (c = 0; c < cols; ++c) {
            left_prefix[r][c] = run;
            run += board[r][c];
        }
    }

    for (r = 0; r < rows; ++r) {
        updiag[r][0] = 0;
        for (c = 1; c < cols; ++c) {
            if (r > 0) {
                updiag[r][c] = updiag[r - 1][c - 1] + board[r - 1][c - 1];
            } else {
                updiag[r][c] = 0;
            }
        }
    }

    for (r = rows - 1; r >= 0; --r) {
        downdiag[r][0] = 0;
        for (c = 1; c < cols; ++c) {
            if (r + 1 < rows) {
                downdiag[r][c] = downdiag[r + 1][c - 1] + board[r + 1][c - 1];
            } else {
                downdiag[r][c] = 0;
            }
        }
    }

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int *heat_row = heat[r];
                const int *lp_row = left_prefix[r];
                const int *up_row = updiag[r];
                const int *down_row = downdiag[r];
                const int *top_row = (r > 0) ? board[r - 1] : (const int *)0;
                const int *bottom_row = (r + 1 < rows) ? board[r + 1] : (const int *)0;

                c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vint32m1_t vscore = __riscv_vle32_v_i32m1(&lp_row[c], vl);
                    vscore = __riscv_vadd_vv_i32m1(vscore, __riscv_vle32_v_i32m1(&up_row[c], vl), vl);
                    vscore = __riscv_vadd_vv_i32m1(vscore, __riscv_vle32_v_i32m1(&down_row[c], vl), vl);

                    if (top_row) {
                        vscore = __riscv_vadd_vv_i32m1(vscore, __riscv_vle32_v_i32m1(&top_row[c], vl), vl);
                    }
                    if (bottom_row) {
                        vscore = __riscv_vadd_vv_i32m1(vscore, __riscv_vle32_v_i32m1(&bottom_row[c], vl), vl);
                    }

                    __riscv_vse32_v_i32m1(&heat_row[c], vscore, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, vscore, vl);

                    c += (int)vl;
                }
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int total = 0;
    __riscv_vse32_v_i32m1(&total, vred, 1);
    return total;
}
