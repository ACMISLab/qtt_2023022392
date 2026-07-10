/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2830
 * Dataset record id: teacher::codenet_67e177b680994bec_variant_b::grounded_direct_v1
 * sample_id: codenet_67e177b680994bec_variant_b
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
void build_totient_block_heatmap(int rows, int cols, int *row_phi, int *col_phi, int *heatmap) {
    if (rows <= 0 || cols <= 0 || row_phi == 0 || col_phi == 0 || heatmap == 0) {
        return;
    }

    row_phi[0] = 0;
    for (int i = 1; i <= rows; ++i) {
        row_phi[i] = i;
    }
    col_phi[0] = 0;
    for (int i = 1; i <= cols; ++i) {
        col_phi[i] = i;
    }

    for (int i = 2; i <= rows; ++i) {
        if (row_phi[i] == i) {
            for (int j = i; j <= rows; j += i) {
                row_phi[j] -= row_phi[j] / i;
            }
        }
    }

    for (int i = 2; i <= cols; ++i) {
        if (col_phi[i] == i) {
            for (int j = i; j <= cols; j += i) {
                col_phi[j] -= col_phi[j] / i;
            }
        }
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int up_row = (r > 0) ? row_phi[r] : row_phi[r + 1];
                int mid_row = row_phi[r + 1];
                int down_row = (r + 1 < rows) ? row_phi[r + 2] : row_phi[r + 1];

                for (int c = bc; c < c_end; ++c) {
                    int left_col = (c > 0) ? col_phi[c] : col_phi[c + 1];
                    int mid_col = col_phi[c + 1];
                    int right_col = (c + 1 < cols) ? col_phi[c + 2] : col_phi[c + 1];

                    int center = mid_row * mid_col;
                    int cross = up_row * mid_col + down_row * mid_col
                              + mid_row * left_col + mid_row * right_col;

                    heatmap[r * cols + c] = center + cross;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_totient_block_heatmap(int rows, int cols, int *row_phi, int *col_phi, int *heatmap)
{
    if (rows <= 0 || cols <= 0 || row_phi == 0 || col_phi == 0 || heatmap == 0) {
        return;
    }

    row_phi[0] = 0;
    for (int i = 1; i <= rows; ++i) {
        row_phi[i] = i;
    }
    col_phi[0] = 0;
    for (int i = 1; i <= cols; ++i) {
        col_phi[i] = i;
    }

    for (int i = 2; i <= rows; ++i) {
        if (row_phi[i] == i) {
            for (int j = i; j <= rows; j += i) {
                row_phi[j] -= row_phi[j] / i;
            }
        }
    }

    for (int i = 2; i <= cols; ++i) {
        if (col_phi[i] == i) {
            for (int j = i; j <= cols; j += i) {
                col_phi[j] -= col_phi[j] / i;
            }
        }
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int up_row = (r > 0) ? row_phi[r] : row_phi[r + 1];
                int mid_row = row_phi[r + 1];
                int down_row = (r + 1 < rows) ? row_phi[r + 2] : row_phi[r + 1];
                int *heat_row = heatmap + r * cols;
                int sum_rows = up_row + mid_row + down_row;

                int c = bc;

                if (c < c_end && c == 0) {
                    int left_col = col_phi[1];
                    int mid_col = col_phi[1];
                    int right_col = (cols > 1) ? col_phi[2] : col_phi[1];
                    int center = mid_row * mid_col;
                    int cross = up_row * mid_col + down_row * mid_col
                              + mid_row * left_col + mid_row * right_col;
                    heat_row[c] = center + cross;
                    ++c;
                }

                while (c < c_end) {
                    int interior = cols - 1 - c;
                    if (interior <= 0) {
                        break;
                    }

                    size_t avl = (size_t)(c_end - c);
                    if ((int)avl > interior) {
                        avl = (size_t)interior;
                    }

                    size_t vl = __riscv_vsetvl_e32m1(avl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&col_phi[c], vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)&col_phi[c + 1], vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&col_phi[c + 2], vl);

                    vint32m1_t vmain = __riscv_vmul_vx_i32m1(vmid, sum_rows, vl);
                    vint32m1_t vsides = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                    vsides = __riscv_vmul_vx_i32m1(vsides, mid_row, vl);
                    vint32m1_t vout = __riscv_vadd_vv_i32m1(vmain, vsides, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(heat_row + c), vout, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int left_col = (c > 0) ? col_phi[c] : col_phi[c + 1];
                    int mid_col = col_phi[c + 1];
                    int right_col = (c + 1 < cols) ? col_phi[c + 2] : col_phi[c + 1];

                    int center = mid_row * mid_col;
                    int cross = up_row * mid_col + down_row * mid_col
                              + mid_row * left_col + mid_row * right_col;

                    heat_row[c] = center + cross;
                }
            }
        }
    }
}
