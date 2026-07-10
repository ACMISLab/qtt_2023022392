/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2757
 * Dataset record id: teacher::codenet_65e1887be04e533e_variant_b::grounded_direct_v1
 * sample_id: codenet_65e1887be04e533e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int build_block_overlap_table(const int *matrix, int rows, int cols, int *overlap) {
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int block_rows = rows - 1;
    int block_cols = cols - 1;

    for (int br = 0; br < block_rows; ++br) {
        int out_base = br * block_cols;
        overlap[out_base] = 0;

        for (int bc = 1; bc < block_cols; ++bc) {
            int cur_top = br * cols + bc;
            int cur_bottom = cur_top + cols;
            int cur_sum = matrix[cur_top] + matrix[cur_top + 1]
                        + matrix[cur_bottom] + matrix[cur_bottom + 1];

            int k = overlap[out_base + bc - 1];
            while (1) {
                int ref_top = br * cols + k;
                int ref_bottom = ref_top + cols;
                int ref_sum = matrix[ref_top] + matrix[ref_top + 1]
                            + matrix[ref_bottom] + matrix[ref_bottom + 1];

                if (cur_sum == ref_sum) {
                    overlap[out_base + bc] = k + 1;
                    break;
                }
                if (k == 0) {
                    overlap[out_base + bc] = 0;
                    break;
                }
                k = overlap[out_base + k - 1];
            }
        }
    }

    return block_rows * block_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_overlap_table(const int *matrix, int rows, int cols, int *overlap)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int block_rows = rows - 1;
    int block_cols = cols - 1;

    for (int br = 0; br < block_rows; ++br) {
        const int *row_top = matrix + br * cols;
        const int *row_bottom = row_top + cols;
        int sums[block_cols];

        int bc = 0;
        while (bc < block_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - bc));
            vint32m1_t vtop0 = __riscv_vle32_v_i32m1(row_top + bc, vl);
            vint32m1_t vtop1 = __riscv_vle32_v_i32m1(row_top + bc + 1, vl);
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1(row_bottom + bc, vl);
            vint32m1_t vbot1 = __riscv_vle32_v_i32m1(row_bottom + bc + 1, vl);

            vint32m1_t vsum_top = __riscv_vadd_vv_i32m1(vtop0, vtop1, vl);
            vint32m1_t vsum_bot = __riscv_vadd_vv_i32m1(vbot0, vbot1, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vsum_top, vsum_bot, vl);

            __riscv_vse32_v_i32m1(sums + bc, vsum, vl);
            bc += (int)vl;
        }

        int *out_row = overlap + br * block_cols;
        out_row[0] = 0;

        for (int j = 1; j < block_cols; ++j) {
            int cur_sum = sums[j];
            int k = out_row[j - 1];

            while (1) {
                int ref_sum = sums[k];
                if (cur_sum == ref_sum) {
                    out_row[j] = k + 1;
                    break;
                }
                if (k == 0) {
                    out_row[j] = 0;
                    break;
                }
                k = out_row[k - 1];
            }
        }
    }

    return block_rows * block_cols;
}
