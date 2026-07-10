/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2444
 * Dataset record id: teacher::codenet_589735f2c202b81e_variant_b::grounded_direct_v1
 * sample_id: codenet_589735f2c202b81e_variant_b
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
void partition_rows_with_block_neighbors(int *mat, int rows, int cols, int pivot_col, int *row_score) {
    if (mat == 0 || row_score == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (pivot_col < 0) {
        pivot_col = 0;
    } else if (pivot_col >= cols) {
        pivot_col = cols - 1;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int pivot = mat[base + pivot_col];
        int i = 0;
        int j = cols - 1;

        while (i < j) {
            while (i < cols - 1 && mat[base + i] >= pivot) {
                i++;
            }
            while (j > 0 && mat[base + j] < pivot) {
                j--;
            }
            if (i < j) {
                int tmp = mat[base + i];
                mat[base + i] = mat[base + j];
                mat[base + j] = tmp;
                i++;
                j--;
            }
        }

        int score = 0;
        int block_c = 0;
        while (block_c < cols) {
            int block_end = block_c + 2;
            if (block_end > cols) {
                block_end = cols;
            }

            int rr = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;

            while (rr <= rr_end) {
                int cc = block_c;
                while (cc < block_end) {
                    score += mat[rr * cols + cc];
                    cc++;
                }
                rr++;
            }

            block_c += 2;
        }

        row_score[r] = score;
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void partition_rows_with_block_neighbors(int *mat, int rows, int cols, int pivot_col, int *row_score)
{
    if (mat == 0 || row_score == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (pivot_col < 0) {
        pivot_col = 0;
    } else if (pivot_col >= cols) {
        pivot_col = cols - 1;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int pivot = mat[base + pivot_col];
        int i = 0;
        int j = cols - 1;

        while (i < j) {
            while (i < cols - 1 && mat[base + i] >= pivot) {
                i++;
            }
            while (j > 0 && mat[base + j] < pivot) {
                j--;
            }
            if (i < j) {
                int tmp = mat[base + i];
                mat[base + i] = mat[base + j];
                mat[base + j] = tmp;
                i++;
                j--;
            }
        }

        int rr = (r > 0) ? (r - 1) : r;
        int rr_end = (r + 1 < rows) ? (r + 1) : r;
        int score = 0;

        while (rr <= rr_end) {
            const int32_t *row_ptr = (const int32_t *)(mat + rr * cols);
            int remaining = cols;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

                row_ptr += vl;
                remaining -= (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            score += __riscv_vmv_x_s_i32m1_i32(vsum);

            rr++;
        }

        row_score[r] = score;
        r++;
    }
}
