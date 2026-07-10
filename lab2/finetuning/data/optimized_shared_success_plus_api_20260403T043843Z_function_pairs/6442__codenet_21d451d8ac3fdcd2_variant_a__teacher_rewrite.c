/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6442
 * Dataset record id: teacher::codenet_21d451d8ac3fdcd2_variant_a::profile_specialized_v1
 * sample_id: codenet_21d451d8ac3fdcd2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int evaluate_sparse_pattern(const int *grid, int rows, int cols, int stride, int *row_counts, int *col_counts) {
    if (grid == 0 || row_counts == 0 || col_counts == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < rows; ++i) {
        row_counts[i] = 0;
    }
    for (int j = 0; j < cols; ++j) {
        col_counts[j] = 0;
    }

    int score = 0;

    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + i * cols;
        int row_score = 0;

        for (int j = 0; j < cols; ++j) {
            int v = row_ptr[j];
            if (v == 1) {
                row_counts[i] += 1;
                col_counts[j] += 1;
                row_score += (j % stride == 0) ? 2 : 1;
            } else if (v < 0 && (j % stride == 0)) {
                row_score -= 1;
            }
        }

        if (row_counts[i] * 2 < cols) {
            score += row_score + (cols - row_counts[i]);
        } else {
            score += row_score - row_counts[i];
        }
    }

    for (int j = 0; j < cols; j += stride) {
        if (col_counts[j] > rows / 2) {
            score += col_counts[j];
        } else {
            score -= (rows / 2 - col_counts[j]);
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_sparse_pattern(const int *grid, int rows, int cols, int stride, int *row_counts, int *col_counts)
{
    if (grid == 0 || row_counts == 0 || col_counts == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    {
        int i = 0;
        while (i < rows) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row_counts + i, vz, vl);
            i += (int)vl;
        }
    }
    {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(col_counts + j, vz, vl);
            j += (int)vl;
        }
    }

    int score = 0;

    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + i * cols;
        int extra = 0;

        for (int j = 0; j < cols; j += stride) {
            int v = row_ptr[j];
            if (v == 1) {
                extra += 1;
            } else if (v < 0) {
                extra -= 1;
            }
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vvals = __riscv_vle32_v_i32m1(row_ptr + j, vl);
            vbool32_t m_one = __riscv_vmseq_vx_i32m1_b32(vvals, 1, vl);

            vcnt = __riscv_vadd_vx_i32m1_m(m_one, vcnt, 1, vl);

            vint32m1_t vcol = __riscv_vle32_v_i32m1(col_counts + j, vl);
            vcol = __riscv_vadd_vx_i32m1_m(m_one, vcol, 1, vl);
            __riscv_vse32_v_i32m1(col_counts + j, vcol, vl);

            j += (int)vl;
        }

        {
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vz, vlmax);
            int row_count = 0;
            __riscv_vse32_v_i32m1(&row_count, vsum, 1);
            row_counts[i] = row_count;

            int row_score = row_count + extra;
            if ((row_count * 2) < cols) {
                score += row_score + (cols - row_count);
            } else {
                score += row_score - row_count;
            }
        }
    }

    for (int j = 0; j < cols; j += stride) {
        if (col_counts[j] > rows / 2) {
            score += col_counts[j];
        } else {
            score -= (rows / 2 - col_counts[j]);
        }
    }

    return score;
}
