/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3663
 * Dataset record id: teacher::codenet_8c4d0bd931d22ce0_variant_b::grounded_direct_v1
 * sample_id: codenet_8c4d0bd931d22ce0_variant_b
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
void sort_rows_by_min_block_sum(int *matrix, int rows, int cols, int block_size)
{
    if (matrix == 0 || rows <= 1 || cols <= 0) {
        return;
    }

    if (block_size < 1) {
        block_size = 1;
    } else if (block_size > cols) {
        block_size = cols;
    }

    for (int i = 0; i < rows - 1; ++i) {
        int min_row = i;
        long long min_score = 0;
        long long window_sum = 0;

        for (int c = 0; c < block_size; ++c) {
            window_sum += matrix[i * cols + c];
        }
        min_score = window_sum;

        for (int c = block_size; c < cols; ++c) {
            window_sum += matrix[i * cols + c];
            window_sum -= matrix[i * cols + c - block_size];
            if (window_sum < min_score) {
                min_score = window_sum;
            }
        }

        for (int j = i + 1; j < rows; ++j) {
            long long row_score = 0;
            window_sum = 0;

            for (int c = 0; c < block_size; ++c) {
                window_sum += matrix[j * cols + c];
            }
            row_score = window_sum;

            for (int c = block_size; c < cols; ++c) {
                window_sum += matrix[j * cols + c];
                window_sum -= matrix[j * cols + c - block_size];
                if (window_sum < row_score) {
                    row_score = window_sum;
                }
            }

            if (row_score < min_score ||
                (row_score == min_score && matrix[j * cols] < matrix[min_row * cols])) {
                min_score = row_score;
                min_row = j;
            }
        }

        if (min_row != i) {
            for (int c = 0; c < cols; ++c) {
                int tmp = matrix[i * cols + c];
                matrix[i * cols + c] = matrix[min_row * cols + c];
                matrix[min_row * cols + c] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort_rows_by_min_block_sum(int *matrix, int rows, int cols, int block_size)
{
    if (matrix == 0 || rows <= 1 || cols <= 0) {
        return;
    }

    if (block_size < 1) {
        block_size = 1;
    } else if (block_size > cols) {
        block_size = cols;
    }

    for (int i = 0; i < rows - 1; ++i) {
        int min_row = i;
        long long min_score = 0;
        int *row_i = matrix + i * cols;

        {
            int64_t prefix[cols + 1];
            prefix[0] = 0;
            for (int c = 0; c < cols; ++c) {
                prefix[c + 1] = prefix[c] + (int64_t)row_i[c];
            }

            size_t win_count = (size_t)(cols - block_size + 1);
            size_t vlmax = __riscv_vsetvl_e64m1(win_count);
            vint64m1_t vmin_acc = __riscv_vmv_v_x_i64m1((int64_t)0x7fffffffffffffffLL, vlmax);

            size_t pos = 0;
            while (pos < win_count) {
                size_t vl = __riscv_vsetvl_e64m1(win_count - pos);
                vint64m1_t v_end = __riscv_vle64_v_i64m1(prefix + pos + block_size, vl);
                vint64m1_t v_start = __riscv_vle64_v_i64m1(prefix + pos, vl);
                vint64m1_t v_diff = __riscv_vsub_vv_i64m1(v_end, v_start, vl);
                vmin_acc = __riscv_vmin_vv_i64m1(vmin_acc, v_diff, vl);
                pos += vl;
            }

            vint64m1_t vinit = __riscv_vmv_v_x_i64m1((int64_t)0x7fffffffffffffffLL, vlmax);
            vint64m1_t vred = __riscv_vredmin_vs_i64m1_i64m1(vmin_acc, vinit, vlmax);
            int64_t tmp[1];
            __riscv_vse64_v_i64m1(tmp, vred, 1);
            min_score = (long long)tmp[0];
        }

        for (int j = i + 1; j < rows; ++j) {
            long long row_score = 0;
            int *row_j = matrix + j * cols;

            {
                int64_t prefix[cols + 1];
                prefix[0] = 0;
                for (int c = 0; c < cols; ++c) {
                    prefix[c + 1] = prefix[c] + (int64_t)row_j[c];
                }

                size_t win_count = (size_t)(cols - block_size + 1);
                size_t vlmax = __riscv_vsetvl_e64m1(win_count);
                vint64m1_t vmin_acc = __riscv_vmv_v_x_i64m1((int64_t)0x7fffffffffffffffLL, vlmax);

                size_t pos = 0;
                while (pos < win_count) {
                    size_t vl = __riscv_vsetvl_e64m1(win_count - pos);
                    vint64m1_t v_end = __riscv_vle64_v_i64m1(prefix + pos + block_size, vl);
                    vint64m1_t v_start = __riscv_vle64_v_i64m1(prefix + pos, vl);
                    vint64m1_t v_diff = __riscv_vsub_vv_i64m1(v_end, v_start, vl);
                    vmin_acc = __riscv_vmin_vv_i64m1(vmin_acc, v_diff, vl);
                    pos += vl;
                }

                vint64m1_t vinit = __riscv_vmv_v_x_i64m1((int64_t)0x7fffffffffffffffLL, vlmax);
                vint64m1_t vred = __riscv_vredmin_vs_i64m1_i64m1(vmin_acc, vinit, vlmax);
                int64_t tmp[1];
                __riscv_vse64_v_i64m1(tmp, vred, 1);
                row_score = (long long)tmp[0];
            }

            if (row_score < min_score ||
                (row_score == min_score && row_j[0] < matrix[min_row * cols])) {
                min_score = row_score;
                min_row = j;
            }
        }

        if (min_row != i) {
            int *row_a = matrix + i * cols;
            int *row_b = matrix + min_row * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row_a + c), vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row_b + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_a + c), vb, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_b + c), va, vl);
                c += (int)vl;
            }
        }
    }
}
