/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3693
 * Dataset record id: teacher::codenet_8d53ac5f5b9d71e1_variant_b::grounded_direct_v1
 * sample_id: codenet_8d53ac5f5b9d71e1_variant_b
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
int find_in_sorted_matrix_blockwise(const int *matrix, int rows, int cols, int key, int *out_row, int *out_col) {
    int block_front = 0;
    int block_size = (rows > 0 && cols > 0) ? 1 : 0;

    while (block_front != block_size) {
        int probe_row = block_size - 1;
        int row_last = *(matrix + probe_row * cols + (cols - 1));
        if (row_last < key) {
            block_front = block_size;
            if (block_size * 2 - 1 < rows) {
                block_size *= 2;
            } else {
                block_size = rows;
            }
            continue;
        }
        break;
    }

    if (block_front == block_size) {
        return 0;
    }

    {
        int left = block_front;
        int right = block_size;

        while (left < right) {
            int mid = left + (right - left) / 2;
            int mid_last = *(matrix + mid * cols + (cols - 1));
            if (mid_last < key) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        if (left >= rows) {
            return 0;
        }

        {
            int row = left;
            int c_left = 0;
            int c_right = cols;
            const int *row_ptr = matrix + row * cols;

            while (c_left < c_right) {
                int c_mid = c_left + (c_right - c_left) / 2;
                int v = *(row_ptr + c_mid);
                if (v < key) {
                    c_left = c_mid + 1;
                } else {
                    c_right = c_mid;
                }
            }

            if (c_left < cols && *(row_ptr + c_left) == key) {
                if (out_row) {
                    *out_row = row;
                }
                if (out_col) {
                    *out_col = c_left;
                }
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_in_sorted_matrix_blockwise(const int *matrix, int rows, int cols, int key, int *out_row, int *out_col)
{
    int block_front = 0;
    int block_size = (rows > 0 && cols > 0) ? 1 : 0;

    while (block_front != block_size) {
        int probe_row = block_size - 1;
        int row_last = *(matrix + probe_row * cols + (cols - 1));
        if (row_last < key) {
            block_front = block_size;
            if (block_size * 2 - 1 < rows) {
                block_size *= 2;
            } else {
                block_size = rows;
            }
            continue;
        }
        break;
    }

    if (block_front == block_size) {
        return 0;
    }

    {
        int left = block_front;
        int right = block_size;

        while (left < right) {
            int mid = left + (right - left) / 2;
            int mid_last = *(matrix + mid * cols + (cols - 1));
            if (mid_last < key) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        if (left >= rows) {
            return 0;
        }

        {
            int row = left;
            const int *row_ptr = matrix + row * cols;
            int c = 0;

            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, key, vl);
                long pos = __riscv_vfirst_m_b32(m_ge, vl);
                if (pos >= 0) {
                    int col = c + (int)pos;
                    if (*(row_ptr + col) == key) {
                        if (out_row) {
                            *out_row = row;
                        }
                        if (out_col) {
                            *out_col = col;
                        }
                        return 1;
                    }
                    return 0;
                }

                c += (int)vl;
            }
        }
    }

    return 0;
}
