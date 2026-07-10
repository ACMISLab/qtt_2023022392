/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3653
 * Dataset record id: teacher::codenet_8bf37913a87f8ab2_variant_b::grounded_direct_v1
 * sample_id: codenet_8bf37913a87f8ab2_variant_b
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
int partition_rows_and_block_reduce(int *matrix, int rows, int cols, int pivot_col, int *split_pos, int *block_sum)
{
    int r, c;
    int out = 0;

    if (!matrix || !split_pos || !block_sum || rows <= 0 || cols <= 0 || pivot_col < 0 || pivot_col >= cols) {
        return -1;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int pivot = matrix[row_base + pivot_col];
        int left_eq = 0;
        int scan_l = 0;
        int scan_r = cols - 1;
        int right_eq = cols - 1;

        while (1) {
            while (scan_l <= scan_r) {
                int v = matrix[row_base + scan_l];
                if (v > pivot) {
                    break;
                }
                if (v == pivot) {
                    int tmp = matrix[row_base + left_eq];
                    matrix[row_base + left_eq] = matrix[row_base + scan_l];
                    matrix[row_base + scan_l] = tmp;
                    ++left_eq;
                }
                ++scan_l;
            }

            while (scan_l <= scan_r) {
                int v = matrix[row_base + scan_r];
                if (v < pivot) {
                    break;
                }
                if (v == pivot) {
                    int tmp = matrix[row_base + scan_r];
                    matrix[row_base + scan_r] = matrix[row_base + right_eq];
                    matrix[row_base + right_eq] = tmp;
                    --right_eq;
                }
                --scan_r;
            }

            if (scan_l > scan_r) {
                break;
            }

            {
                int tmp = matrix[row_base + scan_l];
                matrix[row_base + scan_l] = matrix[row_base + scan_r];
                matrix[row_base + scan_r] = tmp;
            }
            ++scan_l;
            --scan_r;
        }

        {
            int move_l = left_eq < (scan_l - left_eq) ? left_eq : (scan_l - left_eq);
            int move_r = (cols - 1 - right_eq) < (right_eq - scan_r) ? (cols - 1 - right_eq) : (right_eq - scan_r);
            int k;

            for (k = 0; k < move_l; ++k) {
                int tmp = matrix[row_base + k];
                matrix[row_base + k] = matrix[row_base + (scan_l - move_l + k)];
                matrix[row_base + (scan_l - move_l + k)] = tmp;
            }

            for (k = 0; k < move_r; ++k) {
                int tmp = matrix[row_base + (scan_l + k)];
                matrix[row_base + (scan_l + k)] = matrix[row_base + (cols - move_r + k)];
                matrix[row_base + (cols - move_r + k)] = tmp;
            }

            split_pos[r] = scan_l - left_eq;
        }
    }

    for (r = 0; r + 1 < rows; r += 2) {
        for (c = 0; c + 1 < cols; c += 2) {
            int p0 = r * cols + c;
            int p1 = (r + 1) * cols + c;
            block_sum[out] = matrix[p0] + matrix[p0 + 1] + matrix[p1] + matrix[p1 + 1];
            ++out;
        }
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_and_block_reduce(int *matrix, int rows, int cols, int pivot_col, int *split_pos, int *block_sum)
{
    int r, c;
    int out = 0;

    if (!matrix || !split_pos || !block_sum || rows <= 0 || cols <= 0 || pivot_col < 0 || pivot_col >= cols) {
        return -1;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int pivot = matrix[row_base + pivot_col];
        int left_eq = 0;
        int scan_l = 0;
        int scan_r = cols - 1;
        int right_eq = cols - 1;

        while (1) {
            while (scan_l <= scan_r) {
                int v = matrix[row_base + scan_l];
                if (v > pivot) {
                    break;
                }
                if (v == pivot) {
                    int tmp = matrix[row_base + left_eq];
                    matrix[row_base + left_eq] = matrix[row_base + scan_l];
                    matrix[row_base + scan_l] = tmp;
                    ++left_eq;
                }
                ++scan_l;
            }

            while (scan_l <= scan_r) {
                int v = matrix[row_base + scan_r];
                if (v < pivot) {
                    break;
                }
                if (v == pivot) {
                    int tmp = matrix[row_base + scan_r];
                    matrix[row_base + scan_r] = matrix[row_base + right_eq];
                    matrix[row_base + right_eq] = tmp;
                    --right_eq;
                }
                --scan_r;
            }

            if (scan_l > scan_r) {
                break;
            }

            {
                int tmp = matrix[row_base + scan_l];
                matrix[row_base + scan_l] = matrix[row_base + scan_r];
                matrix[row_base + scan_r] = tmp;
            }
            ++scan_l;
            --scan_r;
        }

        {
            int move_l = left_eq < (scan_l - left_eq) ? left_eq : (scan_l - left_eq);
            int move_r = (cols - 1 - right_eq) < (right_eq - scan_r) ? (cols - 1 - right_eq) : (right_eq - scan_r);
            int k = 0;

            while (k < move_l) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(move_l - k));
                int *a = matrix + row_base + k;
                int *b = matrix + row_base + (scan_l - move_l + k);
                vint32m1_t va = __riscv_vle32_v_i32m1(a, vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1(b, vl);
                __riscv_vse32_v_i32m1(a, vb, vl);
                __riscv_vse32_v_i32m1(b, va, vl);
                k += (int)vl;
            }

            k = 0;
            while (k < move_r) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(move_r - k));
                int *a = matrix + row_base + (scan_l + k);
                int *b = matrix + row_base + (cols - move_r + k);
                vint32m1_t va = __riscv_vle32_v_i32m1(a, vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1(b, vl);
                __riscv_vse32_v_i32m1(a, vb, vl);
                __riscv_vse32_v_i32m1(b, va, vl);
                k += (int)vl;
            }

            split_pos[r] = scan_l - left_eq;
        }
    }

    ptrdiff_t col_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
    for (r = 0; r + 1 < rows; r += 2) {
        const int *row0 = matrix + r * cols;
        const int *row1 = matrix + (r + 1) * cols;
        int blocks = cols >> 1;

        int b = 0;
        while (b < blocks) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(blocks - b));
            const int *p0 = row0 + (b << 1);
            const int *p1 = row1 + (b << 1);

            vint32m1_t a0 = __riscv_vlse32_v_i32m1((const int32_t *)p0, col_stride, vl);
            vint32m1_t a1 = __riscv_vlse32_v_i32m1((const int32_t *)(p0 + 1), col_stride, vl);
            vint32m1_t b0 = __riscv_vlse32_v_i32m1((const int32_t *)p1, col_stride, vl);
            vint32m1_t b1 = __riscv_vlse32_v_i32m1((const int32_t *)(p1 + 1), col_stride, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, a1, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(b0, b1, vl);
            vint32m1_t s = __riscv_vadd_vv_i32m1(s0, s1, vl);
            __riscv_vse32_v_i32m1(block_sum + out, s, vl);

            out += (int)vl;
            b += (int)vl;
        }
    }

    return out;
}
