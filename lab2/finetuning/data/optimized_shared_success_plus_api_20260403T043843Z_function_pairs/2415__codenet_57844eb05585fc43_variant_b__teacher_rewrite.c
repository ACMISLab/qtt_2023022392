/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2415
 * Dataset record id: teacher::codenet_57844eb05585fc43_variant_b::grounded_direct_v1
 * sample_id: codenet_57844eb05585fc43_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int partition_matrix_rows_by_sum(float *matrix, int rows, int cols, int pivot_row, int *less_rows, int *equal_rows)
{
    int c;
    int left, scan, right;
    float pivot_sum = 0.0f;
    const float eps = 1e-6f;

    if (!matrix || rows <= 0 || cols <= 0 || pivot_row < 0 || pivot_row >= rows) {
        if (less_rows) {
            *less_rows = 0;
        }
        if (equal_rows) {
            *equal_rows = 0;
        }
        return -1;
    }

    for (c = 0; c < cols; ++c) {
        pivot_sum += matrix[pivot_row * cols + c];
    }

    left = 0;
    scan = 0;
    right = rows - 1;

    while (scan <= right) {
        int scan_base = scan * cols;
        float row_sum = 0.0f;
        float diff;

        for (c = 0; c < cols; ++c) {
            row_sum += matrix[scan_base + c];
        }

        diff = row_sum - pivot_sum;
        if (diff < -eps) {
            if (left != scan) {
                int left_base = left * cols;
                for (c = 0; c < cols; ++c) {
                    float tmp = matrix[left_base + c];
                    matrix[left_base + c] = matrix[scan_base + c];
                    matrix[scan_base + c] = tmp;
                }
            }
            ++left;
            ++scan;
        } else if (diff > eps) {
            int right_base = right * cols;
            for (c = 0; c < cols; ++c) {
                float tmp = matrix[scan_base + c];
                matrix[scan_base + c] = matrix[right_base + c];
                matrix[right_base + c] = tmp;
            }
            --right;
        } else {
            ++scan;
        }
    }

    if (less_rows) {
        *less_rows = left;
    }
    if (equal_rows) {
        *equal_rows = (right >= left) ? (right - left + 1) : 0;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_sum(float *matrix, int rows, int cols, int pivot_row, int *less_rows, int *equal_rows)
{
    int left, scan, right;
    float pivot_sum = 0.0f;
    const float eps = 1e-6f;

    if (!matrix || rows <= 0 || cols <= 0 || pivot_row < 0 || pivot_row >= rows) {
        if (less_rows) {
            *less_rows = 0;
        }
        if (equal_rows) {
            *equal_rows = 0;
        }
        return -1;
    }

    {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)cols);
        int pivot_base = pivot_row * cols;
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

        int offset = 0;
        for (; offset + (int)vl <= cols; offset += (int)vl) {
            vfloat32m1_t v = __riscv_vle32_v_f32m1(matrix + pivot_base + offset, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
        }

        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl);
        pivot_sum = __riscv_vfmv_f_s_f32m1_f32(red);
        for (; offset < cols; ++offset) {
            pivot_sum += matrix[pivot_base + offset];
        }
    }

    left = 0;
    scan = 0;
    right = rows - 1;

    const size_t vl_cols = __riscv_vsetvl_e32m1((size_t)cols);

    while (scan <= right) {
        int scan_base = scan * cols;
        float row_sum = 0.0f;
        float diff;

        {
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl_cols);
            int offset = 0;
            for (; offset + (int)vl_cols <= cols; offset += (int)vl_cols) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(matrix + scan_base + offset, vl_cols);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl_cols);
            }

            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl_cols);
            row_sum = __riscv_vfmv_f_s_f32m1_f32(red);
            for (; offset < cols; ++offset) {
                row_sum += matrix[scan_base + offset];
            }
        }

        diff = row_sum - pivot_sum;
        if (diff < -eps) {
            if (left != scan) {
                int left_base = left * cols;
                int offset = 0;
                int remaining = cols;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(matrix + left_base + offset, vl);
                    vfloat32m1_t v_scan = __riscv_vle32_v_f32m1(matrix + scan_base + offset, vl);
                    __riscv_vse32_v_f32m1(matrix + left_base + offset, v_scan, vl);
                    __riscv_vse32_v_f32m1(matrix + scan_base + offset, v_left, vl);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
            }
            ++left;
            ++scan;
        } else if (diff > eps) {
            int right_base = right * cols;
            int offset = 0;
            int remaining = cols;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v_scan = __riscv_vle32_v_f32m1(matrix + scan_base + offset, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(matrix + right_base + offset, vl);
                __riscv_vse32_v_f32m1(matrix + scan_base + offset, v_right, vl);
                __riscv_vse32_v_f32m1(matrix + right_base + offset, v_scan, vl);
                offset += (int)vl;
                remaining -= (int)vl;
            }
            --right;
        } else {
            ++scan;
        }
    }

    if (less_rows) {
        *less_rows = left;
    }
    if (equal_rows) {
        *equal_rows = (right >= left) ? (right - left + 1) : 0;
    }

    return 0;
}
