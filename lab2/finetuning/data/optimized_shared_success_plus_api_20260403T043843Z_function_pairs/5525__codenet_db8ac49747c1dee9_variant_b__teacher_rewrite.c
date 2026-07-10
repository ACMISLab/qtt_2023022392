/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5525
 * Dataset record id: teacher::codenet_db8ac49747c1dee9_variant_b::grounded_direct_v1
 * sample_id: codenet_db8ac49747c1dee9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int partition_matrix_rows_by_band_sum(float *matrix, int rows, int cols, int top, int bottom, int band_left, int band_right) {
    if (matrix == 0 || rows <= 0 || cols <= 0) return -1;

    if (top < 0) top = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (top > bottom) return -1;

    if (band_left < 0) band_left = 0;
    if (band_right >= cols) band_right = cols - 1;
    if (band_left > band_right) return -1;

    int i = top;
    int j = bottom;
    int mid_row = (top + bottom) / 2;
    float pivot = 0.0f;
    int c = band_left;
    while (c <= band_right) {
        pivot += matrix[mid_row * cols + c];
        c++;
    }

    while (1) {
        while (i <= bottom) {
            float row_sum = 0.0f;
            int k = band_left;
            while (k <= band_right) {
                row_sum += matrix[i * cols + k];
                k++;
            }
            if (row_sum >= pivot) break;
            i++;
        }

        while (j >= top) {
            float row_sum = 0.0f;
            int k = band_left;
            while (k <= band_right) {
                row_sum += matrix[j * cols + k];
                k++;
            }
            if (row_sum <= pivot) break;
            j--;
        }

        if (i >= j) return j;

        c = 0;
        while (c < cols) {
            float tmp = matrix[i * cols + c];
            matrix[i * cols + c] = matrix[j * cols + c];
            matrix[j * cols + c] = tmp;
            c++;
        }

        i++;
        j--;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_band_sum(float *matrix, int rows, int cols, int top, int bottom, int band_left, int band_right)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) return -1;

    if (top < 0) top = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (top > bottom) return -1;

    if (band_left < 0) band_left = 0;
    if (band_right >= cols) band_right = cols - 1;
    if (band_left > band_right) return -1;

    int i = top;
    int j = bottom;
    int mid_row = (top + bottom) / 2;
    float pivot = 0.0f;
    int band_len = band_right - band_left + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)band_len);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    int end_full = band_right - (int)vlmax + 1;

    {
        const float *row_ptr = matrix + mid_row * cols;
        vfloat32m1_t vacc = vzero;
        int k = band_left;
        while (k <= end_full) {
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + k, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
            k += (int)vlmax;
        }
        float tail = 0.0f;
        while (k <= band_right) {
            tail += row_ptr[k];
            k++;
        }
        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float vecsum = 0.0f;
        __riscv_vse32_v_f32m1(&vecsum, red, 1);
        pivot = vecsum + tail;
    }

    while (1) {
        while (i <= bottom) {
            const float *row_ptr = matrix + i * cols;
            vfloat32m1_t vacc = vzero;
            int k = band_left;
            while (k <= end_full) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + k, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
                k += (int)vlmax;
            }
            float tail = 0.0f;
            while (k <= band_right) {
                tail += row_ptr[k];
                k++;
            }
            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float vecsum = 0.0f;
            __riscv_vse32_v_f32m1(&vecsum, red, 1);
            float row_sum = vecsum + tail;
            if (row_sum >= pivot) break;
            i++;
        }

        while (j >= top) {
            const float *row_ptr = matrix + j * cols;
            vfloat32m1_t vacc = vzero;
            int k = band_left;
            while (k <= end_full) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + k, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
                k += (int)vlmax;
            }
            float tail = 0.0f;
            while (k <= band_right) {
                tail += row_ptr[k];
                k++;
            }
            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float vecsum = 0.0f;
            __riscv_vse32_v_f32m1(&vecsum, red, 1);
            float row_sum = vecsum + tail;
            if (row_sum <= pivot) break;
            j--;
        }

        if (i >= j) return j;

        {
            int c = 0;
            float *row_i = matrix + i * cols;
            float *row_j = matrix + j * cols;
            while (c < cols) {
                int remaining = cols - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t vi = __riscv_vle32_v_f32m1(row_i + c, vl);
                vfloat32m1_t vj = __riscv_vle32_v_f32m1(row_j + c, vl);
                __riscv_vse32_v_f32m1(row_i + c, vj, vl);
                __riscv_vse32_v_f32m1(row_j + c, vi, vl);
                c += (int)vl;
            }
        }

        i++;
        j--;
    }
}
