/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4439
 * Dataset record id: teacher::codenet_abb04be3bb450101_variant_b::grounded_direct_v1
 * sample_id: codenet_abb04be3bb450101_variant_b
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
void reorder_rows_by_diagonal_band(int *matrix, int rows, int cols, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (radius < 0) {
        radius = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int pivot_col = (r < cols) ? r : (cols - 1);
        int left = pivot_col - radius;
        int right = pivot_col + radius;
        int score_r = 0;

        if (left < 0) {
            left = 0;
        }
        if (right >= cols) {
            right = cols - 1;
        }

        for (int c = left; c <= right; ++c) {
            score_r += matrix[r * cols + c];
        }

        for (int s = r + 1; s < rows; ++s) {
            int pivot_s = (s < cols) ? s : (cols - 1);
            int left_s = pivot_s - radius;
            int right_s = pivot_s + radius;
            int score_s = 0;

            if (left_s < 0) {
                left_s = 0;
            }
            if (right_s >= cols) {
                right_s = cols - 1;
            }

            for (int c = left_s; c <= right_s; ++c) {
                score_s += matrix[s * cols + c];
            }

            if (score_s <= score_r) {
                continue;
            }

            for (int c = 0; c < cols; ++c) {
                int tmp = matrix[r * cols + c];
                matrix[r * cols + c] = matrix[s * cols + c];
                matrix[s * cols + c] = tmp;
            }

            score_r = score_s;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_rows_by_diagonal_band(int *matrix, int rows, int cols, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (radius < 0) {
        radius = 0;
    }

    const size_t vlmax_e32 = __riscv_vsetvlmax_e32m1();

    for (int r = 0; r < rows; ++r) {
        int pivot_col = (r < cols) ? r : (cols - 1);
        int left = pivot_col - radius;
        int right = pivot_col + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= cols) {
            right = cols - 1;
        }

        int score_r = 0;
        {
            const int band_len_r = right - left + 1;
            size_t offset_r = 0;
            vint64m2_t vacc_r = __riscv_vmv_v_x_i64m2(0, vlmax_e32);
            const int *ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)cols + left;

            while (offset_r < (size_t)band_len_r) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)band_len_r - offset_r);
                vint32m1_t v = __riscv_vle32_v_i32m1(ptr + (ptrdiff_t)offset_r, vl);
                vacc_r = __riscv_vadd_vv_i64m2(vacc_r, __riscv_vsext_vf2_i64m2(v, vl), vl);
                offset_r += vl;
            }

            vint64m1_t red_r = __riscv_vredsum_vs_i64m2_i64m1(vacc_r, __riscv_vmv_v_x_i64m1(0, 1), vlmax_e32);
            score_r = (int)__riscv_vmv_x_s_i64m1_i64(red_r);
        }

        for (int s = r + 1; s < rows; ++s) {
            int pivot_s = (s < cols) ? s : (cols - 1);
            int left_s = pivot_s - radius;
            int right_s = pivot_s + radius;
            if (left_s < 0) {
                left_s = 0;
            }
            if (right_s >= cols) {
                right_s = cols - 1;
            }

            int score_s = 0;
            {
                const int band_len_s = right_s - left_s + 1;
                size_t offset_s = 0;
                vint64m2_t vacc_s = __riscv_vmv_v_x_i64m2(0, vlmax_e32);
                const int *ptr = matrix + (ptrdiff_t)s * (ptrdiff_t)cols + left_s;

                while (offset_s < (size_t)band_len_s) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)band_len_s - offset_s);
                    vint32m1_t v = __riscv_vle32_v_i32m1(ptr + (ptrdiff_t)offset_s, vl);
                    vacc_s = __riscv_vadd_vv_i64m2(vacc_s, __riscv_vsext_vf2_i64m2(v, vl), vl);
                    offset_s += vl;
                }

                vint64m1_t red_s = __riscv_vredsum_vs_i64m2_i64m1(vacc_s, __riscv_vmv_v_x_i64m1(0, 1), vlmax_e32);
                score_s = (int)__riscv_vmv_x_s_i64m1_i64(red_s);
            }

            if (score_s <= score_r) {
                continue;
            }

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                int *row_r_ptr = matrix + r * cols + c;
                int *row_s_ptr = matrix + s * cols + c;
                vint32m1_t vr = __riscv_vle32_v_i32m1(row_r_ptr, vl);
                vint32m1_t vs = __riscv_vle32_v_i32m1(row_s_ptr, vl);
                __riscv_vse32_v_i32m1(row_r_ptr, vs, vl);
                __riscv_vse32_v_i32m1(row_s_ptr, vr, vl);
                c += (int)vl;
            }

            score_r = score_s;
        }
    }
}
