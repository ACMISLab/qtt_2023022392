/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4930
 * Dataset record id: teacher::codenet_c0f4e8ba71404836_variant_b::grounded_direct_v1
 * sample_id: codenet_c0f4e8ba71404836_variant_b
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
int accumulate_local_prefix_2d(const int *mat, int rows, int cols, int target_row, int target_col, int radius) {
    if (mat == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }
    if (target_row < 0) {
        return 0;
    }
    if (target_row >= rows) {
        target_row = rows - 1;
    }
    if (target_col < 0) {
        target_col = 0;
    }
    if (target_col >= cols) {
        target_col = cols - 1;
    }

    int total = 0;

    for (int r = 0; r < target_row; ++r) {
        int left = target_col - radius;
        int right = target_col + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= cols) {
            right = cols - 1;
        }

        const int *row_ptr = mat + r * cols;
        for (int c = left; c <= right; ++c) {
            total += row_ptr[c];
        }
    }

    int final_left = target_col - radius;
    if (final_left < 0) {
        final_left = 0;
    }

    const int *final_row_ptr = mat + target_row * cols;
    for (int c = final_left; c <= target_col; ++c) {
        total += final_row_ptr[c];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_local_prefix_2d(const int *mat, int rows, int cols, int target_row, int target_col, int radius)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }
    if (target_row < 0) {
        return 0;
    }
    if (target_row >= rows) {
        target_row = rows - 1;
    }
    if (target_col < 0) {
        target_col = 0;
    }
    if (target_col >= cols) {
        target_col = cols - 1;
    }

    int left = target_col - radius;
    int right = target_col + radius;
    if (left < 0) left = 0;
    if (right >= cols) right = cols - 1;

    int span = right - left + 1;
    if (span <= 0) return 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int r = 0; r < target_row; ++r) {
        const int32_t *row_ptr = (const int32_t *)(mat + r * cols + left);
        int len = span;
        while (len > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)len);
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            row_ptr += vl;
            len -= (int)vl;
        }
    }

    int final_left = target_col - radius;
    if (final_left < 0) {
        final_left = 0;
    }

    int final_len = target_col - final_left + 1;
    if (final_len > 0) {
        const int32_t *final_row_ptr = (const int32_t *)(mat + target_row * cols + final_left);
        int len = final_len;
        while (len > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)len);
            vint32m1_t v = __riscv_vle32_v_i32m1(final_row_ptr, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            final_row_ptr += vl;
            len -= (int)vl;
        }
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
