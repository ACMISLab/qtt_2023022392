/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2019
 * Dataset record id: teacher::codenet_492582ecace74cee_variant_b::grounded_direct_v1
 * sample_id: codenet_492582ecace74cee_variant_b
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
int find_max_neighborhood_sum(const int *grid, int rows, int cols, int radius, int *out_row, int *out_col) {
    if (out_row) *out_row = -1;
    if (out_col) *out_col = -1;
    if (!grid || rows <= 0 || cols <= 0 || radius < 0) return 0;

    int best_sum = 0;
    int best_r = 0;
    int best_c = 0;
    int initialized = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int sum = 0;
            for (int i = r0; i <= r1; ++i) {
                const int *row_ptr = grid + i * cols;
                for (int j = c0; j <= c1; ++j) {
                    sum += row_ptr[j];
                }
            }

            if (!initialized || sum > best_sum) {
                best_sum = sum;
                best_r = r;
                best_c = c;
                initialized = 1;
            }
        }
    }

    if (out_row) *out_row = best_r;
    if (out_col) *out_col = best_c;
    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_neighborhood_sum(const int *grid, int rows, int cols, int radius, int *out_row, int *out_col)
{
    if (out_row) *out_row = -1;
    if (out_col) *out_col = -1;
    if (!grid || rows <= 0 || cols <= 0 || radius < 0) return 0;

    int best_sum = 0;
    int best_r = 0;
    int best_c = 0;
    int initialized = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            const int width = c1 - c0 + 1;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int i = r0; i <= r1; ++i) {
                const int32_t *row_ptr = (const int32_t *)(grid + i * cols + c0);
                int remaining = width;
                int offset = 0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    const vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + offset, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    remaining -= (int)vl;
                    offset += (int)vl;
                }
            }

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            const int sum = __riscv_vmv_x_s_i32m1_i32(red);

            if (!initialized || sum > best_sum) {
                best_sum = sum;
                best_r = r;
                best_c = c;
                initialized = 1;
            }
        }
    }

    if (out_row) *out_row = best_r;
    if (out_col) *out_col = best_c;
    return best_sum;
}
