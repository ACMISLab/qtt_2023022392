/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6820
 * Dataset record id: teacher::codenet_5ae21f3356b25e8b_variant_b::grounded_direct_v1
 * sample_id: codenet_5ae21f3356b25e8b_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
void update_block_sum_pyramid(double *levels_data,
                              const int *level_offsets,
                              const int *level_rows,
                              const int *level_cols,
                              int level_count,
                              int row,
                              int col,
                              double new_value) {
    if (!levels_data || !level_offsets || !level_rows || !level_cols || level_count <= 0) {
        return;
    }
    if (row < 0 || col < 0 || row >= level_rows[0] || col >= level_cols[0]) {
        return;
    }

    int level = 0;
    int r = row;
    int c = col;

    levels_data[level_offsets[0] + r * level_cols[0] + c] = new_value;

    while (level + 1 < level_count) {
        int child_base = level_offsets[level];
        int child_h = level_rows[level];
        int child_w = level_cols[level];

        int parent_base = level_offsets[level + 1];
        int parent_w = level_cols[level + 1];

        int pr = r / 2;
        int pc = c / 2;
        int r0 = pr * 2;
        int c0 = pc * 2;

        double sum = levels_data[child_base + r0 * child_w + c0];

        if (c0 + 1 < child_w) {
            sum += levels_data[child_base + r0 * child_w + (c0 + 1)];
        }
        if (r0 + 1 < child_h) {
            sum += levels_data[child_base + (r0 + 1) * child_w + c0];
            if (c0 + 1 < child_w) {
                sum += levels_data[child_base + (r0 + 1) * child_w + (c0 + 1)];
            }
        }

        levels_data[parent_base + pr * parent_w + pc] = sum;

        r = pr;
        c = pc;
        level++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_block_sum_pyramid(double *levels_data, const int *level_offsets, const int *level_rows, const int *level_cols, int level_count, int row, int col, double new_value)
{
    if (!levels_data || !level_offsets || !level_rows || !level_cols || level_count <= 0) {
        return;
    }
    if (row < 0 || col < 0 || row >= level_rows[0] || col >= level_cols[0]) {
        return;
    }

    int level = 0;
    int r = row;
    int c = col;

    levels_data[level_offsets[0] + r * level_cols[0] + c] = new_value;

    while (level + 1 < level_count) {
        int child_base = level_offsets[level];
        int child_h = level_rows[level];
        int child_w = level_cols[level];

        int parent_base = level_offsets[level + 1];
        int parent_w = level_cols[level + 1];

        int pr = r / 2;
        int pc = c / 2;
        int r0 = pr * 2;
        int c0 = pc * 2;

        const int width = (c0 + 1 < child_w) ? 2 : 1;
        const size_t vl = __riscv_vsetvl_e64m1((size_t)width);

        const double *row_ptr0 = levels_data + child_base + r0 * child_w + c0;
        vfloat64m1_t vacc = __riscv_vle64_v_f64m1(row_ptr0, vl);

        if (r0 + 1 < child_h) {
            const double *row_ptr1 = levels_data + child_base + (r0 + 1) * child_w + c0;
            vfloat64m1_t v1 = __riscv_vle64_v_f64m1(row_ptr1, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, v1, vl);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        double sum = 0.0;
        __riscv_vse64_v_f64m1(&sum, vred, 1);

        levels_data[parent_base + pr * parent_w + pc] = sum;

        r = pr;
        c = pc;
        level++;
    }
}
