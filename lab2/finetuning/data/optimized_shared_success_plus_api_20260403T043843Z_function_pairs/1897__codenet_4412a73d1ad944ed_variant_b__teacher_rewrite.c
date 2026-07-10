/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1897
 * Dataset record id: teacher::codenet_4412a73d1ad944ed_variant_b::grounded_direct_v1
 * sample_id: codenet_4412a73d1ad944ed_variant_b
 * split: train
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
void update_block_sums(float *pyramid, const int *level_offsets, int n, int level_count, int row, int col, float value) {
    if (pyramid == 0 || level_offsets == 0 || n <= 0 || level_count <= 0) return;
    if (row < 0 || col < 0 || row >= n || col >= n) return;

    int level = 0;
    int size = n;
    float *curr = pyramid + level_offsets[0];
    curr[row * size + col] = value;

    while (level + 1 < level_count && size > 1) {
        int parent_row = row >> 1;
        int parent_col = col >> 1;
        int parent_size = (size + 1) >> 1;
        int r0 = parent_row << 1;
        int c0 = parent_col << 1;
        float sum = 0.0f;

        curr = pyramid + level_offsets[level];
        if (r0 < size && c0 < size) sum += curr[r0 * size + c0];
        if (r0 < size && c0 + 1 < size) sum += curr[r0 * size + (c0 + 1)];
        if (r0 + 1 < size && c0 < size) sum += curr[(r0 + 1) * size + c0];
        if (r0 + 1 < size && c0 + 1 < size) sum += curr[(r0 + 1) * size + (c0 + 1)];

        pyramid[level_offsets[level + 1] + parent_row * parent_size + parent_col] = sum;

        row = parent_row;
        col = parent_col;
        size = parent_size;
        level++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_block_sums(float *pyramid, const int *level_offsets, int n, int level_count, int row, int col, float value)
{
    if (pyramid == 0 || level_offsets == 0 || n <= 0 || level_count <= 0) return;
    if (row < 0 || col < 0 || row >= n || col >= n) return;

    int level = 0;
    int size = n;
    float *curr = pyramid + level_offsets[0];
    curr[row * size + col] = value;

    while (level + 1 < level_count && size > 1) {
        int parent_row = row >> 1;
        int parent_col = col >> 1;
        int parent_size = (size + 1) >> 1;
        int r0 = parent_row << 1;
        int c0 = parent_col << 1;

        curr = pyramid + level_offsets[level];

        float sum = 0.0f;
        int cols = size - c0;
        if (cols > 2) cols = 2;

        if (cols == 2) {
            const size_t vl = 2;
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            vfloat32m1_t v0 = __riscv_vle32_v_f32m1(curr + r0 * size + c0, vl);
            vfloat32m1_t rsum0 = __riscv_vfredusum_vs_f32m1_f32m1(v0, vzero, vl);
            sum += __riscv_vfmv_f_s_f32m1_f32(rsum0);

            if (r0 + 1 < size) {
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(curr + (r0 + 1) * size + c0, vl);
                vfloat32m1_t rsum1 = __riscv_vfredusum_vs_f32m1_f32m1(v1, vzero, vl);
                sum += __riscv_vfmv_f_s_f32m1_f32(rsum1);
            }
        } else {
            sum += curr[r0 * size + c0];
            if (r0 + 1 < size) {
                sum += curr[(r0 + 1) * size + c0];
            }
        }

        pyramid[level_offsets[level + 1] + parent_row * parent_size + parent_col] = sum;

        row = parent_row;
        col = parent_col;
        size = parent_size;
        level++;
    }
}
