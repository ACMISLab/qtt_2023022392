/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1716
 * Dataset record id: teacher::codenet_3d2c9dda8c828b2a_variant_b::grounded_direct_v1
 * sample_id: codenet_3d2c9dda8c828b2a_variant_b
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
int count_unique_column_target_sum(const int *matrix, int rows, int cols, int target) {
    int used[64] = {0};
    int chosen_col[64] = {0};
    int next_col[65] = {0};
    int partial_sum[65] = {0};
    int depth = 0;
    int ways = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) return 0;
    if (rows > cols || rows > 64 || cols > 64) return 0;

    while (depth >= 0) {
        if (depth == rows) {
            if (partial_sum[depth] == target) ++ways;
            --depth;
            if (depth >= 0) used[chosen_col[depth]] = 0;
            continue;
        }

        int advanced = 0;
        for (int c = next_col[depth]; c < cols; ++c) {
            if (used[c]) continue;
            used[c] = 1;
            chosen_col[depth] = c;
            next_col[depth] = c + 1;
            partial_sum[depth + 1] = partial_sum[depth] + matrix[depth * cols + c];
            ++depth;
            next_col[depth] = 0;
            advanced = 1;
            break;
        }

        if (!advanced) {
            next_col[depth] = 0;
            --depth;
            if (depth >= 0) used[chosen_col[depth]] = 0;
        }
    }

    return ways;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_unique_column_target_sum(const int *matrix, int rows, int cols, int target)
{
    int used[64] = {0};
    int chosen_col[64] = {0};
    int next_col[65] = {0};
    int partial_sum[65] = {0};
    int depth = 0;
    int ways = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) return 0;
    if (rows > cols || rows > 64 || cols > 64) return 0;

    while (depth >= 0) {
        if (depth == rows) {
            if (partial_sum[depth] == target) ++ways;
            --depth;
            if (depth >= 0) used[chosen_col[depth]] = 0;
            continue;
        }

        int advanced = 0;
        int c = next_col[depth];
        const int *row = matrix + (long)depth * (long)cols;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vused = __riscv_vle32_v_i32m1((const int32_t *)&used[c], vl);
            vbool32_t m_unused = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
            long first = __riscv_vfirst_m_b32(m_unused, vl);
            if (first < 0) {
                c += (int)vl;
                continue;
            }

            int i = c + (int)first;
            used[i] = 1;
            chosen_col[depth] = i;
            next_col[depth] = i + 1;
            partial_sum[depth + 1] = partial_sum[depth] + row[i];
            ++depth;
            next_col[depth] = 0;
            advanced = 1;
            break;
        }

        if (!advanced) {
            next_col[depth] = 0;
            --depth;
            if (depth >= 0) used[chosen_col[depth]] = 0;
        }
    }

    return ways;
}
