/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2143
 * Dataset record id: teacher::codenet_4dbdf8c008bdf8d0_variant_b::grounded_direct_v1
 * sample_id: codenet_4dbdf8c008bdf8d0_variant_b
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
int dfs_select_neighborhoods(const int *matrix, int rows, int cols,
                             int prev_index, int depth, int max_depth,
                             int sum_limit, int current_sum,
                             int *best_sum, int *path, int *best_path) {
    if (!matrix || !best_sum || !path || !best_path || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (current_sum > sum_limit || depth > max_depth) {
        return 0;
    }

    if (current_sum > *best_sum) {
        *best_sum = current_sum;
        for (int i = 0; i < depth; ++i) {
            best_path[i] = path[i];
        }
    }

    if (depth == max_depth) {
        return 1;
    }

    int count = 0;
    int cell_count = rows * cols;

    for (int idx = prev_index + 1; idx < cell_count; ++idx) {
        int r = idx / cols;
        int c = idx % cols;
        int neighborhood_sum = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            int row_offset = nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                neighborhood_sum += matrix[row_offset + nc];
            }
        }

        if (current_sum + neighborhood_sum > sum_limit) {
            continue;
        }

        path[depth] = idx;
        count += dfs_select_neighborhoods(
            matrix, rows, cols,
            idx, depth + 1, max_depth,
            sum_limit, current_sum + neighborhood_sum,
            best_sum, path, best_path
        );
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs_select_neighborhoods(const int *matrix, int rows, int cols, int prev_index, int depth, int max_depth, int sum_limit, int current_sum, int *best_sum, int *path, int *best_path)
{
    if (!matrix || !best_sum || !path || !best_path || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (current_sum > sum_limit || depth > max_depth) {
        return 0;
    }

    if (current_sum > *best_sum) {
        *best_sum = current_sum;
        int i = 0;
        while (i < depth) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(depth - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(path + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(best_path + i), v, vl);
            i += (int)vl;
        }
    }

    if (depth == max_depth) {
        return 1;
    }

    int count = 0;
    int cell_count = rows * cols;

    for (int idx = prev_index + 1; idx < cell_count; ++idx) {
        int r = idx / cols;
        int c = idx % cols;
        int left = c > 0 ? c - 1 : c;
        int right = (c + 1 < cols) ? (c + 1) : c;
        size_t vl = __riscv_vsetvl_e32m1((size_t)(right - left + 1));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if ((unsigned)nr >= (unsigned)rows) {
                continue;
            }
            const int32_t *p = (const int32_t *)(matrix + nr * cols + left);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, 1), vl);
        int neighborhood_sum = __riscv_vmv_x_s_i32m1_i32(red);

        if (current_sum + neighborhood_sum > sum_limit) {
            continue;
        }

        path[depth] = idx;
        count += dfs_select_neighborhoods(
            matrix, rows, cols,
            idx, depth + 1, max_depth,
            sum_limit, current_sum + neighborhood_sum,
            best_sum, path, best_path
        );
    }

    return count;
}
