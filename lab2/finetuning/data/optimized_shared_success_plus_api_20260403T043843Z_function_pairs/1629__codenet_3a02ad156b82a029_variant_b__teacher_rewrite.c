/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1629
 * Dataset record id: teacher::codenet_3a02ad156b82a029_variant_b::grounded_direct_v1
 * sample_id: codenet_3a02ad156b82a029_variant_b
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
int count_window_pick_sets(const int *matrix, int rows, int cols, int stride,
                           int block_h, int block_w, int n, int s) {
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0 || n < 0) {
        return 0;
    }

    int cells = block_h * block_w;
    if (cells > 10 || n > cells || block_h > rows || block_w > cols) {
        return 0;
    }

    int ans = 0;
    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            int values[10];
            int idx = 0;
            int all_nonneg = 1;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (top + r) * stride + left;
                for (int c = 0; c < block_w; ++c) {
                    int v = row_ptr[c];
                    values[idx++] = v;
                    if (v < 0) {
                        all_nonneg = 0;
                    }
                }
            }

            int subset_count = 1 << cells;
            for (int mask = 0; mask < subset_count; ++mask) {
                int used = 0;
                int sum = 0;

                for (int i = 0; i < cells; ++i) {
                    if ((mask >> i) & 1) {
                        sum += values[i];
                        ++used;
                        if (used > n || (all_nonneg && sum > s)) {
                            break;
                        }
                    }
                }

                if (used == n && sum <= s) {
                    ++ans;
                }
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_window_pick_sets(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int n, int s)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0 || n < 0) {
        return 0;
    }

    int cells = block_h * block_w;
    if (cells > 10 || n > cells || block_h > rows || block_w > cols) {
        return 0;
    }

    int ans = 0;
    int values[10];
    int sum[1024];
    int used[1024];

    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            int idx = 0;
            int all_nonneg = 1;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (top + r) * stride + left;
                for (int c = 0; c < block_w; ++c) {
                    int v = row_ptr[c];
                    values[idx++] = v;
                    if (v < 0) {
                        all_nonneg = 0;
                    }
                }
            }

            if (all_nonneg && s < 0) {
                continue;
            }

            int subset_count = 1 << cells;

            sum[0] = 0;
            used[0] = 0;

            for (int i = 0; i < cells; ++i) {
                int step = 1 << i;
                int32_t addv = (int32_t)values[i];

                for (int j = 0; j < step; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(step - j));

                    vint32m1_t v_sum = __riscv_vle32_v_i32m1((const int32_t *)(sum + j), vl);
                    vint32m1_t v_sum2 = __riscv_vadd_vx_i32m1(v_sum, addv, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(sum + step + j), v_sum2, vl);

                    vint32m1_t v_used = __riscv_vle32_v_i32m1((const int32_t *)(used + j), vl);
                    vint32m1_t v_used2 = __riscv_vadd_vx_i32m1(v_used, 1, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(used + step + j), v_used2, vl);

                    j += (int)vl;
                }
            }

            for (int mask = 0; mask < subset_count; ++mask) {
                if (used[mask] == n && sum[mask] <= s) {
                    ++ans;
                }
            }
        }
    }

    return ans;
}
