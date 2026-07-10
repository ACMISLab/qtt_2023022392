/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7095
 * Dataset record id: teacher::codenet_cbc527d719cacb2d_variant_b::grounded_direct_v1
 * sample_id: codenet_cbc527d719cacb2d_variant_b
 * split: val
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
int count_target_k_sums_in_neighborhoods(const int *grid, int rows, int cols, int win_h, int win_w, int k, int target)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || k <= 0) {
        return 0;
    }

    int cells = win_h * win_w;
    if (cells <= 0 || cells > 64 || k > cells || win_h > rows || win_w > cols) {
        return 0;
    }

    int values[64];
    int picks[64];
    int hits = 0;

    for (int top = 0; top + win_h <= rows; ++top) {
        for (int left = 0; left + win_w <= cols; ++left) {
            int count = 0;
            for (int r = 0; r < win_h; ++r) {
                int base = (top + r) * cols + left;
                for (int c = 0; c < win_w; ++c) {
                    values[count++] = grid[base + c];
                }
            }

            int level = 0;
            int sum = 0;
            picks[0] = 0;

            while (level >= 0) {
                int min_needed = k - level;
                if (picks[level] > count - min_needed) {
                    --level;
                    if (level >= 0) {
                        sum -= values[picks[level]];
                        ++picks[level];
                    }
                    continue;
                }

                sum += values[picks[level]];
                if (level == k - 1) {
                    if (sum == target) {
                        ++hits;
                    }
                    sum -= values[picks[level]];
                    ++picks[level];
                } else {
                    ++level;
                    picks[level] = picks[level - 1] + 1;
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_k_sums_in_neighborhoods(const int *grid, int rows, int cols, int win_h, int win_w, int k, int target)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || k <= 0) {
        return 0;
    }

    int cells = win_h * win_w;
    if (cells <= 0 || cells > 64 || k > cells || win_h > rows || win_w > cols) {
        return 0;
    }

    int values[64];
    int picks[64];
    int hits = 0;

    for (int top = 0; top + win_h <= rows; ++top) {
        for (int left = 0; left + win_w <= cols; ++left) {
            int count = 0;
            for (int r = 0; r < win_h; ++r) {
                int base = (top + r) * cols + left;
                const int *g = grid + base;
                int c = 0;
                while (c < win_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(win_w - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(g + c), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(values + count), v, vl);
                    c += (int)vl;
                    count += (int)vl;
                }
            }

            int level = 0;
            int sum = 0;
            picks[0] = 0;

            while (level >= 0) {
                int min_needed = k - level;
                if (picks[level] > count - min_needed) {
                    --level;
                    if (level >= 0) {
                        sum -= values[picks[level]];
                        ++picks[level];
                    }
                    continue;
                }

                sum += values[picks[level]];
                if (level == k - 1) {
                    if (sum == target) {
                        ++hits;
                    }
                    sum -= values[picks[level]];
                    ++picks[level];
                } else {
                    ++level;
                    picks[level] = picks[level - 1] + 1;
                }
            }
        }
    }

    return hits;
}
