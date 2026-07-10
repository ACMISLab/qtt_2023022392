/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3932
 * Dataset record id: teacher::codenet_9646b5b8ff8b72e8_variant_b::grounded_direct_v1
 * sample_id: codenet_9646b5b8ff8b72e8_variant_b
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
int collect_increasing_path_histogram(const int *grid, int rows, int cols, int max_sum, unsigned long long *hist) {
    if (!grid || !hist || rows <= 0 || cols <= 0 || max_sum < 0) {
        return -1;
    }

    for (int s = 0; s <= max_sum; ++s) {
        hist[s] = 0ULL;
    }

    unsigned long long dp[rows][cols][max_sum + 1];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= max_sum; ++s) {
                dp[r][c][s] = 0ULL;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = grid[r * cols + c];
            if (v < 0 || v > max_sum) {
                continue;
            }

            if (r == 0 && c == 0) {
                dp[r][c][v] = 1ULL;
            }

            if (r > 0 && grid[(r - 1) * cols + c] < v) {
                for (int s = v; s <= max_sum; ++s) {
                    dp[r][c][s] += dp[r - 1][c][s - v];
                }
            }

            if (c > 0 && grid[r * cols + (c - 1)] < v) {
                for (int s = v; s <= max_sum; ++s) {
                    dp[r][c][s] += dp[r][c - 1][s - v];
                }
            }

            if (r > 0 && c > 0 && grid[(r - 1) * cols + (c - 1)] < v) {
                for (int s = v; s <= max_sum; ++s) {
                    dp[r][c][s] += dp[r - 1][c - 1][s - v];
                }
            }
        }
    }

    int best_sum = -1;
    unsigned long long best_count = 0ULL;
    for (int s = 0; s <= max_sum; ++s) {
        hist[s] = dp[rows - 1][cols - 1][s];
        if (hist[s] > best_count) {
            best_count = hist[s];
            best_sum = s;
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_increasing_path_histogram(const int *grid, int rows, int cols, int max_sum, unsigned long long *hist)
{
    if (!grid || !hist || rows <= 0 || cols <= 0 || max_sum < 0) {
        return -1;
    }

    const size_t span = (size_t)max_sum + 1;

    for (size_t h = 0; h < span; ) {
        size_t vl = __riscv_vsetvl_e64m1(span - h);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(hist + h), z, vl);
        h += vl;
    }

    unsigned long long dp[rows][cols][max_sum + 1];
    unsigned long long *dp_flat = &dp[0][0][0];
    const size_t total = (size_t)rows * (size_t)cols * span;

    for (size_t i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e64m1(total - i);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(dp_flat + i), z, vl);
        i += vl;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = grid[r * cols + c];
            if ((unsigned)v > (unsigned)max_sum) {
                continue;
            }

            if (r == 0 && c == 0) {
                dp[r][c][v] = 1ULL;
            }

            const unsigned long long *src_top = 0;
            const unsigned long long *src_left = 0;
            const unsigned long long *src_diag = 0;

            if (r > 0 && grid[(r - 1) * cols + c] < v) {
                src_top = &dp[r - 1][c][0];
            }
            if (c > 0 && grid[r * cols + (c - 1)] < v) {
                src_left = &dp[r][c - 1][0];
            }
            if (r > 0 && c > 0 && grid[(r - 1) * cols + (c - 1)] < v) {
                src_diag = &dp[r - 1][c - 1][0];
            }

            if (!src_top && !src_left && !src_diag) {
                continue;
            }

            unsigned long long *dst = &dp[r][c][v];
            const size_t len = span - (size_t)v;

            for (size_t k = 0; k < len; ) {
                size_t vl = __riscv_vsetvl_e64m1(len - k);
                vint64m1_t vd = __riscv_vle64_v_i64m1((const int64_t *)(dst + k), vl);

                if (src_top) {
                    vint64m1_t vs = __riscv_vle64_v_i64m1((const int64_t *)(src_top + k), vl);
                    vd = __riscv_vadd_vv_i64m1(vd, vs, vl);
                }
                if (src_left) {
                    vint64m1_t vs = __riscv_vle64_v_i64m1((const int64_t *)(src_left + k), vl);
                    vd = __riscv_vadd_vv_i64m1(vd, vs, vl);
                }
                if (src_diag) {
                    vint64m1_t vs = __riscv_vle64_v_i64m1((const int64_t *)(src_diag + k), vl);
                    vd = __riscv_vadd_vv_i64m1(vd, vs, vl);
                }

                __riscv_vse64_v_i64m1((int64_t *)(dst + k), vd, vl);
                k += vl;
            }
        }
    }

    unsigned long long *last = &dp[rows - 1][cols - 1][0];
    for (size_t t = 0; t < span; ) {
        size_t vl = __riscv_vsetvl_e64m1(span - t);
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(last + t), vl);
        __riscv_vse64_v_i64m1((int64_t *)(hist + t), v, vl);
        t += vl;
    }

    int best_sum = -1;
    unsigned long long best_count = 0ULL;
    for (int s = 0; s <= max_sum; ++s) {
        unsigned long long v = hist[s];
        if (v > best_count) {
            best_count = v;
            best_sum = s;
        }
    }

    return best_sum;
}
