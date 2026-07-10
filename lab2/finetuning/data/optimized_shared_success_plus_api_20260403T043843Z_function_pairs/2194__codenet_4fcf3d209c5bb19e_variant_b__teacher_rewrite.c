/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2194
 * Dataset record id: teacher::codenet_4fcf3d209c5bb19e_variant_b::grounded_direct_v1
 * sample_id: codenet_4fcf3d209c5bb19e_variant_b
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
long long matrix_neighborhood_double_block_score(int rows, int cols, const int grid[rows][cols], int radius, int block_width, long long row_best[rows]) {
    const long long NEG_INF = -(1LL << 60);

    if (rows <= 0 || cols <= 0 || block_width <= 0) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }
    if (block_width > cols) {
        if (row_best != 0) {
            for (int r = 0; r < rows; ++r) {
                row_best[r] = 0;
            }
        }
        return 0;
    }

    long long pref[rows + 1][cols + 1];
    for (int c = 0; c <= cols; ++c) {
        pref[0][c] = 0;
    }
    for (int r = 1; r <= rows; ++r) {
        pref[r][0] = 0;
        for (int c = 1; c <= cols; ++c) {
            pref[r][c] = pref[r - 1][c] + pref[r][c - 1] - pref[r - 1][c - 1] + (long long)grid[r - 1][c - 1];
        }
    }

    long long smooth[rows][cols];
    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }
        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }
            smooth[r][c] = pref[r1 + 1][c1 + 1] - pref[r0][c1 + 1] - pref[r1 + 1][c0] + pref[r0][c0];
        }
    }

    int windows = cols - block_width + 1;
    long long global_best = NEG_INF;

    for (int r = 0; r < rows; ++r) {
        long long segMax[2][cols + 1];
        long long window_sum[windows];

        segMax[0][0] = 0;
        for (int c = 0; c < cols; ++c) {
            segMax[0][c + 1] = segMax[0][c] + smooth[r][c];
        }

        for (int s = 0; s < windows; ++s) {
            window_sum[s] = segMax[0][s + block_width] - segMax[0][s];
        }

        segMax[1][windows] = NEG_INF;
        for (int s = windows - 1; s >= 0; --s) {
            long long keep = segMax[1][s + 1];
            segMax[1][s] = window_sum[s] > keep ? window_sum[s] : keep;
        }

        long long best = NEG_INF;
        for (int s = 0; s < windows; ++s) {
            long long cur = window_sum[s];
            int next = s + block_width;
            if (next < windows) {
                cur += segMax[1][next];
            }
            if (cur > best) {
                best = cur;
            }
        }

        if (row_best != 0) {
            row_best[r] = best;
        }
        if (best > global_best) {
            global_best = best;
        }
    }

    return global_best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_neighborhood_double_block_score(int rows, int cols, const int grid[rows][cols], int radius, int block_width, long long row_best[rows])
{
    const long long NEG_INF = -(1LL << 60);

    if (rows <= 0 || cols <= 0 || block_width <= 0) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }
    if (block_width > cols) {
        if (row_best != 0) {
            for (int r = 0; r < rows; ++r) {
                row_best[r] = 0;
            }
        }
        return 0;
    }

    long long pref[rows + 1][cols + 1];
    for (int c = 0; c <= cols; ++c) {
        pref[0][c] = 0;
    }
    for (int r = 1; r <= rows; ++r) {
        pref[r][0] = 0;
        for (int c = 1; c <= cols; ++c) {
            pref[r][c] = pref[r - 1][c] + pref[r][c - 1] - pref[r - 1][c - 1] + (long long)grid[r - 1][c - 1];
        }
    }

    long long smooth[rows][cols];
    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }
        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }
            smooth[r][c] = pref[r1 + 1][c1 + 1] - pref[r0][c1 + 1] - pref[r1 + 1][c0] + pref[r0][c0];
        }
    }

    int windows = cols - block_width + 1;
    long long global_best = NEG_INF;

    for (int r = 0; r < rows; ++r) {
        long long segPref[cols + 1];
        long long window_sum[windows];
        long long segMaxSuffix[windows + 1];

        segPref[0] = 0;
        for (int c = 0; c < cols; ++c) {
            segPref[c + 1] = segPref[c] + smooth[r][c];
        }

        for (int s = 0; s < windows; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(windows - s));
            vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)(segPref + s + block_width), vl);
            vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)(segPref + s), vl);
            vint64m1_t vd = __riscv_vsub_vv_i64m1(va, vb, vl);
            __riscv_vse64_v_i64m1((int64_t *)(window_sum + s), vd, vl);
            s += (int)vl;
        }

        segMaxSuffix[windows] = NEG_INF;
        for (int s = windows - 1; s >= 0; --s) {
            long long keep = segMaxSuffix[s + 1];
            segMaxSuffix[s] = window_sum[s] > keep ? window_sum[s] : keep;
        }

        long long best = NEG_INF;
        for (int s = 0; s < windows; ++s) {
            long long cur = window_sum[s];
            int next = s + block_width;
            if (next < windows) {
                cur += segMaxSuffix[next];
            }
            if (cur > best) {
                best = cur;
            }
        }

        if (row_best != 0) {
            row_best[r] = best;
        }
        if (best > global_best) {
            global_best = best;
        }
    }

    return global_best;
}
