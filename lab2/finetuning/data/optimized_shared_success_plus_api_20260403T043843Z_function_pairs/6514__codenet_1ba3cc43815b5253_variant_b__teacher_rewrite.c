/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6514
 * Dataset record id: teacher::codenet_1ba3cc43815b5253_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1ba3cc43815b5253_variant_b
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
long long count_strictly_increasing_column_paths_sum(int rows, int cols, const int matrix[rows][cols], int target) {
    if (rows <= 0 || cols <= 0 || target < 0) {
        return 0;
    }

    long long dp0[cols][target + 1];
    long long dp1[cols][target + 1];
    long long prefix[cols][target + 1];
    long long (*prev)[target + 1] = dp0;
    long long (*curr)[target + 1] = dp1;

    for (int c = 0; c < cols; ++c) {
        for (int s = 0; s <= target; ++s) {
            prev[c][s] = 0;
            curr[c][s] = 0;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[0][c];
        if (v >= 0 && v <= target) {
            prev[c][v] += 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target; ++s) {
                prefix[c][s] = prev[c][s];
                curr[c][s] = 0;
            }
        }

        for (int c = 1; c < cols; ++c) {
            for (int s = 0; s <= target; ++s) {
                prefix[c][s] += prefix[c - 1][s];
            }
        }

        for (int c = 1; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 0 || v > target) {
                continue;
            }
            for (int s = v; s <= target; ++s) {
                curr[c][s] = prefix[c - 1][s - v];
            }
        }

        long long (*tmp)[target + 1] = prev;
        prev = curr;
        curr = tmp;
    }

    long long ways = 0;
    for (int c = 0; c < cols; ++c) {
        ways += prev[c][target];
    }
    return ways;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strictly_increasing_column_paths_sum(int rows, int cols, const int matrix[rows][cols], int target)
{
    if (rows <= 0 || cols <= 0 || target < 0) {
        return 0;
    }

    const int tlen = target + 1;
    int64_t dp0[cols][target + 1];
    int64_t dp1[cols][target + 1];
    int64_t prefix[cols][target + 1];
    int64_t (*prev)[target + 1] = dp0;
    int64_t (*curr)[target + 1] = dp1;

    for (int c = 0; c < cols; ++c) {
        int s = 0;
        while (s < tlen) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(tlen - s));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(&prev[c][s], vz, vl);
            __riscv_vse64_v_i64m1(&curr[c][s], vz, vl);
            s += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[0][c];
        if (v >= 0 && v <= target) {
            prev[c][v] += 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s < tlen) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(tlen - s));
                vint64m1_t vp = __riscv_vle64_v_i64m1(&prev[c][s], vl);
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1(&prefix[c][s], vp, vl);
                __riscv_vse64_v_i64m1(&curr[c][s], vz, vl);
                s += (int)vl;
            }
        }

        for (int c = 1; c < cols; ++c) {
            int s = 0;
            while (s < tlen) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(tlen - s));
                vint64m1_t va = __riscv_vle64_v_i64m1(&prefix[c][s], vl);
                vint64m1_t vb = __riscv_vle64_v_i64m1(&prefix[c - 1][s], vl);
                vint64m1_t vs = __riscv_vadd_vv_i64m1(va, vb, vl);
                __riscv_vse64_v_i64m1(&prefix[c][s], vs, vl);
                s += (int)vl;
            }
        }

        for (int c = 1; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 0 || v > target) {
                continue;
            }
            int len = target - v + 1;
            int s = 0;
            while (s < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - s));
                vint64m1_t vx = __riscv_vle64_v_i64m1(&prefix[c - 1][s], vl);
                __riscv_vse64_v_i64m1(&curr[c][v + s], vx, vl);
                s += (int)vl;
            }
        }

        int64_t (*tmp)[target + 1] = prev;
        prev = curr;
        curr = tmp;
    }

    long long ways = 0;
    for (int c = 0; c < cols; ++c) {
        ways += (long long)prev[c][target];
    }
    return ways;
}
