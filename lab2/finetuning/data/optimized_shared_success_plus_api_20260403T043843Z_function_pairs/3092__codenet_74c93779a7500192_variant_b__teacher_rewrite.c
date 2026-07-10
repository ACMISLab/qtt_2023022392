/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3092
 * Dataset record id: teacher::codenet_74c93779a7500192_variant_b::grounded_direct_v1
 * sample_id: codenet_74c93779a7500192_variant_b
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
long long count_strictly_increasing_column_sum_ways(int rows, int cols, int target, const int matrix[rows][cols]) {
    if (rows <= 0 || cols <= 0 || target < 0 || rows > cols) {
        return 0;
    }

    long long prev[cols][target + 1];
    long long curr[cols][target + 1];

    for (int c = 0; c < cols; ++c) {
        for (int s = 0; s <= target; ++s) {
            prev[c][s] = 0;
            curr[c][s] = 0;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[0][c];
        if (v >= 0 && v <= target) {
            prev[c][v] = 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target; ++s) {
                curr[c][s] = 0;
            }
        }

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 0 || v > target) {
                continue;
            }
            for (int p = 0; p < c; ++p) {
                for (int s = v; s <= target; ++s) {
                    curr[c][s] += prev[p][s - v];
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target; ++s) {
                prev[c][s] = curr[c][s];
            }
        }
    }

    long long total = 0;
    for (int c = 0; c < cols; ++c) {
        total += prev[c][target];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strictly_increasing_column_sum_ways(int rows, int cols, int target, const int matrix[rows][cols])
{
    if (rows <= 0 || cols <= 0 || target < 0 || rows > cols) {
        return 0;
    }

    const int span = target + 1;
    long long prev[cols][span];
    long long curr[cols][span];

    {
        size_t total = (size_t)cols * (size_t)span;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e64m1(total - i);
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)&prev[0][0] + i, vz, vl);
            __riscv_vse64_v_i64m1((int64_t *)&curr[0][0] + i, vz, vl);
            i += vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[0][c];
        if (v >= 0 && v <= target) {
            prev[c][v] = 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        {
            size_t total = (size_t)cols * (size_t)span;
            size_t i = 0;
            while (i < total) {
                size_t vl = __riscv_vsetvl_e64m1(total - i);
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)&curr[0][0] + i, vz, vl);
                i += vl;
            }
        }

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 0 || v > target) {
                continue;
            }

            int limit = target - v + 1;
            int64_t *dst_base = (int64_t *)&curr[c][v];
            for (int p = 0; p < c; ++p) {
                const int64_t *src_base = (const int64_t *)&prev[p][0];
                int off = 0;
                while (off < limit) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - off));
                    int64_t *dst = dst_base + off;
                    const int64_t *src = src_base + off;
                    vint64m1_t vc = __riscv_vle64_v_i64m1(dst, vl);
                    vint64m1_t vp = __riscv_vle64_v_i64m1(src, vl);
                    vint64m1_t vs = __riscv_vadd_vv_i64m1(vc, vp, vl);
                    __riscv_vse64_v_i64m1(dst, vs, vl);
                    off += (int)vl;
                }
            }
        }

        {
            size_t total = (size_t)cols * (size_t)span;
            size_t i = 0;
            while (i < total) {
                size_t vl = __riscv_vsetvl_e64m1(total - i);
                vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)&curr[0][0] + i, vl);
                __riscv_vse64_v_i64m1((int64_t *)&prev[0][0] + i, vcur, vl);
                i += vl;
            }
        }
    }

    long long total = 0;
    for (int c = 0; c < cols; ++c) {
        total += prev[c][target];
    }
    return total;
}
