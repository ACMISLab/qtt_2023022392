/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5122
 * Dataset record id: teacher::codenet_c9278534b8fb92ac_variant_b::grounded_direct_v1
 * sample_id: codenet_c9278534b8fb92ac_variant_b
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
long long count_increasing_column_sums(int rows, int cols, const int mat[rows][cols], int target) {
    if (rows <= 0 || cols <= 0 || target < 0) {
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
        int v = mat[0][c];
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
            int v = mat[r][c];
            if (v < 0 || v > target) {
                continue;
            }
            for (int pc = 0; pc < c; ++pc) {
                for (int s = 0; s + v <= target; ++s) {
                    long long ways = prev[pc][s];
                    if (ways != 0) {
                        curr[c][s + v] += ways;
                    }
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target; ++s) {
                prev[c][s] = curr[c][s];
            }
        }
    }

    long long ans = 0;
    for (int c = 0; c < cols; ++c) {
        ans += prev[c][target];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_column_sums(int rows, int cols, const int mat[rows][cols], int target)
{
    if (rows <= 0 || cols <= 0 || target < 0) {
        return 0;
    }

    int span = target + 1;
    int64_t prev[cols][target + 1];
    int64_t curr[cols][target + 1];
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int c = 0; c < cols; ++c) {
        int s = 0;
        while (s < span) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(span - s));
            __riscv_vse64_v_i64m1(&prev[c][s], vzero, vl);
            __riscv_vse64_v_i64m1(&curr[c][s], vzero, vl);
            s += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = mat[0][c];
        if (v >= 0 && v <= target) {
            prev[c][v] = 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s < span) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(span - s));
                __riscv_vse64_v_i64m1(&curr[c][s], vzero, vl);
                s += (int)vl;
            }
        }

        for (int c = 0; c < cols; ++c) {
            int v = mat[r][c];
            if (v < 0 || v > target) {
                continue;
            }

            int len = target - v + 1;
            for (int pc = 0; pc < c; ++pc) {
                int s = 0;
                while (s < len) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(len - s));
                    vint64m1_t vprev = __riscv_vle64_v_i64m1(&prev[pc][s], vl);
                    vint64m1_t vcurr = __riscv_vle64_v_i64m1(&curr[c][s + v], vl);
                    vcurr = __riscv_vadd_vv_i64m1(vcurr, vprev, vl);
                    __riscv_vse64_v_i64m1(&curr[c][s + v], vcurr, vl);
                    s += (int)vl;
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s < span) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(span - s));
                vint64m1_t v = __riscv_vle64_v_i64m1(&curr[c][s], vl);
                __riscv_vse64_v_i64m1(&prev[c][s], v, vl);
                s += (int)vl;
            }
        }
    }

    long long ans = 0;
    for (int c = 0; c < cols; ++c) {
        ans += (long long)prev[c][target];
    }
    return ans;
}
