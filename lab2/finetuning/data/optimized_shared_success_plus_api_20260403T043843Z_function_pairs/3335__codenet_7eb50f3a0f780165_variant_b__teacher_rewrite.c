/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3335
 * Dataset record id: teacher::codenet_7eb50f3a0f780165_variant_b::grounded_direct_v1
 * sample_id: codenet_7eb50f3a0f780165_variant_b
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
long long count_local_sum_patterns(const int *matrix, int rows, int cols, int pick_count, int max_sum) {
    if (matrix == 0 || rows < 3 || cols < 3 || pick_count < 1 || pick_count > 9 || max_sum < 0) {
        return 0;
    }

    long long total = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood[9];
            int p = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int digit = row_ptr[c + dc] % 10;
                    if (digit < 0) {
                        digit += 10;
                    }
                    neighborhood[p++] = digit;
                }
            }

            long long dp[10][82];
            for (int cnt = 0; cnt <= 9; ++cnt) {
                for (int s = 0; s <= 81; ++s) {
                    dp[cnt][s] = 0;
                }
            }
            dp[0][0] = 1;

            for (int idx = 0; idx < 9; ++idx) {
                int val = neighborhood[idx];
                int upper = idx + 1 < pick_count ? idx + 1 : pick_count;
                for (int cnt = upper; cnt >= 1; --cnt) {
                    for (int s = 81; s >= val; --s) {
                        dp[cnt][s] += dp[cnt - 1][s - val];
                    }
                }
            }

            int limit = max_sum < 81 ? max_sum : 81;
            for (int s = 0; s <= limit; ++s) {
                total += dp[pick_count][s];
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_local_sum_patterns(const int *matrix, int rows, int cols, int pick_count, int max_sum)
{
    if (matrix == 0 || rows < 3 || cols < 3 || pick_count < 1 || pick_count > 9 || max_sum < 0) {
        return 0;
    }

    int limit = max_sum < 81 ? max_sum : 81;
    int64_t total = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood[9];
            int p = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int digit = row_ptr[c + dc] % 10;
                    if (digit < 0) {
                        digit += 10;
                    }
                    neighborhood[p++] = digit;
                }
            }

            int64_t dp[10][82];

            for (int cnt = 0; cnt <= 9; ++cnt) {
                int pos = 0;
                int rem = 82;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)rem);
                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                    __riscv_vse64_v_i64m1(&dp[cnt][pos], vzero, vl);
                    pos += (int)vl;
                    rem -= (int)vl;
                }
            }
            dp[0][0] = 1;

            for (int idx = 0; idx < 9; ++idx) {
                int val = neighborhood[idx];
                int upper = (idx + 1 < pick_count) ? (idx + 1) : pick_count;
                int span = 82 - val;

                for (int cnt = upper; cnt >= 1; --cnt) {
                    int t = 0;
                    while (t < span) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(span - t));
                        vint64m1_t vsrc = __riscv_vle64_v_i64m1(&dp[cnt - 1][t], vl);
                        vint64m1_t vdst = __riscv_vle64_v_i64m1(&dp[cnt][t + val], vl);
                        vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                        __riscv_vse64_v_i64m1(&dp[cnt][t + val], vsum, vl);
                        t += (int)vl;
                    }
                }
            }

            size_t vlmax = __riscv_vsetvl_e64m1((size_t)(limit + 1));
            vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

            int s = 0;
            int rem = limit + 1;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)rem);
                vint64m1_t v = __riscv_vle64_v_i64m1(&dp[pick_count][s], vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
                s += (int)vl;
                rem -= (int)vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
            total += (int64_t)__riscv_vmv_x_s_i64m1_i64(vred);
        }
    }

    return (long long)total;
}
