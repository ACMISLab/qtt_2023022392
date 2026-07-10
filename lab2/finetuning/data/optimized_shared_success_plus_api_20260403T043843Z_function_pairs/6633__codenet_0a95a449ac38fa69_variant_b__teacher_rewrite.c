/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6633
 * Dataset record id: teacher::codenet_0a95a449ac38fa69_variant_b::grounded_direct_v1
 * sample_id: codenet_0a95a449ac38fa69_variant_b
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
long long count_block_pick_sum_ways(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int picks, int target) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || picks < 0 || target < 0) return 0;
    if (block_h > rows || block_w > cols) return 0;

    int cells = block_h * block_w;
    if (picks > cells) return 0;

    long long total = 0;
    long long dp[picks + 1][target + 1];
    long long next[picks + 1][target + 1];

    for (int br = 0; br <= rows - block_h; ++br) {
        for (int bc = 0; bc <= cols - block_w; ++bc) {
            for (int k = 0; k <= picks; ++k) {
                for (int s = 0; s <= target; ++s) {
                    dp[k][s] = 0;
                }
            }
            dp[0][0] = 1;

            for (int idx = 0; idx < cells; ++idx) {
                int r = br + idx / block_w;
                int c = bc + idx % block_w;
                int v = matrix[r][c];

                for (int k = 0; k <= picks; ++k) {
                    for (int s = 0; s <= target; ++s) {
                        next[k][s] = dp[k][s];
                    }
                }

                if (v >= 0 && v <= target) {
                    for (int k = 1; k <= picks; ++k) {
                        for (int s = v; s <= target; ++s) {
                            next[k][s] += dp[k - 1][s - v];
                        }
                    }
                }

                for (int k = 0; k <= picks; ++k) {
                    for (int s = 0; s <= target; ++s) {
                        dp[k][s] = next[k][s];
                    }
                }
            }

            total += dp[picks][target];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_block_pick_sum_ways(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int picks, int target)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || picks < 0 || target < 0) return 0;
    if (block_h > rows || block_w > cols) return 0;

    int cells = block_h * block_w;
    if (picks > cells) return 0;

    long long total = 0;
    long long dp[picks + 1][target + 1];

    for (int br = 0; br <= rows - block_h; ++br) {
        for (int bc = 0; bc <= cols - block_w; ++bc) {
            {
                size_t elems = (size_t)(picks + 1) * ((size_t)target + 1u);
                int64_t *p = (int64_t *)&dp[0][0];
                size_t i = 0;
                while (i < elems) {
                    size_t vl = __riscv_vsetvl_e64m1(elems - i);
                    vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                    __riscv_vse64_v_i64m1(p + i, vz, vl);
                    i += vl;
                }
            }
            dp[0][0] = 1;

            for (int idx = 0; idx < cells; ++idx) {
                int r = br + idx / block_w;
                int c = bc + idx % block_w;
                int v = matrix[r][c];

                if (v >= 0 && v <= target) {
                    for (int k = picks; k >= 1; --k) {
                        int64_t *dp_k = (int64_t *)&dp[k][0];
                        const int64_t *dp_km1 = (const int64_t *)&dp[k - 1][0];
                        int s = target;
                        while (s >= v) {
                            size_t n = (size_t)(s - v + 1);
                            size_t vl = __riscv_vsetvl_e64m1(n);
                            int s0 = s - (int)vl + 1;
                            vint64m1_t cur = __riscv_vle64_v_i64m1(dp_k + s0, vl);
                            vint64m1_t add = __riscv_vle64_v_i64m1(dp_km1 + (s0 - v), vl);
                            vint64m1_t sum = __riscv_vadd_vv_i64m1(cur, add, vl);
                            __riscv_vse64_v_i64m1(dp_k + s0, sum, vl);
                            s = s0 - 1;
                        }
                    }
                }
            }

            total += dp[picks][target];
        }
    }

    return total;
}
