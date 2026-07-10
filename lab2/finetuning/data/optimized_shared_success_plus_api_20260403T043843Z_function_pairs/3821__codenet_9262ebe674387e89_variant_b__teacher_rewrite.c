/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3821
 * Dataset record id: teacher::codenet_9262ebe674387e89_variant_b::grounded_direct_v1
 * sample_id: codenet_9262ebe674387e89_variant_b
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
long long count_block_sum_combinations(const int *matrix, int rows, int cols, int picks, int target_sum) {
    enum { MAX_PICKS = 32, MAX_TARGET = 4096 };

    if (matrix == 0 || rows < 2 || cols < 2 || picks < 0 || target_sum < 0) {
        return 0;
    }
    if (picks == 0) {
        return target_sum == 0 ? 1 : 0;
    }
    if (picks > MAX_PICKS || target_sum >= MAX_TARGET) {
        return 0;
    }

    int total_blocks = (rows - 1) * (cols - 1);
    if (picks > total_blocks) {
        return 0;
    }

    long long dp[MAX_PICKS + 1][MAX_TARGET];
    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target_sum; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    int processed = 0;
    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int base = r * cols + c;
            int block_sum = matrix[base]
                          + matrix[base + 1]
                          + matrix[base + cols]
                          + matrix[base + cols + 1];

            if (block_sum < 0) {
                return 0;
            }

            if (block_sum <= target_sum) {
                int max_pick = processed + 1;
                if (max_pick > picks) {
                    max_pick = picks;
                }
                for (int k = max_pick; k >= 1; --k) {
                    for (int s = target_sum; s >= block_sum; --s) {
                        dp[k][s] += dp[k - 1][s - block_sum];
                    }
                }
            }
            ++processed;
        }
    }

    return dp[picks][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_block_sum_combinations(const int *matrix, int rows, int cols, int picks, int target_sum)
{
    const int MAX_PICKS = 32;
    const int MAX_TARGET = 4096;

    if (matrix == 0 || rows < 2 || cols < 2 || picks < 0 || target_sum < 0) {
        return 0;
    }
    if (picks == 0) {
        return target_sum == 0 ? 1 : 0;
    }
    if (picks > MAX_PICKS || target_sum >= MAX_TARGET) {
        return 0;
    }

    int total_blocks = (rows - 1) * (cols - 1);
    if (picks > total_blocks) {
        return 0;
    }

    long long dp[33][4096];
    for (int k = 0; k <= picks; ++k) {
        long long *row = dp[k];
        int s = 0;
        while (s <= target_sum) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(target_sum + 1 - s));
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(row + s), vzero, vl);
            s += (int)vl;
        }
    }
    dp[0][0] = 1;

    int processed = 0;
    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int base = r * cols + c;
            int block_sum = matrix[base]
                          + matrix[base + 1]
                          + matrix[base + cols]
                          + matrix[base + cols + 1];

            if (block_sum < 0) {
                return 0;
            }

            if (block_sum <= target_sum) {
                int max_pick = processed + 1;
                if (max_pick > picks) {
                    max_pick = picks;
                }

                for (int k = max_pick; k >= 1; --k) {
                    long long *dst = dp[k];
                    long long *src = dp[k - 1];
                    int s = target_sum;

                    while (s >= block_sum) {
                        size_t remaining = (size_t)(s - block_sum + 1);
                        size_t vl = __riscv_vsetvl_e64m1(remaining);
                        int start = s - (int)vl + 1;

                        vint64m1_t vdst = __riscv_vle64_v_i64m1((const int64_t *)(dst + start), vl);
                        vint64m1_t vsrc = __riscv_vle64_v_i64m1((const int64_t *)(src + start - block_sum), vl);
                        vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                        __riscv_vse64_v_i64m1((int64_t *)(dst + start), vsum, vl);

                        s = start - 1;
                    }
                }
            }

            ++processed;
        }
    }

    return dp[picks][target_sum];
}
