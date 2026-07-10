/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2886
 * Dataset record id: teacher::codenet_6a3b7489d80902d8_variant_b::grounded_direct_v1
 * sample_id: codenet_6a3b7489d80902d8_variant_b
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
unsigned long long count_matrix_pick_schemes(const int *mat, int rows, int cols, int picks, int target) {
    if (mat == 0 || rows <= 0 || cols <= 0 || picks < 0 || target < 0) return 0;
    if (picks > rows * cols) return 0;

    unsigned long long dp[picks + 1][target + 1];
    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = mat[r * cols + c];
                    if (v < 0 || v > target) continue;

                    for (int k = picks - 1; k >= 0; --k) {
                        for (int s = target - v; s >= 0; --s) {
                            if (dp[k][s] != 0) {
                                dp[k + 1][s + v] += dp[k][s];
                            }
                        }
                    }
                }
            }
        }
    }

    return dp[picks][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_matrix_pick_schemes(const int *mat, int rows, int cols, int picks, int target)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || picks < 0 || target < 0) return 0;
    if (picks > rows * cols) return 0;

    uint64_t dp[picks + 1][target + 1];
    for (int k = 0; k <= picks; ++k) {
        int s = 0;
        while (s <= target) {
            size_t remaining = (size_t)(target - s + 1);
            size_t vl = __riscv_vsetvl_e64m1(remaining);
            vuint64m1_t vz = __riscv_vmv_v_x_u64m1(0, vl);
            __riscv_vse64_v_u64m1(&dp[k][s], vz, vl);
            s += (int)vl;
        }
    }
    dp[0][0] = 1;

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = mat[r * cols + c];
                    if (v < 0 || v > target) continue;

                    int max_s = target - v;
                    for (int k = picks - 1; k >= 0; --k) {
                        int s = 0;
                        while (s <= max_s) {
                            size_t remaining = (size_t)(max_s - s + 1);
                            size_t vl = __riscv_vsetvl_e64m1(remaining);

                            vuint64m1_t src_v = __riscv_vle64_v_u64m1(&dp[k][s], vl);
                            vuint64m1_t dst_v = __riscv_vle64_v_u64m1(&dp[k + 1][s + v], vl);
                            vuint64m1_t sum_v = __riscv_vadd_vv_u64m1(dst_v, src_v, vl);
                            __riscv_vse64_v_u64m1(&dp[k + 1][s + v], sum_v, vl);

                            s += (int)vl;
                        }
                    }
                }
            }
        }
    }

    return (unsigned long long)dp[picks][target];
}
