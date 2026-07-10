/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3802
 * Dataset record id: teacher::codenet_91d4fb7c270f89c7_variant_b::grounded_direct_v1
 * sample_id: codenet_91d4fb7c270f89c7_variant_b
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
int build_subset_neighborhood_map(int n_target, int s_target, int radius, int smoothed[11][46]) {
    int dp[11][46];
    for (int c = 0; c <= 10; ++c) {
        for (int sum = 0; sum <= 45; ++sum) {
            dp[c][sum] = 0;
        }
    }

    dp[0][0] = 1;
    for (int v = 0; v < 10; ++v) {
        for (int c = 9; c >= 0; --c) {
            for (int sum = 45 - v; sum >= 0; --sum) {
                if (dp[c][sum] != 0) {
                    dp[c + 1][sum + v] += dp[c][sum];
                }
            }
        }
    }

    if (radius < 0) {
        radius = 0;
    }

    if (smoothed != 0) {
        for (int c = 0; c <= 10; ++c) {
            for (int sum = 0; sum <= 45; ++sum) {
                int acc = 0;
                for (int dc = -radius; dc <= radius; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc > 10) {
                        continue;
                    }
                    for (int ds = -radius; ds <= radius; ++ds) {
                        int ns = sum + ds;
                        if (ns < 0 || ns > 45) {
                            continue;
                        }
                        acc += dp[nc][ns];
                    }
                }
                smoothed[c][sum] = acc;
            }
        }
    }

    if (n_target < 0 || n_target > 10 || s_target < 0 || s_target > 45) {
        return 0;
    }
    return dp[n_target][s_target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_subset_neighborhood_map(int n_target, int s_target, int radius, int smoothed[11][46]) {
    int dp[11][46];
    const size_t vlmax = __riscv_vsetvl_e32m1(46);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int c = 0; c <= 10; ++c) {
        int sum = 0;
        while (sum <= 45) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(46 - sum));
            __riscv_vse32_v_i32m1((int32_t *)&dp[c][sum], vzero, vl);
            sum += (int)vl;
        }
    }

    dp[0][0] = 1;
    for (int v = 0; v < 10; ++v) {
        for (int c = 9; c >= 0; --c) {
            for (int sum = 45 - v; sum >= 0; --sum) {
                if (dp[c][sum] != 0) {
                    dp[c + 1][sum + v] += dp[c][sum];
                }
            }
        }
    }

    if (radius < 0) {
        radius = 0;
    }

    if (smoothed != 0) {
        for (int c = 0; c <= 10; ++c) {
            for (int sum = 0; sum <= 45; ++sum) {
                int start = sum - radius;
                int end = sum + radius;
                if (start < 0) {
                    start = 0;
                }
                if (end > 45) {
                    end = 45;
                }

                vint32m1_t vacc = vzero;
                const int span = end - start + 1;
                for (int dc = -radius; dc <= radius; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc > 10) {
                        continue;
                    }

                    const int32_t *row_ptr = (const int32_t *)&dp[nc][start];
                    int off = 0;
                    while (off < span) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                        vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                        off += (int)vl;
                    }
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                smoothed[c][sum] = (int)__riscv_vmv_x_s_i32m1_i32(vred);
            }
        }
    }

    if (n_target < 0 || n_target > 10 || s_target < 0 || s_target > 45) {
        return 0;
    }
    return dp[n_target][s_target];
}
