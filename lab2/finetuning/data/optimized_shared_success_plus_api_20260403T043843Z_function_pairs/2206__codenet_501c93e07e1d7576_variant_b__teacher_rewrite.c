/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2206
 * Dataset record id: teacher::codenet_501c93e07e1d7576_variant_b::grounded_direct_v1
 * sample_id: codenet_501c93e07e1d7576_variant_b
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
int build_digit_combo_neighborhood(int picks, int max_sum, int out[11][46]) {
    if (out == 0) {
        return -1;
    }

    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c <= 45; ++c) {
            out[r][c] = 0;
        }
    }

    if (picks < 1 || picks > 10 || max_sum < 0) {
        return 0;
    }
    if (max_sum > 45) {
        max_sum = 45;
    }

    int dp[11][46];
    int smooth[11][46];

    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c <= 45; ++c) {
            dp[r][c] = 0;
            smooth[r][c] = 0;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        for (int depth = picks - 1; depth >= 0; --depth) {
            for (int s = 0; s + digit <= max_sum; ++s) {
                int ways = dp[depth][s];
                if (ways != 0) {
                    dp[depth + 1][s + digit] += ways;
                }
            }
        }
    }

    for (int depth = 1; depth <= picks; ++depth) {
        for (int s = 0; s <= max_sum; ++s) {
            int acc = 0;
            for (int nr = depth - 1; nr <= depth + 1; ++nr) {
                if (nr < 1 || nr > picks) {
                    continue;
                }
                for (int nc = s - 1; nc <= s + 1; ++nc) {
                    if (nc < 0 || nc > max_sum) {
                        continue;
                    }
                    acc += dp[nr][nc];
                }
            }
            smooth[depth][s] = acc;
        }
    }

    int filled = 0;
    for (int depth = 1; depth <= picks; ++depth) {
        for (int s = 0; s <= max_sum; ++s) {
            out[depth][s] = smooth[depth][s];
            if (out[depth][s] > 0) {
                ++filled;
            }
        }
    }

    return filled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_digit_combo_neighborhood(int picks, int max_sum, int out[11][46])
{
    if (out == 0) {
        return -1;
    }

    for (int r = 0; r <= 10; ++r) {
        int c = 0;
        while (c <= 45) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(46 - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], z, vl);
            c += (int)vl;
        }
    }

    if (picks < 1 || picks > 10 || max_sum < 0) {
        return 0;
    }
    if (max_sum > 45) {
        max_sum = 45;
    }

    int dp[11][46];
    int smooth[11][46];

    for (int r = 0; r <= 10; ++r) {
        int c = 0;
        while (c <= 45) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(46 - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dp[r][c], z, vl);
            __riscv_vse32_v_i32m1((int32_t *)&smooth[r][c], z, vl);
            c += (int)vl;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        for (int depth = picks - 1; depth >= 0; --depth) {
            int limit = max_sum - digit;
            int s = 0;
            while (s <= limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - s + 1));
                vint32m1_t src = __riscv_vle32_v_i32m1((const int32_t *)&dp[depth][s], vl);
                vint32m1_t dst = __riscv_vle32_v_i32m1((const int32_t *)&dp[depth + 1][s + digit], vl);
                vint32m1_t sum = __riscv_vadd_vv_i32m1(dst, src, vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(src, 0, vl);
                __riscv_vse32_v_i32m1_m(m, (int32_t *)&dp[depth + 1][s + digit], sum, vl);
                s += (int)vl;
            }
        }
    }

    for (int depth = 1; depth <= picks; ++depth) {
        for (int nr = depth - 1; nr <= depth + 1; ++nr) {
            if (nr < 1 || nr > picks) {
                continue;
            }

            smooth[depth][0] += dp[nr][0];
            if (max_sum >= 1) {
                smooth[depth][0] += dp[nr][1];
            }

            if (max_sum >= 2) {
                int s = 1;
                int end = max_sum - 1;
                while (s <= end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(end - s + 1));
                    vint32m1_t left = __riscv_vle32_v_i32m1((const int32_t *)&dp[nr][s - 1], vl);
                    vint32m1_t mid = __riscv_vle32_v_i32m1((const int32_t *)&dp[nr][s], vl);
                    vint32m1_t right = __riscv_vle32_v_i32m1((const int32_t *)&dp[nr][s + 1], vl);
                    vint32m1_t cur = __riscv_vle32_v_i32m1((const int32_t *)&smooth[depth][s], vl);
                    vint32m1_t t = __riscv_vadd_vv_i32m1(left, mid, vl);
                    t = __riscv_vadd_vv_i32m1(t, right, vl);
                    cur = __riscv_vadd_vv_i32m1(cur, t, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&smooth[depth][s], cur, vl);
                    s += (int)vl;
                }
            }

            if (max_sum >= 1) {
                smooth[depth][max_sum] += dp[nr][max_sum];
                smooth[depth][max_sum] += dp[nr][max_sum - 1];
            }
        }
    }

    int filled = 0;
    for (int depth = 1; depth <= picks; ++depth) {
        int s = 0;
        while (s <= max_sum) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_sum - s + 1));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&smooth[depth][s], vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[depth][s], v, vl);
            s += (int)vl;
        }
        for (int c = 0; c <= max_sum; ++c) {
            if (out[depth][c] > 0) {
                ++filled;
            }
        }
    }

    return filled;
}
