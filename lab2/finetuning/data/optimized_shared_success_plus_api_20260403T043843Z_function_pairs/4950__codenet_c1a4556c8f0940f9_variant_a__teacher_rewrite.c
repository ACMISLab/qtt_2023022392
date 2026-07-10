/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4950
 * Dataset record id: teacher::codenet_c1a4556c8f0940f9_variant_a::grounded_direct_v1
 * sample_id: codenet_c1a4556c8f0940f9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int strided_budget_dp_reduce(const int *values, int len, int stride, int budget, int *dp, int *next_dp) {
    if (values == 0 || dp == 0 || next_dp == 0 || len <= 0 || stride <= 0 || budget < 0) {
        return -1;
    }

    const int inf = 1073741823;
    for (int b = 0; b <= budget; ++b) {
        dp[b] = inf;
    }
    dp[budget] = 0;

    for (int i = 0; i < len; ++i) {
        int x = values[i * stride];
        if (x < 0) {
            x = -x;
        }

        for (int b = 0; b <= budget; ++b) {
            next_dp[b] = inf;
        }

        for (int b = 0; b <= budget; ++b) {
            int base = dp[b];
            if (base == inf) {
                continue;
            }

            int max_take = b < 9 ? b : 9;
            for (int j = 0; j <= max_take; ++j) {
                int remain = b - j;
                int diff = x - j;
                if (diff < 0) {
                    diff = -diff;
                }

                int cost = base + diff;
                if ((j & 1) && x > 6) {
                    cost += 1;
                } else if (!(j & 1) && x <= 3) {
                    cost += 2;
                }

                if (cost < next_dp[remain]) {
                    next_dp[remain] = cost;
                }
            }
        }

        for (int b = 0; b <= budget; ++b) {
            dp[b] = next_dp[b];
        }
    }

    int best = dp[0];
    for (int b = 1; b <= budget; ++b) {
        if (dp[b] < best) {
            best = dp[b];
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_budget_dp_reduce(const int *values, int len, int stride, int budget, int *dp, int *next_dp)
{
    if (values == 0 || dp == 0 || next_dp == 0 || len <= 0 || stride <= 0 || budget < 0) {
        return -1;
    }

    const int inf = 1073741823;
    const int nstate = budget + 1;

    for (int b = 0; b < nstate; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nstate - b));
        __riscv_vse32_v_i32m1(dp + b, __riscv_vmv_v_x_i32m1(inf, vl), vl);
        b += (int)vl;
    }
    dp[budget] = 0;

    const int max_j = budget < 9 ? budget : 9;
    const int *vp = values;

    for (int i = 0; i < len; ++i) {
        int x = *vp;
        vp += stride;
        if (x < 0) x = -x;

        for (int b = 0; b < nstate; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nstate - b));
            __riscv_vse32_v_i32m1(next_dp + b, __riscv_vmv_v_x_i32m1(inf, vl), vl);
            b += (int)vl;
        }

        for (int j = 0; j <= max_j; ++j) {
            int diff = x - j;
            if (diff < 0) diff = -diff;

            int add = diff;
            if ((j & 1) && x > 6) {
                add += 1;
            } else if (!(j & 1) && x <= 3) {
                add += 2;
            }

            int count = nstate - j;
            for (int r = 0; r < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - r));

                vint32m1_t vbase = __riscv_vle32_v_i32m1(dp + r + j, vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vbase, inf, vl);
                vint32m1_t vcost = __riscv_vadd_vx_i32m1_m(m, vbase, add, vl);

                vint32m1_t vnext = __riscv_vle32_v_i32m1(next_dp + r, vl);
                vnext = __riscv_vmin_vv_i32m1(vnext, vcost, vl);
                __riscv_vse32_v_i32m1(next_dp + r, vnext, vl);

                r += (int)vl;
            }
        }

        for (int b = 0; b < nstate; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nstate - b));
            vint32m1_t vnext = __riscv_vle32_v_i32m1(next_dp + b, vl);
            __riscv_vse32_v_i32m1(dp + b, vnext, vl);
            b += (int)vl;
        }
    }

    int best = dp[0];
    for (int b = 1; b < nstate; ++b) {
        if (dp[b] < best) {
            best = dp[b];
        }
    }
    return best;
}
