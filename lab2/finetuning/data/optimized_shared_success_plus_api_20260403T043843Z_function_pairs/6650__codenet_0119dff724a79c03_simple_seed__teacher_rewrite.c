/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6650
 * Dataset record id: teacher::codenet_0119dff724a79c03_simple_seed::grounded_direct_v1
 * sample_id: codenet_0119dff724a79c03_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void relax_polynomial_dp(int *dp, int *odd_dp, int coin, int limit) {
    int use_odd = coin & 1;
    for (int j = coin; j < limit; ++j) {
        int cand = dp[j - coin] + 1;
        if (cand < dp[j]) {
            dp[j] = cand;
        }
        cand = odd_dp[j - coin] + 1;
        if (use_odd && cand < odd_dp[j]) {
            odd_dp[j] = cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_polynomial_dp(int *dp, int *odd_dp, int coin, int limit)
{
    int use_odd = coin & 1;

    if (coin <= 0) {
        for (int j = coin; j < limit; ++j) {
            int cand = dp[j - coin] + 1;
            if (cand < dp[j]) {
                dp[j] = cand;
            }
            cand = odd_dp[j - coin] + 1;
            if (use_odd && cand < odd_dp[j]) {
                odd_dp[j] = cand;
            }
        }
        return;
    }

    for (int j = coin; j < limit;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));
        if (vl > (size_t)coin) {
            vl = (size_t)coin;
        }

        const int32_t *dp_prev_ptr = (const int32_t *)(dp + (j - coin));
        int32_t *dp_cur_ptr = (int32_t *)(dp + j);

        vint32m1_t vdp_prev = __riscv_vle32_v_i32m1(dp_prev_ptr, vl);
        vint32m1_t vdp_cand = __riscv_vadd_vx_i32m1(vdp_prev, 1, vl);
        vint32m1_t vdp_cur = __riscv_vle32_v_i32m1(dp_cur_ptr, vl);
        vint32m1_t vdp_new = __riscv_vmin_vv_i32m1(vdp_cur, vdp_cand, vl);
        __riscv_vse32_v_i32m1(dp_cur_ptr, vdp_new, vl);

        if (use_odd) {
            const int32_t *odd_prev_ptr = (const int32_t *)(odd_dp + (j - coin));
            int32_t *odd_cur_ptr = (int32_t *)(odd_dp + j);

            vint32m1_t vodd_prev = __riscv_vle32_v_i32m1(odd_prev_ptr, vl);
            vint32m1_t vodd_cand = __riscv_vadd_vx_i32m1(vodd_prev, 1, vl);
            vint32m1_t vodd_cur = __riscv_vle32_v_i32m1(odd_cur_ptr, vl);
            vint32m1_t vodd_new = __riscv_vmin_vv_i32m1(vodd_cur, vodd_cand, vl);
            __riscv_vse32_v_i32m1(odd_cur_ptr, vodd_new, vl);
        }

        j += (int)vl;
    }
}
