/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0815
 * Dataset record id: teacher::codenet_122fa94fd51336bc_simple_seed::grounded_direct_v1
 * sample_id: codenet_122fa94fd51336bc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed_dp(const int *restrict sum, int max_n, int max_v, int inf, int *restrict dp, int *restrict odddp) {
    for (int i = 0; i < max_v; ++i) {
        dp[i] = i;
        odddp[i] = i;
    }

    for (int i = 1; i < max_n; ++i) {
        const int step = sum[i];
        const int step_is_odd = (step % 2 != 0);

        for (int j = 0; j + step < max_v; ++j) {
            const int dst = j + step;
            const int cand_dp = dp[j] + 1;
            const int cand_odd = step_is_odd ? (odddp[j] + 1) : inf;

            dp[dst] = (cand_dp < dp[dst]) ? cand_dp : dp[dst];
            odddp[dst] = (cand_odd < odddp[dst]) ? cand_odd : odddp[dst];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(const int *restrict sum, int max_n, int max_v, int inf, int *restrict dp, int *restrict odddp)
{
    for (int i = 0; i < max_v; ++i) {
        dp[i] = i;
        odddp[i] = i;
    }

    for (int i = 1; i < max_n; ++i) {
        const int step = sum[i];
        if (step <= 0) {
            continue;
        }

        const int step_is_odd = (step & 1);
        const int j_end = max_v - step;
        if (j_end <= 0) {
            continue;
        }

        int j = 0;
        while (j < j_end) {
            int remaining = j_end - j;
            if (remaining > step) remaining = step;

            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int dst = j + step;

            vint32m1_t vdp_j = __riscv_vle32_v_i32m1((const int32_t *)(dp + j), vl);
            vint32m1_t vdp_dst = __riscv_vle32_v_i32m1((const int32_t *)(dp + dst), vl);
            vint32m1_t vcand_dp = __riscv_vadd_vx_i32m1(vdp_j, 1, vl);
            vint32m1_t vdp_new = __riscv_vmin_vv_i32m1(vdp_dst, vcand_dp, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + dst), vdp_new, vl);

            if (step_is_odd) {
                vint32m1_t vodd_j = __riscv_vle32_v_i32m1((const int32_t *)(odddp + j), vl);
                vint32m1_t vodd_dst = __riscv_vle32_v_i32m1((const int32_t *)(odddp + dst), vl);
                vint32m1_t vcand_odd = __riscv_vadd_vx_i32m1(vodd_j, 1, vl);
                vint32m1_t vodd_new = __riscv_vmin_vv_i32m1(vodd_dst, vcand_odd, vl);
                __riscv_vse32_v_i32m1((int32_t *)(odddp + dst), vodd_new, vl);
            } else {
                (void)inf;
            }

            j += (int)vl;
        }
    }
}
