/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0909
 * Dataset record id: teacher::codenet_1ae937ef1222e9a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_1ae937ef1222e9a5_simple_seed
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
void simple_seed_dp(int max, int max_n, const int *restrict sum, int *restrict dp, int *restrict odddp, int inf) {
    for (int i = 1; i < max; ++i) {
        dp[i] = i;
        odddp[i] = i;
    }
    for (int i = 1; i < max_n; ++i) {
        int s = sum[i];
        for (int j = 0; j + s < max; ++j) {
            int idx = j + s;
            int cand = dp[j] + 1;
            dp[idx] = (dp[idx] < cand) ? dp[idx] : cand;
            int odd_cand = (s % 2 != 0) ? (odddp[j] + 1) : inf;
            odddp[idx] = (odddp[idx] < odd_cand) ? odddp[idx] : odd_cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(int max, int max_n, const int *restrict sum, int *restrict dp, int *restrict odddp, int inf)
{
    for (int i = 1; i < max; ++i) {
        dp[i] = i;
        odddp[i] = i;
    }

    for (int i = 1; i < max_n; ++i) {
        int s = sum[i];
        if (s <= 0) {
            continue;
        }

        const int s_is_odd = (s & 1);
        for (int base = 0; base + s < max; base += s) {
            int len = max - (base + s);
            if (len > s) {
                len = s;
            }

            int r = 0;
            while (r < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - r));

                const int32_t *dp_src = (const int32_t *)(const void *)(dp + base + r);
                int32_t *dp_dst = (int32_t *)(void *)(dp + base + s + r);

                vint32m1_t vdpj = __riscv_vle32_v_i32m1(dp_src, vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdpj, 1, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)dp_dst, vl);
                vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
                __riscv_vse32_v_i32m1(dp_dst, vout, vl);

                if (s_is_odd) {
                    const int32_t *odd_src = (const int32_t *)(const void *)(odddp + base + r);
                    int32_t *odd_dst = (int32_t *)(void *)(odddp + base + s + r);

                    vint32m1_t voddj = __riscv_vle32_v_i32m1(odd_src, vl);
                    vint32m1_t voddcand = __riscv_vadd_vx_i32m1(voddj, 1, vl);
                    vint32m1_t voddcur = __riscv_vle32_v_i32m1((const int32_t *)odd_dst, vl);
                    vint32m1_t voddout = __riscv_vmin_vv_i32m1(voddcur, voddcand, vl);
                    __riscv_vse32_v_i32m1(odd_dst, voddout, vl);
                } else {
                    int32_t *odd_dst = (int32_t *)(void *)(odddp + base + s + r);
                    vint32m1_t voddcur = __riscv_vle32_v_i32m1((const int32_t *)odd_dst, vl);
                    vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
                    vint32m1_t voddout = __riscv_vmin_vv_i32m1(voddcur, vinf, vl);
                    __riscv_vse32_v_i32m1(odd_dst, voddout, vl);
                }

                r += (int)vl;
            }
        }
    }
}
