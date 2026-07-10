/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2442
 * Dataset record id: teacher::codenet_58738cb26a985730_simple_seed::grounded_direct_v1
 * sample_id: codenet_58738cb26a985730_simple_seed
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
void simple_seed_dp_min_steps(const int *restrict v, int v_len, int maxn, int *restrict ans) {
    for (int i = 0; i < maxn; ++i) {
        ans[i] = i;
    }
    for (int i = 1; i < v_len; ++i) {
        const int coin = v[i];
        for (int j = coin; j < maxn; ++j) {
            const int candidate = ans[j - coin] + 1;
            ans[j] = (ans[j] < candidate) ? ans[j] : candidate;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp_min_steps(const int *restrict v, int v_len, int maxn, int *restrict ans)
{
    for (int i = 0; i < maxn; ++i) {
        ans[i] = i;
    }

    for (int i = 1; i < v_len; ++i) {
        const int coin = v[i];
        if (coin <= 0 || coin >= maxn) {
            continue;
        }

        int *restrict dst = ans + coin;
        const int *restrict src = ans;
        int remaining = maxn - coin;

        while (remaining > 0) {
            size_t avl = (size_t)remaining;
            if ((size_t)coin < avl) {
                avl = (size_t)coin;
            }
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t v_prev = __riscv_vle32_v_i32m1((const int32_t *)dst, vl);
            vint32m1_t v_base = __riscv_vle32_v_i32m1((const int32_t *)src, vl);
            vint32m1_t v_cand = __riscv_vadd_vx_i32m1(v_base, 1, vl);
            vint32m1_t v_res = __riscv_vmin_vv_i32m1(v_prev, v_cand, vl);
            __riscv_vse32_v_i32m1((int32_t *)dst, v_res, vl);

            dst += vl;
            src += vl;
            remaining -= (int)vl;
        }
    }
}
