/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0826
 * Dataset record id: teacher::codenet_12c31404c41dc67a_simple_seed::grounded_direct_v1
 * sample_id: codenet_12c31404c41dc67a_simple_seed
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
void simple_seed_dp_update(const int *restrict simen2, int maxi, int maxn, int *restrict dp2) {
    for (int i = 0; i <= maxi; ++i) {
        int t = simen2[i];
        for (int j = t; j < maxn; ++j) {
            int candidate = dp2[j - t] + 1;
            dp2[j] = (candidate < dp2[j]) ? candidate : dp2[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp_update(const int *restrict simen2, int maxi, int maxn, int *restrict dp2)
{
    for (int i = 0; i <= maxi; ++i) {
        int t = simen2[i];
        if (t <= 0) {
            if (t == 0) continue;
            for (int j = t; j < maxn; ++j) {
                int candidate = dp2[j - t] + 1;
                dp2[j] = (candidate < dp2[j]) ? candidate : dp2[j];
            }
            continue;
        }
        if (t >= maxn) continue;
        if (t < 4) {
            for (int j = t; j < maxn; ++j) {
                int candidate = dp2[j - t] + 1;
                dp2[j] = (candidate < dp2[j]) ? candidate : dp2[j];
            }
            continue;
        }

        for (int j = t; j < maxn; ) {
            int rem = maxn - j;
            int avl_i = (rem < t) ? rem : t;
            size_t vl = __riscv_vsetvl_e32m1((size_t)avl_i);

            const int32_t *base_prev = (const int32_t *)(dp2 + (j - t));
            const int32_t *base_cur = (const int32_t *)(dp2 + j);

            vint32m1_t vprev = __riscv_vle32_v_i32m1(base_prev, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vold = __riscv_vle32_v_i32m1(base_cur, vl);

            vint32m1_t vnew = __riscv_vmin_vv_i32m1(vold, vcand, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dp2 + j), vnew, vl);
            j += (int)vl;
        }
    }
}
