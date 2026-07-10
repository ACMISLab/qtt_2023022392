/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2929
 * Dataset record id: teacher::codenet_6c3ea3c26ac4c9ab_simple_seed::grounded_direct_v1
 * sample_id: codenet_6c3ea3c26ac4c9ab_simple_seed
 * split: train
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
int init_dp_two_rows(int *dp, int n, int cnt, int inf) {
    int v = cnt * (cnt + 1) * (cnt + 2) / 6;
    for (int i = 0; i < n; ++i) {
        dp[i] = inf;
        dp[n + i] = inf;
    }
    dp[0] = 0;
    dp[n] = 0;
    return v;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_dp_two_rows(int *dp, int n, int cnt, int inf)
{
    int v = cnt * (cnt + 1) * (cnt + 2) / 6;

    if (n > 0) {
        int total = n + n;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);

        for (int i = 0; i < total; i += (int)vlmax) {
            size_t rem = (size_t)(total - i);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)(dp + i), vinf, vlmax);
        }
    }

    dp[0] = 0;
    dp[n] = 0;
    return v;
}
