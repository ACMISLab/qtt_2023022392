/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1807
 * Dataset record id: teacher::codenet_40f4beb48b47cfd9_simple_seed::grounded_direct_v1
 * sample_id: codenet_40f4beb48b47cfd9_simple_seed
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
void simple_dp_update(const int *v, const int *src, int *dp, int *dp2, int n) {
    for (int i = 0; i < n; ++i) {
        int cand = src[i] + 1;
        int old_dp = dp[i];
        int old_dp2 = dp2[i];
        dp[i] = cand < old_dp ? cand : old_dp;
        dp2[i] = (v[i] & 1) ? (cand < old_dp2 ? cand : old_dp2) : old_dp2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_dp_update(const int *v, const int *src, int *dp, int *dp2, int n)
{
    if (n <= 0) return;

    const int32_t *v32 = (const int32_t *)v;
    const int32_t *src32 = (const int32_t *)src;
    int32_t *dp32 = (int32_t *)dp;
    int32_t *dp232 = (int32_t *)dp2;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src32 + i, vl);
        vint32m1_t vdp_old = __riscv_vle32_v_i32m1(dp32 + i, vl);
        vint32m1_t vdp2_old = __riscv_vle32_v_i32m1(dp232 + i, vl);
        vint32m1_t vv = __riscv_vle32_v_i32m1(v32 + i, vl);

        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vsrc, 1, vl);

        vint32m1_t vdp_new = __riscv_vmin_vv_i32m1(vcand, vdp_old, vl);
        __riscv_vse32_v_i32m1(dp32 + i, vdp_new, vl);

        vint32m1_t vdp2_min = __riscv_vmin_vv_i32m1(vcand, vdp2_old, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vv, 1, vl);
        vbool32_t mask_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        __riscv_vse32_v_i32m1_m(mask_odd, dp232 + i, vdp2_min, vl);

        i += (int)vl;
    }
}
