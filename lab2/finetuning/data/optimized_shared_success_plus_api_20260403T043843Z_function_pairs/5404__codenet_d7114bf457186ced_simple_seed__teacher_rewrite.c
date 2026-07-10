/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5404
 * Dataset record id: teacher::codenet_d7114bf457186ced_simple_seed::grounded_direct_v1
 * sample_id: codenet_d7114bf457186ced_simple_seed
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
int sum_dp_selected(const int *dp, const int *vs, int vs_count) {
    int ret = 0;
    for (int i = 0; i < vs_count; ++i) {
        ret += dp[vs[i]];
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_dp_selected(const int *dp, const int *vs, int vs_count)
{
    if (vs_count <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    __riscv_vsetvl_e64m2(vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int i = 0;
    while (i < vs_count) {
        int remaining = vs_count - i;
        size_t chunk = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;

        __riscv_vsetvl_e32m1(vlmax);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

        vuint32m1_t vidx = __riscv_vle32_v_u32m1_m(m, (const uint32_t *)(vs + i), vlmax);
        vuint32m1_t boff = __riscv_vsll_vx_u32m1(vidx, 2, vlmax);
        vint32m1_t vvals = __riscv_vluxei32_v_i32m1_m(m, (const int32_t *)dp, boff, vlmax);

        __riscv_vsetvl_e64m2(vlmax);
        vint64m2_t vvals64 = __riscv_vwadd_vx_i64m2(vvals, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vvals64, vlmax);

        i += (int)chunk;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long sum[1];
    __riscv_vse64_v_i64m1(sum, vred, 1);
    return (int)sum[0];
}
