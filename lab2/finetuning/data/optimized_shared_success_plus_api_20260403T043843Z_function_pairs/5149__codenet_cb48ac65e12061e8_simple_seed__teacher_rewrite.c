/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5149
 * Dataset record id: teacher::codenet_cb48ac65e12061e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb48ac65e12061e8_simple_seed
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
int select_card_simple(const int *S1, const int *S2, int n, int diff, int *ans1, int *ans2) {
    int sumcard = 1 << 30;
    int best1 = 0;
    int best2 = 0;
    for (int i = 0; i < n; ++i) {
        int a = S1[i];
        int b = S2[i];
        if (2 * (a - b) == diff) {
            int s = a + b;
            if (s < sumcard) {
                sumcard = s;
                best1 = a;
                best2 = b;
            }
        }
    }
    if (sumcard == (1 << 30)) {
        return 0;
    }
    *ans1 = best1;
    *ans2 = best2;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_card_simple(const int *S1, const int *S2, int n, int diff, int *ans1, int *ans2)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t *p1 = (const int32_t *)S1;
    const int32_t *p2 = (const int32_t *)S2;
    const size_t un = (size_t)n;
    const int32_t sum_init = (int32_t)(1 << 30);

    size_t i = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1(un);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(UINT64_MAX, vlmax);

    while (i < un) {
        const size_t vl = __riscv_vsetvl_e32m1(un - i);

        const vint32m1_t va = __riscv_vle32_v_i32m1(p1 + i, vl);
        const vint32m1_t vb = __riscv_vle32_v_i32m1(p2 + i, vl);

        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        const vint32m1_t vdiff2 = __riscv_vmul_vx_i32m1(vdiff, 2, vl);
        const vbool32_t mcond = __riscv_vmseq_vx_i32m1_b32(vdiff2, diff, vl);

        const vint32m1_t vsum = __riscv_vadd_vv_i32m1(va, vb, vl);
        const vbool32_t msum_ok = __riscv_vmslt_vx_i32m1_b32(vsum, sum_init, vl);
        const vbool32_t mok = __riscv_vmand_mm_b32(mcond, msum_ok, vl);

        const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vuint32m1_t uval = __riscv_vreinterpret_v_i32m1_u32m1(vsum);
        uval = __riscv_vxor_vx_u32m1(uval, 0x80000000u, vl);

        vuint64m2_t key_hi = __riscv_vwaddu_vx_u64m2(uval, 0, vl);
        key_hi = __riscv_vsll_vx_u64m2(key_hi, 32, vl);
        const vuint64m2_t key_lo = __riscv_vwaddu_vx_u64m2(vidx, 0, vl);
        vuint64m2_t key = __riscv_vor_vv_u64m2(key_hi, key_lo, vl);

        const vuint64m2_t vmax = __riscv_vmv_v_x_u64m2(UINT64_MAX, vl);
        key = __riscv_vmerge_vvm_u64m2(vmax, key, mok, vl);

        vbest = __riscv_vminu_vv_u64m2(vbest, key, vl);
        i += vl;
    }

    const vuint64m1_t vred_init = __riscv_vmv_v_x_u64m1(UINT64_MAX, 1);
    const vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vbest, vred_init, vlmax);
    const uint64_t best = __riscv_vmv_x_s_u64m1_u64(vred);
    if (best == UINT64_MAX) {
        return 0;
    }

    const uint32_t idx = (uint32_t)best;
    *ans1 = (int)p1[idx];
    *ans2 = (int)p2[idx];
    return 1;
}
