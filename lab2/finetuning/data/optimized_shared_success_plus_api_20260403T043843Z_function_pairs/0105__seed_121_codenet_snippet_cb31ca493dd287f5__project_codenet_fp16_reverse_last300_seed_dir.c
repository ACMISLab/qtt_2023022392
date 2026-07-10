/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0105
 * Dataset record id: seed_121_codenet_snippet_cb31ca493dd287f5
 * sample_id: seed_121_codenet_snippet_cb31ca493dd287f5
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
void seed_fn_121_codenet_snip(const _Float16 *restrict a, float *restrict dp0, float *restrict dp1, int n) {
    if (n <= 0) {
        return;
    }
    float p0 = (float)a[0];
    dp0[0] = 1.0f - p0;
    dp1[0] = p0;
    for (int i = 1; i < n; i++) {
        float p = (float)a[i];
        dp0[i] = dp0[i - 1] * (1.0f - p);
    }
    for (int i = 1; i < n; i++) {
        float p = (float)a[i];
        dp1[i] = dp1[i - 1] * (1.0f - p) + dp0[i - 1] * p;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_121_codenet_snip(const _Float16 *restrict a, float *restrict dp0, float *restrict dp1, int n) {
    if (n <= 0) return;

    // Compute inclusive scan over pairs (P=p, Q=1-p) with associative combine:
    // (P1,Q1) ⊗ (P2,Q2) = (P1*Q2 + Q1*P2, Q1*Q2)
    // The prefix at i yields dp1[i]=P_prefix, dp0[i]=Q_prefix.
    float carry_p = 0.0f; // P for identity
    float carry_q = 1.0f; // Q for identity

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t p16 = __riscv_vle16_v_f16m1(a + i, vl);
        vfloat32m2_t p = __riscv_vfwcvt_f_f_v_f32m2(p16, vl);

        vfloat32m2_t vzero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t vone = __riscv_vfmv_v_f_f32m2(1.0f, vl);

        vfloat32m2_t P = p;
        vfloat32m2_t Q = __riscv_vfsub_vv_f32m2(vone, p, vl); // 1 - p

        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat32m2_t P_shift = __riscv_vslideup_vx_f32m2(vzero, P, off, vl);
            vfloat32m2_t Q_shift = __riscv_vslideup_vx_f32m2(vone, Q, off, vl);

            vfloat32m2_t term1 = __riscv_vfmul_vv_f32m2(P, Q_shift, vl);
            vfloat32m2_t term2 = __riscv_vfmul_vv_f32m2(Q, P_shift, vl);
            P = __riscv_vfadd_vv_f32m2(term1, term2, vl);
            Q = __riscv_vfmul_vv_f32m2(Q, Q_shift, vl);
        }

        vfloat32m2_t out_q = __riscv_vfmul_vf_f32m2(Q, carry_q, vl);
        vfloat32m2_t out_p = __riscv_vfmul_vf_f32m2(P, carry_q, vl);
        out_p = __riscv_vfadd_vv_f32m2(out_p, __riscv_vfmul_vf_f32m2(Q, carry_p, vl), vl);

        __riscv_vse32_v_f32m2(dp0 + i, out_q, vl);
        __riscv_vse32_v_f32m2(dp1 + i, out_p, vl);

        const size_t last = vl - 1;
        carry_q = __riscv_vfmv_f_s_f32m2_f32(__riscv_vslidedown_vx_f32m2(out_q, last, vl));
        carry_p = __riscv_vfmv_f_s_f32m2_f32(__riscv_vslidedown_vx_f32m2(out_p, last, vl));

        i += (int)vl;
    }
}
