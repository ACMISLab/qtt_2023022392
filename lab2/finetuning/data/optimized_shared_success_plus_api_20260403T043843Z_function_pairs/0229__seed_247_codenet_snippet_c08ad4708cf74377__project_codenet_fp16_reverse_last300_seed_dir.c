/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0229
 * Dataset record id: seed_247_codenet_snippet_c08ad4708cf74377
 * sample_id: seed_247_codenet_snippet_c08ad4708cf74377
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
double seed_fn_247_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict A, int N, int rounds) {
    double ans = 0.0;
    for (int t = 0; t < rounds; t++) {
        int base = t * N;
        for (int i = 0; i < N - 1; i++) {
            int ia = A[base + i] - 1;
            int ib = A[base + i + 1] - 1;
            float xa = (float)x[ia];
            float xb = (float)x[ib];
            float ya = (float)y[ia];
            float yb = (float)y[ib];
            float dx = xb - xa;
            float dy = yb - ya;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 3; k++) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            ans += (double)r;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_247_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict A, int N, int rounds) {
    if (N <= 1 || rounds <= 0) return 0.0;

    double ans = 0.0;
    const uint32_t *Au = (const uint32_t *)A;
    const int edges = N - 1;

    for (int t = 0; t < rounds; t++) {
        const uint32_t *row = Au + (ptrdiff_t)t * (ptrdiff_t)N;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)edges);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        int i = 0;
        while (i < edges) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(edges - i));

            vuint32m1_t via = __riscv_vle32_v_u32m1(row + i, vl);
            vuint32m1_t vib = __riscv_vle32_v_u32m1(row + i + 1, vl);
            via = __riscv_vsub_vx_u32m1(via, 1, vl);
            vib = __riscv_vsub_vx_u32m1(vib, 1, vl);

            vuint32m1_t offa = __riscv_vsll_vx_u32m1(via, 1, vl);
            vuint32m1_t offb = __riscv_vsll_vx_u32m1(vib, 1, vl);

            vfloat16mf2_t xa16 = __riscv_vluxei32_v_f16mf2(x, offa, vl);
            vfloat16mf2_t xb16 = __riscv_vluxei32_v_f16mf2(x, offb, vl);
            vfloat16mf2_t ya16 = __riscv_vluxei32_v_f16mf2(y, offa, vl);
            vfloat16mf2_t yb16 = __riscv_vluxei32_v_f16mf2(y, offb, vl);

            vfloat32m1_t xa = __riscv_vfwcvt_f_f_v_f32m1(xa16, vl);
            vfloat32m1_t xb = __riscv_vfwcvt_f_f_v_f32m1(xb16, vl);
            vfloat32m1_t ya = __riscv_vfwcvt_f_f_v_f32m1(ya16, vl);
            vfloat32m1_t yb = __riscv_vfwcvt_f_f_v_f32m1(yb16, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(xb, xa, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(yb, ya, vl);

            vfloat32m1_t s = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            s = __riscv_vfmacc_vv_f32m1(s, dy, dy, vl);

            vfloat32m1_t r = __riscv_vfmax_vf_f32m1(s, 0.0f, vl);
            for (int k = 0; k < 3; k++) {
                vfloat32m1_t denom = __riscv_vfadd_vf_f32m1(r, 1.0e-12f, vl);
                vfloat32m1_t q = __riscv_vfdiv_vv_f32m1(s, denom, vl);
                vfloat32m1_t rq = __riscv_vfadd_vv_f32m1(r, q, vl);
                r = __riscv_vfmul_vf_f32m1(rq, 0.5f, vl);
            }

            vfloat64m2_t r64 = __riscv_vfwcvt_f_f_v_f64m2(r, vl);
            vl = __riscv_vsetvl_e64m2(vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, r64, vl);

            i += (int)vl;
        }

        vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
        ans += __riscv_vfmv_f_s_f64m1_f64(red);
    }

    return ans;
}
