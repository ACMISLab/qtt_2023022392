/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0224
 * Dataset record id: seed_242_codenet_snippet_5aaba16ddf3358ac
 * sample_id: seed_242_codenet_snippet_5aaba16ddf3358ac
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
double seed_fn_242_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict p, int N, int cnt) {
    double ans = 0.0;
    for (int j = 0; j < cnt; j++) {
        double dist = 0.0;
        int base = j * N;
        for (int i = 0; i + 1 < N; i++) {
            int a = p[base + i];
            int b = p[base + i + 1];
            float xa = (float)x[a];
            float xb = (float)x[b];
            float ya = (float)y[a];
            float yb = (float)y[b];
            float dx = xb - xa;
            float dy = yb - ya;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 4; k++) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            dist += (double)r;
        }
        ans += dist;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_242_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y,
                                const int *restrict p, int N, int cnt) {
    if (N <= 1 || cnt <= 0) {
        return 0.0;
    }

    const float half = 0.5f;
    const float eps = 1.0e-12f;
    const int seg = N - 1;

    size_t vlmax = __riscv_vsetvl_e32m2((size_t)seg);
    vfloat64m4_t vsum = __riscv_vfmv_v_f_f64m4(0.0, vlmax);

    for (int j = 0; j < cnt; ++j) {
        const int *pbase = p + (ptrdiff_t)j * N;
        for (int i = 0; i < seg;) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(seg - i));

            vuint32m2_t ia = __riscv_vle32_v_u32m2((const uint32_t *)(pbase + i), vl);
            vuint32m2_t ib = __riscv_vle32_v_u32m2((const uint32_t *)(pbase + i + 1), vl);
            ia = __riscv_vsll_vx_u32m2(ia, 1, vl);
            ib = __riscv_vsll_vx_u32m2(ib, 1, vl);

            vfloat16m1_t x_a_f16 = __riscv_vluxei32_v_f16m1(x, ia, vl);
            vfloat16m1_t x_b_f16 = __riscv_vluxei32_v_f16m1(x, ib, vl);
            vfloat16m1_t y_a_f16 = __riscv_vluxei32_v_f16m1(y, ia, vl);
            vfloat16m1_t y_b_f16 = __riscv_vluxei32_v_f16m1(y, ib, vl);

            vfloat32m2_t xa = __riscv_vfwcvt_f_f_v_f32m2(x_a_f16, vl);
            vfloat32m2_t xb = __riscv_vfwcvt_f_f_v_f32m2(x_b_f16, vl);
            vfloat32m2_t ya = __riscv_vfwcvt_f_f_v_f32m2(y_a_f16, vl);
            vfloat32m2_t yb = __riscv_vfwcvt_f_f_v_f32m2(y_b_f16, vl);

            vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(xb, xa, vl);
            vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(yb, ya, vl);

            vfloat32m2_t dx2 = __riscv_vfmul_vv_f32m2(dx, dx, vl);
            vfloat32m2_t dy2 = __riscv_vfmul_vv_f32m2(dy, dy, vl);
            vfloat32m2_t s = __riscv_vfadd_vv_f32m2(dx2, dy2, vl);

            vfloat32m2_t r = __riscv_vfmax_vf_f32m2(s, 0.0f, vl);
            for (int k = 0; k < 4; ++k) {
                vfloat32m2_t denom = __riscv_vfadd_vf_f32m2(r, eps, vl);
                vfloat32m2_t q = __riscv_vfdiv_vv_f32m2(s, denom, vl);
                vfloat32m2_t sum = __riscv_vfadd_vv_f32m2(r, q, vl);
                r = __riscv_vfmul_vf_f32m2(sum, half, vl);
            }

            vfloat64m4_t r64 = __riscv_vfwcvt_f_f_v_f64m4(r, vl);
            vsum = __riscv_vfadd_vv_f64m4_tu(vsum, vsum, r64, vl);
            i += (int)vl;
        }
    }

    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredosum_vs_f64m4_f64m1(vsum, v0, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
