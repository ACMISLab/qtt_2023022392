/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0227
 * Dataset record id: seed_245_codenet_snippet_54c00e7e66b9c4a5
 * sample_id: seed_245_codenet_snippet_54c00e7e66b9c4a5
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
double seed_fn_245_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict v, int n, int rounds) {
    double total = 0.0;
    int segments = 0;
    for (int t = 0; t < rounds; ++t) {
        int base = t * n;
        for (int i = 1; i < n; ++i) {
            int a = v[base + i - 1];
            int b = v[base + i];
            float xa = (float)x[a];
            float xb = (float)x[b];
            float ya = (float)y[a];
            float yb = (float)y[b];
            float dx = xb - xa;
            float dy = yb - ya;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 3; ++k) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            total += (double)r;
            ++segments;
        }
    }
    return segments > 0 ? total / (double)segments : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_245_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y,
                                const int *restrict v, int n, int rounds) {
    double total = 0.0;
    long long segments = 0;

    if (n > 1 && rounds > 0) {
        segments = (long long)rounds * (long long)(n - 1);

        const float half = 0.5f;
        const float eps = 1.0e-12f;
        const int seg = n - 1;

        size_t vlmax = __riscv_vsetvl_e32m2((size_t)seg);
        vfloat64m4_t vsum = __riscv_vfmv_v_f_f64m4(0.0, vlmax);

        for (int t = 0; t < rounds; ++t) {
            const int *vbase = v + (ptrdiff_t)t * n;
            for (int i = 1; i < n;) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(n - i));

                vuint32m2_t ia = __riscv_vle32_v_u32m2((const uint32_t *)(vbase + i - 1), vl);
                vuint32m2_t ib = __riscv_vle32_v_u32m2((const uint32_t *)(vbase + i), vl);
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
                for (int k = 0; k < 3; ++k) {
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
        total = __riscv_vfmv_f_s_f64m1_f64(vres);
    }

    return segments > 0 ? total / (double)segments : 0.0;
}
