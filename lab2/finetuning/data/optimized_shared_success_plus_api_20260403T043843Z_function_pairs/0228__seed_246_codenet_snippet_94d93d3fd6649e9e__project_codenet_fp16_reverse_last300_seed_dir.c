/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0228
 * Dataset record id: seed_246_codenet_snippet_94d93d3fd6649e9e
 * sample_id: seed_246_codenet_snippet_94d93d3fd6649e9e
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
double seed_fn_246_codenet_snip(const _Float16 *restrict X, const _Float16 *restrict Y, int N) {
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
        float xi = (float)X[i];
        float yi = (float)Y[i];
        for (int j = i + 1; j < N; j++) {
            float xj = (float)X[j];
            float yj = (float)Y[j];
            float dx = xj - xi;
            float dy = yj - yi;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 4; k++) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            sum += (2.0 * (double)r) / (double)N;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_246_codenet_snip(const _Float16 *restrict X, const _Float16 *restrict Y, int N) {
    if (N <= 1) return 0.0;

    const double dN = (double)N;
    double sum = 0.0;

    for (int i = 0; i < N; i++) {
        const float xi = (float)X[i];
        const float yi = (float)Y[i];

        const int start = i + 1;
        const int count = N - start;
        if (count <= 0) continue;

        size_t vlmax = __riscv_vsetvl_e64m4((size_t)count);
        vfloat64m4_t vacc = __riscv_vfmv_v_f_f64m4(0.0, vlmax);

        int j = start;
        while (j < N) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)(N - j));
            vfloat16m1_t x16 = __riscv_vle16_v_f16m1(X + j, vl);
            vfloat16m1_t y16 = __riscv_vle16_v_f16m1(Y + j, vl);

            vfloat32m2_t x32 = __riscv_vfwcvt_f_f_v_f32m2(x16, vl);
            vfloat32m2_t y32 = __riscv_vfwcvt_f_f_v_f32m2(y16, vl);
            vl = __riscv_vsetvl_e32m2(vl);

            vfloat32m2_t vxi = __riscv_vfmv_v_f_f32m2(xi, vl);
            vfloat32m2_t vyi = __riscv_vfmv_v_f_f32m2(yi, vl);

            vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(x32, vxi, vl);
            vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(y32, vyi, vl);

            vfloat32m2_t s = __riscv_vfmul_vv_f32m2(dx, dx, vl);
            s = __riscv_vfmacc_vv_f32m2(s, dy, dy, vl);

            vfloat32m2_t r = __riscv_vfmax_vf_f32m2(s, 0.0f, vl);
            for (int k = 0; k < 4; k++) {
                vfloat32m2_t denom = __riscv_vfadd_vf_f32m2(r, 1.0e-12f, vl);
                vfloat32m2_t q = __riscv_vfdiv_vv_f32m2(s, denom, vl);
                vfloat32m2_t rq = __riscv_vfadd_vv_f32m2(r, q, vl);
                r = __riscv_vfmul_vf_f32m2(rq, 0.5f, vl);
            }

            vfloat64m4_t r64 = __riscv_vfwcvt_f_f_v_f64m4(r, vl);
            vl = __riscv_vsetvl_e64m4(vl);
            vfloat64m4_t num = __riscv_vfmul_vf_f64m4(r64, 2.0, vl);
            vfloat64m4_t contrib = __riscv_vfdiv_vf_f64m4(num, dN, vl);
            vacc = __riscv_vfadd_vv_f64m4(vacc, contrib, vl);

            j += (int)vl;
        }

        vfloat64m1_t red = __riscv_vfredosum_vs_f64m4_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
        sum += __riscv_vfmv_f_s_f64m1_f64(red);
    }

    return sum;
}
