/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0219
 * Dataset record id: seed_237_codenet_snippet_ac20cf3567b2f561
 * sample_id: seed_237_codenet_snippet_ac20cf3567b2f561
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
double seed_fn_237_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const _Float16 *restrict fact, int n) {
    long double ans = 0.0L;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            float xi = (float)x[i];
            float yi = (float)y[i];
            float xj = (float)x[j];
            float yj = (float)y[j];
            float dx = xi - xj;
            float dy = yi - yj;
            long double dis = (long double)__builtin_sqrtf(dx * dx + dy * dy);
            ans += dis * 2.0L;
        }
    }
    if (n > 0) {
        long double f1 = (long double)((float)fact[n - 1]);
        long double f2 = (long double)((float)fact[n]);
        ans *= f1;
        if (f2 != 0.0L) {
            ans /= f2;
        }
    }
    return (double)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_237_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const _Float16 *restrict fact, int n) {
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < n; ++i) {
        float xi = (float)x[i];
        float yi = (float)y[i];
        vfloat32m1_t vxi = __riscv_vfmv_v_f_f32m1(xi, vlmax);
        vfloat32m1_t vyi = __riscv_vfmv_v_f_f32m1(yi, vlmax);

        for (int j = i + 1; j < n;) {
            size_t vl = __riscv_vsetvl_e16mf2((size_t)(n - j));
            vfloat16mf2_t xh = __riscv_vle16_v_f16mf2(x + j, vl);
            vfloat16mf2_t yh = __riscv_vle16_v_f16mf2(y + j, vl);
            vfloat32m1_t xj = __riscv_vfwcvt_f_f_v_f32m1(xh, vl);
            vfloat32m1_t yj = __riscv_vfwcvt_f_f_v_f32m1(yh, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(vxi, xj, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(vyi, yj, vl);
            vfloat32m1_t dx2 = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            vfloat32m1_t dy2 = __riscv_vfmul_vv_f32m1(dy, dy, vl);
            vfloat32m1_t d2 = __riscv_vfadd_vv_f32m1(dx2, dy2, vl);
            vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(d2, vl);

            vfloat64m2_t dist64 = __riscv_vfwcvt_f_f_v_f64m2(dist, vl);
            vl = __riscv_vsetvl_e64m2(vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, dist64, vl);

            j += (int)vl;
        }
    }

    vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
    long double ans = (long double)__riscv_vfmv_f_s_f64m1_f64(red) * 2.0L;
    if (n > 0) {
        long double f1 = (long double)((float)fact[n - 1]);
        long double f2 = (long double)((float)fact[n]);
        ans *= f1;
        if (f2 != 0.0L) {
            ans /= f2;
        }
    }
    return (double)ans;
}
