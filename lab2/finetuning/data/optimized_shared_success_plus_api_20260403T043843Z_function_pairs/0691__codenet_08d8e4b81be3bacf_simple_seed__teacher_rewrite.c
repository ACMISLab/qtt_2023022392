/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0691
 * Dataset record id: teacher::codenet_08d8e4b81be3bacf_simple_seed::grounded_direct_v1
 * sample_id: codenet_08d8e4b81be3bacf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double rvv_simple_seed_fp_v1(const float *restrict x, const float *restrict y, int n) {
    extern double cos(double);
    extern double sin(double);
    extern double sqrt(double);

    double ans = 0.0;
    const double pi = 3.14159265358979323846264338327950288;

    for (int theta = 0; theta <= 720; ++theta) {
        const double angle = (double)theta * pi / 360.0;
        const double xcos = cos(angle);
        const double ysin = sin(angle);

        double X = 0.0;
        double Y = 0.0;

        for (int i = 0; i < n; ++i) {
            const double xi = (double)x[i];
            const double yi = (double)y[i];
            const double dot = xcos * xi + ysin * yi;
            const double m = (dot > 0.0) ? 1.0 : 0.0;
            X += m * xi;
            Y += m * yi;
        }

        const double mag = sqrt(X * X + Y * Y);
        ans = (mag > ans) ? mag : ans;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(const float *restrict x, const float *restrict y, int n)
{
double cos(double);
double sin(double);
double sqrt(double);

    if (n <= 0) return 0.0;

    double ans = 0.0;
    const double pi = 3.14159265358979323846264338327950288;
    const double k = pi / 360.0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    for (int theta = 0; theta <= 720; ++theta) {
        const double angle = (double)theta * k;
        const double xcos = cos(angle);
        const double ysin = sin(angle);

        vfloat64m2_t vXacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
        vfloat64m2_t vYacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
        const vfloat64m2_t vzero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

            vfloat64m2_t x64 = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
            vfloat64m2_t y64 = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);

            vfloat64m2_t dot = __riscv_vfmul_vf_f64m2(x64, xcos, vl);
            vfloat64m2_t tmp = __riscv_vfmul_vf_f64m2(y64, ysin, vl);
            dot = __riscv_vfadd_vv_f64m2(dot, tmp, vl);

            vbool32_t pos = __riscv_vmfgt_vf_f64m2_b32(dot, 0.0, vl);
            vfloat64m2_t xs = __riscv_vmerge_vvm_f64m2(vzero, x64, pos, vl);
            vfloat64m2_t ys = __riscv_vmerge_vvm_f64m2(vzero, y64, pos, vl);

            vXacc = __riscv_vfadd_vv_f64m2(vXacc, xs, vl);
            vYacc = __riscv_vfadd_vv_f64m2(vYacc, ys, vl);

            i += (int)vl;
        }

        vfloat64m1_t vsum0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vXsum = __riscv_vfredosum_vs_f64m2_f64m1(vXacc, vsum0, vlmax);
        vfloat64m1_t vYsum = __riscv_vfredosum_vs_f64m2_f64m1(vYacc, vsum0, vlmax);

        double X;
        double Y;
        __riscv_vse64_v_f64m1(&X, vXsum, 1);
        __riscv_vse64_v_f64m1(&Y, vYsum, 1);

        const double mag = sqrt(X * X + Y * Y);
        ans = (mag > ans) ? mag : ans;
    }

    return ans;
}
