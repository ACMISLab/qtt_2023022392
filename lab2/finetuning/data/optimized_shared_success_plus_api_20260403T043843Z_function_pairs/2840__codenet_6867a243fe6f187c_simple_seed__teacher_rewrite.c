/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2840
 * Dataset record id: teacher::codenet_6867a243fe6f187c_simple_seed::grounded_direct_v1
 * sample_id: codenet_6867a243fe6f187c_simple_seed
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
double simple_seed_lp_distance_fp(const float *restrict x, const float *restrict y, int n, int p)
{
    extern double pow(double, double);
    extern double fabs(double);

    double temp = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double)x[i] - (double)y[i];
        temp += pow(fabs(d), (double)p);
    }
    return pow(temp, 1.0 / (double)p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_lp_distance_fp(const float *restrict x, const float *restrict y, int n, int p)
{
    double pow(double, double);
    double fabs(double);

    if (p == 1 || p == 2) {
        if (n <= 0) return 0.0;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

            vfloat64m2_t dx = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
            vfloat64m2_t dy = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
            vfloat64m2_t diff = __riscv_vfsub_vv_f64m2(dx, dy, vl);

            if (p == 1) {
                diff = __riscv_vfabs_v_f64m2(diff, vl);
            } else {
                diff = __riscv_vfmul_vv_f64m2(diff, diff, vl);
            }

            vacc = __riscv_vfadd_vv_f64m2(vacc, diff, vl);
            i += (int)vl;
        }

        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
        const double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
        if (p == 1) return sum;
        return pow(sum, 0.5);
    }

    double temp = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double)x[i] - (double)y[i];
        temp += pow(fabs(d), (double)p);
    }

    return pow(temp, 1.0 / (double)p);
}
