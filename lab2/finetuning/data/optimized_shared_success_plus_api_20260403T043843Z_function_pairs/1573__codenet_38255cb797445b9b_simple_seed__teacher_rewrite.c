/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1573
 * Dataset record id: teacher::codenet_38255cb797445b9b_simple_seed::grounded_direct_v1
 * sample_id: codenet_38255cb797445b9b_simple_seed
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
double codenet_simple_seed_fp_v1(const double *restrict px, const double *restrict py, int n) {
    extern double sqrt(double);

    double ans = 0.0;
    double x = 0.0;
    double y = 0.0;

    for (int i = 0; i < n; ++i) {
        x += px[i];
        y += py[i];
        double v = sqrt(x * x + y * y);
        ans = (v > ans) ? v : ans;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(const double *restrict px, const double *restrict py, int n)
{
    extern double sqrt(double);

    if (n <= 0) {
        return 0.0;
    }

    double ans = 0.0;
    double x = 0.0;
    double y = 0.0;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i + (int)vlmax <= n) {
        double buf[vlmax];
        for (size_t k = 0; k < vlmax; ++k) {
            x += px[i + (int)k];
            y += py[i + (int)k];
            buf[k] = x * x + y * y;
        }

        vfloat64m1_t vz = __riscv_vle64_v_f64m1(buf, vlmax);
        vfloat64m1_t vr = __riscv_vfsqrt_v_f64m1(vz, vlmax);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vr, vlmax);
        i += (int)vlmax;
    }

    while (i < n) {
        x += px[i];
        y += py[i];
        double v = sqrt(x * x + y * y);
        ans = (v > ans) ? v : ans;
        i++;
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vreduced = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
    double out[1];
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_f64m1(out, vreduced, vl1);
    double v_ans = out[0];

    return (ans > v_ans) ? ans : v_ans;
}
