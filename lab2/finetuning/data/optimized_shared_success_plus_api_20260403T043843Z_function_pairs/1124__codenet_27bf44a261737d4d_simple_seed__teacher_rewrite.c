/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1124
 * Dataset record id: teacher::codenet_27bf44a261737d4d_simple_seed::grounded_direct_v1
 * sample_id: codenet_27bf44a261737d4d_simple_seed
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
double f(const float *restrict x, const float *restrict y, int n, int p) {
    double pow(double, double);

    const int int_max = (int)(((unsigned int)~0u) >> 1);
    double D = 0.0;

    if (p != int_max) {
        for (int i = 0; i < n; i++) {
            double diff = (double)x[i] - (double)y[i];
            if (diff < 0.0) diff = -diff;
            D += pow(diff, (double)p);
        }
        D = pow(D, 1.0 / (double)p);
    } else {
        for (int i = 0; i < n; i++) {
            double diff = (double)x[i] - (double)y[i];
            if (diff < 0.0) diff = -diff;
            if (diff > D) D = diff;
        }
    }

    return D;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double f(const float *restrict x, const float *restrict y, int n, int p)
{
    double pow(double, double);

    const int int_max = (int)(((unsigned int)~0u) >> 1);
    double D = 0.0;

    if (p != int_max) {
        const double pd = (double)p;
        for (int i = 0; i < n; i++) {
            double diff = (double)x[i] - (double)y[i];
            if (diff < 0.0) diff = -diff;
            D += pow(diff, pd);
        }
        D = pow(D, 1.0 / pd);
    } else {
        if (n > 0) {
            int i = 0;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
            vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            while (i < n) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                const vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
                const vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
                const vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vy, vl);
                const vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vl);
                vmax = __riscv_vfmax_vv_f32m1(vmax, vabs, vl);
                i += (int)vl;
            }

            const vfloat32m1_t init = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            const vfloat32m1_t red = __riscv_vfredmax_vs_f32m1_f32m1(vmax, init, vlmax);
            float maxf = 0.0f;
            __riscv_vse32_v_f32m1(&maxf, red, 1);
            D = (double)maxf;
        }
    }

    return D;
}
