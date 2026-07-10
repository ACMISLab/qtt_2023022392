/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4913
 * Dataset record id: teacher::codenet_c02d29f70cc96e20_simple_seed::grounded_direct_v1
 * sample_id: codenet_c02d29f70cc96e20_simple_seed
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
double dis(int n, const float *restrict x, const float *restrict y, int p) {
    double pow(double, double);
    double fabs(double);

    if (n <= 0 || p <= 0) return 0.0;

    double absolute = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i] - (double)y[i];
        absolute += pow(fabs(d), (double)p);
    }
    return pow(absolute, 1.0 / (double)p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dis(int n, const float *restrict x, const float *restrict y, int p)
{
    double pow(double, double);
    double fabs(double);

    if (n <= 0 || p <= 0) return 0.0;

    if (p == 1 || p == 2) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vfloat32m1_t vxv = __riscv_vle32_v_f32m1(x + i, vlmax);
            vfloat32m1_t vyv = __riscv_vle32_v_f32m1(y + i, vlmax);
            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vxv, vyv, vlmax);
            if (p == 1) {
                vdiff = __riscv_vfabs_v_f32m1(vdiff, vlmax);
            } else {
                vdiff = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
            }
            vsum = __riscv_vfadd_vv_f32m1(vsum, vdiff, vlmax);
        }

        double tail = 0.0;
        for (; i < n; ++i) {
            double d = (double)x[i] - (double)y[i];
            if (p == 1) {
                tail += fabs(d);
            } else {
                tail += d * d;
            }
        }

        vfloat32m1_t vzero1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero1, vlmax);
        float sumf = 0.0f;
        __riscv_vse32_v_f32m1(&sumf, vred, 1);
        double absolute = (double)sumf + tail;
        return pow(absolute, 1.0 / (double)p);
    }

    double absolute = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i] - (double)y[i];
        absolute += pow(fabs(d), (double)p);
    }
    return pow(absolute, 1.0 / (double)p);
}
