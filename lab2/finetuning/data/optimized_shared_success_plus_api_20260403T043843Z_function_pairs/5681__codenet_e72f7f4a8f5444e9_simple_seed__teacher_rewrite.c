/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5681
 * Dataset record id: teacher::codenet_e72f7f4a8f5444e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_e72f7f4a8f5444e9_simple_seed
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
double minkowski_fp(const float *restrict x, const float *restrict y, int n, int p) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = (double)x[i] - (double)y[i];
        d += pow(fabs(diff), (double)p);
    }
    return pow(d, 1.0 / (double)p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowski_fp(const float *restrict x, const float *restrict y, int n, int p)
{
    double d = 0.0;

    if (p == 1 || p == 2 || p == 3 || p == 4) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        int vl_i = (int)vlmax;

        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 0;
        int vec_end = (vl_i > 0) ? ((n / vl_i) * vl_i) : 0;
        while (i < vec_end) {
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vlmax);
            vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vlmax);
            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vy, vlmax);

            vfloat32m1_t vval;
            if (p == 1) {
                vval = __riscv_vfabs_v_f32m1(vdiff, vlmax);
            } else if (p == 2) {
                vval = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
            } else if (p == 3) {
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vlmax);
                vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vabs, vabs, vlmax);
                vval = __riscv_vfmul_vv_f32m1(vsq, vabs, vlmax);
            } else {
                vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
                vval = __riscv_vfmul_vv_f32m1(vsq, vsq, vlmax);
            }

            vsum = __riscv_vfadd_vv_f32m1(vsum, vval, vlmax);
            i += vl_i;
        }

        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
        float part = 0.0f;
        __riscv_vse32_v_f32m1(&part, red, 1);
        d = (double)part;

        while (i < n) {
            float diff_f = x[i] - y[i];
            double diff = (double)diff_f;
            d += pow(fabs(diff), (double)p);
            i++;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            double diff = (double)x[i] - (double)y[i];
            d += pow(fabs(diff), (double)p);
        }
    }

    return pow(d, 1.0 / (double)p);
}
