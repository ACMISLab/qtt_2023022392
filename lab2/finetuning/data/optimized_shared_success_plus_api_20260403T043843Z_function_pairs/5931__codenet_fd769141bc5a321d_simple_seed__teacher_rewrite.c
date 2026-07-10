/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5931
 * Dataset record id: teacher::codenet_fd769141bc5a321d_simple_seed::grounded_direct_v1
 * sample_id: codenet_fd769141bc5a321d_simple_seed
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
double minkowski(const float *restrict x, const float *restrict y, int n, int p) {
    double pow(double, double);

    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = (double)x[i] - (double)y[i];
        diff = (diff < 0.0) ? -diff : diff;
        d += pow(diff, (double)p);
    }
    return pow(d, 1.0 / (double)p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowski(const float *restrict x, const float *restrict y, int n, int p)
{
    double pow(double, double);

    if (n <= 0) {
        return pow(0.0, 1.0 / (double)p);
    }

    if (p == 1 || p == 2 || p == 3 || p == 4) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vfloat64m2_t acc = __riscv_vfmv_v_f_f64m2(0.0, vl);

        int i = 0;
        for (; i + (int)vl <= n; i += (int)vl) {
            vfloat32m1_t vx32 = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vy32 = __riscv_vle32_v_f32m1(y + i, vl);

            vfloat64m2_t vx = __riscv_vfwcvt_f_f_v_f64m2(vx32, vl);
            vfloat64m2_t vy = __riscv_vfwcvt_f_f_v_f64m2(vy32, vl);
            vfloat64m2_t diff = __riscv_vfsub_vv_f64m2(vx, vy, vl);

            if (p != 2) {
                diff = __riscv_vfabs_v_f64m2(diff, vl);
            }

            vfloat64m2_t term;
            if (p == 1) {
                term = diff;
            } else if (p == 2) {
                term = __riscv_vfmul_vv_f64m2(diff, diff, vl);
            } else if (p == 3) {
                vfloat64m2_t sq = __riscv_vfmul_vv_f64m2(diff, diff, vl);
                term = __riscv_vfmul_vv_f64m2(sq, diff, vl);
            } else {
                vfloat64m2_t sq = __riscv_vfmul_vv_f64m2(diff, diff, vl);
                term = __riscv_vfmul_vv_f64m2(sq, sq, vl);
            }

            acc = __riscv_vfadd_vv_f64m2(acc, term, vl);
        }

        vfloat64m1_t vzero64 = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(acc, vzero64, vl);
        double d = 0.0;
        __riscv_vse64_v_f64m1(&d, red, 1);

        for (; i < n; ++i) {
            double diff = (double)x[i] - (double)y[i];
            diff = (diff < 0.0) ? -diff : diff;
            if (p == 1) {
                d += diff;
            } else if (p == 2) {
                d += diff * diff;
            } else if (p == 3) {
                d += diff * diff * diff;
            } else {
                double sq = diff * diff;
                d += sq * sq;
            }
        }

        if (p == 1) {
            return d;
        }
        return pow(d, 1.0 / (double)p);
    }

    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = (double)x[i] - (double)y[i];
        diff = (diff < 0.0) ? -diff : diff;
        d += pow(diff, (double)p);
    }

    return pow(d, 1.0 / (double)p);
}
