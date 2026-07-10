/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2149
 * Dataset record id: teacher::codenet_4df2d06559dd7595_variant_a::grounded_direct_v1
 * sample_id: codenet_4df2d06559dd7595_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double relax_strided_system(const double *A, const double *b, double *x, int n, int lda, int stride, double alpha) {
    if (!A || !b || !x || n <= 0 || lda < n) {
        return -1.0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    double l1_residual = 0.0;

    for (int i = 0; i < n; ++i) {
        const double *row = A + i * lda;
        double ax = 0.0;

        for (int j = 0; j < n; j += stride) {
            int block_end = j + stride;
            if (block_end > n) {
                block_end = n;
            }
            for (int k = j; k < block_end; ++k) {
                ax += row[k] * x[k];
            }
        }

        double r = b[i] - ax;
        if (r > 0.0) {
            x[i] += alpha * r;
        } else {
            x[i] += 0.5 * alpha * r;
        }

        l1_residual += (r >= 0.0) ? r : -r;
    }

    return l1_residual;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double relax_strided_system(const double *A, const double *b, double *x, int n, int lda, int stride, double alpha)
{
    if (!A || !b || !x || n <= 0 || lda < n) {
        return -1.0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    double l1_residual = 0.0;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);

    for (int i = 0; i < n; ++i) {
        const double *row = A + (ptrdiff_t)i * (ptrdiff_t)lda;
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        for (int k = 0; k < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - k));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(row + k, vl);
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + k, vl);
            vfloat64m1_t vp = __riscv_vfmul_vv_f64m1(va, vx, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vp, vl);
            k += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double ax = __riscv_vfmv_f_s_f64m1_f64(vred);

        double r = b[i] - ax;
        if (r > 0.0) {
            x[i] += alpha * r;
        } else {
            x[i] += 0.5 * alpha * r;
        }

        l1_residual += (r >= 0.0) ? r : -r;
    }

    return l1_residual;
}
