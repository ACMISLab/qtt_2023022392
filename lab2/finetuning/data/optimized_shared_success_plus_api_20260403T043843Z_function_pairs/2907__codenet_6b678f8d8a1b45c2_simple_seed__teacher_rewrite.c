/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2907
 * Dataset record id: teacher::codenet_6b678f8d8a1b45c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_6b678f8d8a1b45c2_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict a, double q, int n, double *restrict b, int sum)
{
    extern double sqrt(double);
    double p = q / (double)n;
    double i = 0.0;

    for (int j = 0; j < n; ++j) {
        double k = a[j] - p;
        i = i + k * k;
    }

    b[sum] = sqrt(i / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict a, double q, int n, double *restrict b, int sum)
{
double sqrt(double);
    double p = q / (double)n;
    if (n <= 0) {
        b[sum] = sqrt(0.0 / (double)n);
        return;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + j, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(va, p, vl);
        vsum = __riscv_vfmacc_vv_f64m1(vsum, vdiff, vdiff, vl);
        j += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double acc = __riscv_vfmv_f_s_f64m1_f64(vred);

    b[sum] = sqrt(acc / (double)n);
}
