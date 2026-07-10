/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6380
 * Dataset record id: teacher::codenet_98de4f9f98189f9b_simple_seed::skeleton_first_v1
 * sample_id: codenet_98de4f9f98189f9b_simple_seed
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
double dist3(int n, const double *restrict a, const double *restrict b) {
    extern double cbrt(double);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        d = (d < 0.0) ? -d : d;
        sum += d * d * d;
    }
    return cbrt(sum);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist3(int n, const double *restrict a, const double *restrict b)
{
double cbrt(double);
    size_t nsz = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e64m1(nsz);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (size_t i = 0; i < nsz; ) {
        size_t vl = __riscv_vsetvl_e64m1(nsz - i);

        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);

        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(va, vb, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vd, vl);

        vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
        vfloat64m1_t v3 = __riscv_vfmul_vv_f64m1(v2, vabs, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, v3, vl);
        i += vl;
    }

    vfloat64m1_t vsum0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vsum0, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vsum);
    return cbrt(sum);
}
