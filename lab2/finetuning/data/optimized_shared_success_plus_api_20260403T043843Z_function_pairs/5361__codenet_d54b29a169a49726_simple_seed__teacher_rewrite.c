/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5361
 * Dataset record id: teacher::codenet_d54b29a169a49726_simple_seed::grounded_direct_v1
 * sample_id: codenet_d54b29a169a49726_simple_seed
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
double average_f64(const double *restrict a, int n) {
    if (n <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += a[i];
    }
    return sum * (1.0 / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double average_f64(const double *restrict a, int n)
{
    if (n <= 0) return 0.0;

    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e64m1(nn);

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e64m1(nn - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(a + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
        i += vl;
    }

    vfloat64m1_t s0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(vacc, s0, vlmax);
    double sum;
    __riscv_vse64_v_f64m1(&sum, red, 1);
    return sum * (1.0 / (double)n);
}
