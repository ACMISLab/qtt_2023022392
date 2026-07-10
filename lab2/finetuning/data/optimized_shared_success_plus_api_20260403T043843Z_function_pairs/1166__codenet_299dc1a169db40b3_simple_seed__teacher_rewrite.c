/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1166
 * Dataset record id: teacher::codenet_299dc1a169db40b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_299dc1a169db40b3_simple_seed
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
double codenet_simple_seed_fp_v1(double *restrict a, long long n)
{
    for (long long i = 0; i < n; i++)
        a[i] = (double)(i + 1);

    long long fact = 1;
    for (long long i = 2; i <= n; i++)
        fact *= i;

    double sum = 0.0;
    if (n > 0) {
        long long i = 0;
        do {
            sum += a[i] / (double)fact;
            i++;
        } while (i < n);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(double *restrict a, long long n)
{
    long long fact = 1;
    for (long long i = 2; i <= n; i++)
        fact *= i;

    if (n <= 0) {
        return 0.0;
    }

    const double denom = (double)fact;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (long long i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vfloat64m1_t vindex = __riscv_vfcvt_f_xu_v_f64m1(vid, vl);
        vfloat64m1_t vval = __riscv_vfadd_vf_f64m1(vindex, (double)(i + 1), vl);

        __riscv_vse64_v_f64m1(a + i, vval, vl);

        vfloat64m1_t vq = __riscv_vfdiv_vf_f64m1(vval, denom, vl);
        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vq, vl);

        i += (long long)vl;
    }

    vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
