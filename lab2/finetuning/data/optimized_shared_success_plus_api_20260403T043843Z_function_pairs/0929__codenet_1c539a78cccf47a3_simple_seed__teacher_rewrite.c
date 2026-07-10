/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0929
 * Dataset record id: teacher::codenet_1c539a78cccf47a3_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c539a78cccf47a3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double sorted_top_mean_or_first(const double *a, int n, int A) {
    if (!a || n <= 0 || A <= 0) return 0.0;
    int k = (A < n) ? A : n;
    double sum = 0.0;
    for (int i = 0; i < k; ++i) sum += a[i];
    double mean = sum / (double)k;
    double diff = (A < n) ? (a[A] - a[0]) : 1.0;
    return (A >= n || diff != 0.0) ? mean : a[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sorted_top_mean_or_first(const double *a, int n, int A)
{
    if (!a || n <= 0 || A <= 0) return 0.0;

    int k = (A < n) ? A : n;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)k);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < k; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(k - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(a + i, vl);
        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vx, vl);
        i += (int)vl;
    }

    vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(
        vacc, __riscv_vfmv_v_f_f64m1(0.0, vlmax), vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, red, 1);

    double mean = sum / (double)k;
    double diff = (A < n) ? (a[A] - a[0]) : 1.0;
    return (A >= n || diff != 0.0) ? mean : a[0];
}
