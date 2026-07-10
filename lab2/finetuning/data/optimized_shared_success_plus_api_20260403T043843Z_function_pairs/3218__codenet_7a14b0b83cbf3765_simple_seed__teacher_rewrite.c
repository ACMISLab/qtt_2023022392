/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3218
 * Dataset record id: teacher::codenet_7a14b0b83cbf3765_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a14b0b83cbf3765_simple_seed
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
double simple_seed_fp_retry_v1(const double *xyDif, int n, double p) {
    extern double pow(double, double);
    extern double sqrt(double);
    double ans = 0.0;
    for (int i = 0; i < n; ++i) ans += pow(xyDif[i], p);
    if (p == 2.0) ans = sqrt(ans);
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_retry_v1(const double *xyDif, int n, double p)
{
    double pow(double, double);
    double sqrt(double);

    if (n <= 0) return 0.0;

    if (p == 2.0) {
        size_t i = 0;
        size_t n_left = (size_t)n;
        size_t vl = __riscv_vsetvl_e64m1(n_left);

        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);
        for (; i + vl <= n_left; i += vl) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(xyDif + i, vl);
            vacc = __riscv_vfmacc_vv_f64m1(vacc, vx, vx, vl);
        }

        double tail = 0.0;
        for (; i < n_left; ++i) {
            double x = xyDif[i];
            tail += x * x;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
        return sqrt(sum + tail);
    }

    double ans = 0.0;
    for (int i = 0; i < n; ++i) ans += pow(xyDif[i], p);
    return ans;
}
