/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1227
 * Dataset record id: teacher::codenet_2b68f72592fb7795_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b68f72592fb7795_simple_seed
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
double max_prefix_sum_mag2(const double *x, const double *y, int n, double *mag2_out) {
  double sumx = 0.0, sumy = 0.0, maxv = 0.0;
  if (!x || !y || n <= 0) return 0.0;
  for (int i = 0; i < n; ++i) {
    double xi = *(x + i);
    double yi = *(y + i);
    sumx += xi;
    sumy += yi;
    double mag2 = sumx * sumx + sumy * sumy;
    if (mag2_out) *(mag2_out + i) = mag2;
    maxv = (mag2 > maxv) ? mag2 : maxv;
  }
  return maxv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_prefix_sum_mag2(const double *x, const double *y, int n, double *mag2_out)
{
    if (!x || !y || n <= 0) {
        return 0.0;
    }

    double sumx = 0.0;
    double sumy = 0.0;

    if (mag2_out) {
        const uintptr_t m0 = (uintptr_t)(const void *)mag2_out;
        const uintptr_t m1 = m0 + (uintptr_t)n * (uintptr_t)sizeof(double);
        const uintptr_t x0 = (uintptr_t)(const void *)x;
        const uintptr_t x1 = x0 + (uintptr_t)n * (uintptr_t)sizeof(double);
        const uintptr_t y0 = (uintptr_t)(const void *)y;
        const uintptr_t y1 = y0 + (uintptr_t)n * (uintptr_t)sizeof(double);
        const int overlap_x = (m0 < x1) && (x0 < m1);
        const int overlap_y = (m0 < y1) && (y0 < m1);
        if (overlap_x || overlap_y) {
            double maxv = 0.0;
            for (int i = 0; i < n; ++i) {
                const double xi = x[i];
                const double yi = y[i];
                sumx += xi;
                sumy += yi;
                const double mag2 = sumx * sumx + sumy * sumy;
                mag2_out[i] = mag2;
                maxv = (mag2 > maxv) ? mag2 : maxv;
            }
            return maxv;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        const vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        const vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

        vfloat64m1_t vpx = vx;
        for (size_t off = 1; off < vl; off <<= 1) {
            const vfloat64m1_t vshift = __riscv_vslideup_vx_f64m1(vzero, vpx, off, vl);
            vpx = __riscv_vfadd_vv_f64m1(vpx, vshift, vl);
        }

        vfloat64m1_t vpy = vy;
        for (size_t off = 1; off < vl; off <<= 1) {
            const vfloat64m1_t vshift = __riscv_vslideup_vx_f64m1(vzero, vpy, off, vl);
            vpy = __riscv_vfadd_vv_f64m1(vpy, vshift, vl);
        }

        vpx = __riscv_vfadd_vf_f64m1(vpx, sumx, vl);
        vpy = __riscv_vfadd_vf_f64m1(vpy, sumy, vl);

        const vfloat64m1_t vlastx = __riscv_vslidedown_vx_f64m1(vpx, vl - 1, vl);
        const vfloat64m1_t vlasty = __riscv_vslidedown_vx_f64m1(vpy, vl - 1, vl);
        sumx = __riscv_vfmv_f_s_f64m1_f64(vlastx);
        sumy = __riscv_vfmv_f_s_f64m1_f64(vlasty);

        const vfloat64m1_t vx2 = __riscv_vfmul_vv_f64m1(vpx, vpx, vl);
        const vfloat64m1_t vy2 = __riscv_vfmul_vv_f64m1(vpy, vpy, vl);
        const vfloat64m1_t vmag2 = __riscv_vfadd_vv_f64m1(vx2, vy2, vl);

        if (mag2_out) {
            __riscv_vse64_v_f64m1(mag2_out + i, vmag2, vl);
        }

        vmax = __riscv_vfmax_vv_f64m1(vmax, vmag2, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    const vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    const vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
