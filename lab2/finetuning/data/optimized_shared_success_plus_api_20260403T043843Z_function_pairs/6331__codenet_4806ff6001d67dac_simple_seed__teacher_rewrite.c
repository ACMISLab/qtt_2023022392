/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6331
 * Dataset record id: teacher::codenet_4806ff6001d67dac_simple_seed::skeleton_first_v1
 * sample_id: codenet_4806ff6001d67dac_simple_seed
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
void rvv_seed_digits_sqrt_approx_f64(const double *restrict number,
                                     double *restrict out,
                                     int n,
                                     int significant_digits)
{
    for (int idx = 0; idx < n; ++idx) {
        double result = 0.0;
        double digitsOffset = 1.0;
        const double x = number[idx];

        for (int d = 0; d < significant_digits + 1; ++d) {
            while (x >= (result + digitsOffset) * (result + digitsOffset)) {
                result += digitsOffset;
            }
            digitsOffset /= 10.0;
        }

        out[idx] = result;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_digits_sqrt_approx_f64(const double *restrict number,
                                     double *restrict out,
                                     int n,
                                     int significant_digits)
{
    if (n <= 0) {
        return;
    }

    if (significant_digits < 0) {
        for (int i = 0; i < n; ++i) {
            out[i] = 0.0;
        }
        return;
    }

    double scale = 1.0;
    for (int d = 0; d < significant_digits; ++d) {
        scale *= 10.0;
    }
    const double inv_scale = 1.0 / scale;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(number + i, vl);
        vfloat64m1_t vs = __riscv_vfsqrt_v_f64m1(vx, vl);
        vfloat64m1_t vy = __riscv_vfmul_vf_f64m1(vs, scale, vl);

        vuint64m1_t vq = __riscv_vfcvt_xu_f_v_u64m1(vy, vl);
        vfloat64m1_t vtrunc = __riscv_vfcvt_f_xu_v_f64m1(vq, vl);
        vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vtrunc, inv_scale, vl);

        __riscv_vse64_v_f64m1(out + i, vout, vl);

        for (size_t j = 0; j < vl; ++j) {
            const double x = number[i + (int)j];
            if (!(x >= 0.0)) {
                out[i + (int)j] = 0.0;
            }
        }

        i += (int)vl;
    }
}
