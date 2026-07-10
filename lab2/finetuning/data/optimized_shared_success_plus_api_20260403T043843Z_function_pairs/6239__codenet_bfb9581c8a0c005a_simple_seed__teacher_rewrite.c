/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6239
 * Dataset record id: teacher::codenet_bfb9581c8a0c005a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_bfb9581c8a0c005a_simple_seed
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
void rvv_seed_digit_sum_f32(const float *restrict in, float *restrict out, int n) {
    int i = 0;
    while (i < n) {
        double v = (double)in[i];
        v = (v == v) ? v : 0.0;
        v = (v > 9223372036854775807.0) ? 9223372036854775807.0 : v;
        v = (v < -9223372036854775807.0) ? -9223372036854775807.0 : v;

        long long xi = (long long)v;
        unsigned long long x = (unsigned long long)(xi < 0 ? -xi : xi);

        long double suma = 0.0L;
        for (int k = 0; k < 20; ++k) {
            suma += (long double)(x % 10ULL);
            x /= 10ULL;
        }

        out[i] = (float)suma;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_digit_sum_f32(const float *restrict in, float *restrict out, int n)
{
    if (n <= 0) return;

    const double cap = 9223372036854775807.0;
    size_t i = 0;
    const size_t nn = (size_t)n;

    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vbool32_t m_nan = __riscv_vmfne_vv_f32m1_b32(vin, vin, vl);
        vin = __riscv_vfmerge_vfm_f32m1(vin, 0.0f, m_nan, vl);

        vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(vin, vl);
        vd = __riscv_vfmin_vf_f64m2(vd, cap, vl);
        vd = __riscv_vfmax_vf_f64m2(vd, -cap, vl);

        vint64m2_t xi = __riscv_vfcvt_x_f_v_i64m2(vd, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(xi, 0, vl);
        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t xneg = __riscv_vsub_vv_i64m2(vzero, xi, vl);
        vint64m2_t x = __riscv_vmerge_vvm_i64m2(xi, xneg, m_neg, vl);

        vfloat32m1_t suma = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (int k = 0; k < 20; ++k) {
            vint64m2_t rem = __riscv_vrem_vx_i64m2(x, 10, vl);
            vfloat64m2_t remd = __riscv_vfcvt_f_x_v_f64m2(rem, vl);
            vfloat32m1_t remf = __riscv_vfncvt_f_f_w_f32m1(remd, vl);
            suma = __riscv_vfadd_vv_f32m1(suma, remf, vl);
            x = __riscv_vdiv_vx_i64m2(x, 10, vl);
        }

        __riscv_vse32_v_f32m1(out + i, suma, vl);
        i += vl;
    }
}
