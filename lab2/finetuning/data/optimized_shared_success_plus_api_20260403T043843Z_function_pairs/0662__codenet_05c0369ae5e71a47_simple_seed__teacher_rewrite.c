/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0662
 * Dataset record id: teacher::codenet_05c0369ae5e71a47_simple_seed::grounded_direct_v1
 * sample_id: codenet_05c0369ae5e71a47_simple_seed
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
double codenet_simple_seed_fp_v1(const float *restrict p, int n, float mid, int use_mul3)
{
    long double ans = 0.0L;

    if (use_mul3) {
        for (int i = 0; i < n; ++i) {
            ans += (long double)p[i] * 3.0L;
        }
    } else {
        const long double ll_max = 9.223372036854775807e18L;
        for (int i = 0; i < n; ++i) {
            long double m = (long double)p[i] / (long double)mid;

            long double c;
            if (m != m) {
                c = m; /* NaN */
            } else if (m > ll_max || m < -ll_max) {
                c = m; /* avoid UB on cast; also keeps +/-inf */
            } else {
                long long t = (long long)m; /* trunc toward zero */
                long double tf = (long double)t;
                c = (m > 0.0L && m != tf) ? (tf + 1.0L) : tf;
            }

            ans += c - 1.0L;
        }
    }

    return (double)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(const float *restrict p, int n, float mid, int use_mul3)
{
    long double ans = 0.0L;

    if (use_mul3) {
        if (n > 0) {
            size_t vlmax = __riscv_vsetvlmax_e64m1();
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

            int i = 0;
            while (i < n) {
                size_t vl32 = __riscv_vsetvl_e32mf2((size_t)(n - i));
                vfloat32mf2_t vx32 = __riscv_vle32_v_f32mf2(p + i, vl32);

                size_t vl64 = __riscv_vsetvl_e64m1(vl32);
                vfloat64m1_t vx64 = __riscv_vfwcvt_f_f_v_f64m1(vx32, vl64);
                vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vx64, 3.0, vl64);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vprod, vl64);

                i += (int)vl32;
            }

            vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
            vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero1, vlmax);
            double sum_d = 0.0;
            __riscv_vse64_v_f64m1(&sum_d, vred, 1);
            ans = (long double)sum_d;
        }
    } else {
        const long double ll_max = 9.223372036854775807e18L;
        for (int i = 0; i < n; ++i) {
            long double m = (long double)p[i] / (long double)mid;

            long double c;
            if (m != m) {
                c = m; /* NaN */
            } else if (m > ll_max || m < -ll_max) {
                c = m; /* avoid UB on cast; also keeps +/-inf */
            } else {
                long long t = (long long)m; /* trunc toward zero */
                long double tf = (long double)t;
                c = (m > 0.0L && m != tf) ? (tf + 1.0L) : tf;
            }

            ans += c - 1.0L;
        }
    }

    return (double)ans;
}
