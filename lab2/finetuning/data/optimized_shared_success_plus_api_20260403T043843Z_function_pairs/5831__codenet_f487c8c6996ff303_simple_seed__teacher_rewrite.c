/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5831
 * Dataset record id: teacher::codenet_f487c8c6996ff303_simple_seed::grounded_direct_v1
 * sample_id: codenet_f487c8c6996ff303_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, float *restrict b, int n, unsigned int k)
{
    double ans = 0.0;

    for (int i = 0; i < n; ++i) {
        unsigned int denom = (unsigned int)(i + 1);
        unsigned long long need = (denom != 0u) ? (((unsigned long long)k + (unsigned long long)denom - 1ull) / (unsigned long long)denom) : 0ull;

        unsigned long long f = 1ull;
        if (need > 1ull) {
            unsigned long long v = need - 1ull;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            v |= v >> 32;
            f = v + 1ull;
        }

        double term = 1.0 / ((double)n * (double)f);
        ans += term;
        b[i] = a[i] + (float)term;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, float *restrict b, int n, unsigned int k)
{
    if (n <= 0) {
        return 0.0;
    }

    const unsigned long long k64 = (unsigned long long)k;
    const double inv_n = 1.0 / (double)n;

    const size_t vl_max = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vl_max);

    for (int i = 0; i < n;) {
        unsigned long long denom = (unsigned long long)i + 1ull;
        unsigned long long f = 1ull;
        unsigned long long denom_end = (unsigned long long)n;

        if (k64 != 0ull) {
            unsigned long long need = (k64 + denom - 1ull) / denom;
            if (need > 1ull) {
                unsigned long long v = need - 1ull;
                v |= v >> 1;
                v |= v >> 2;
                v |= v >> 4;
                v |= v >> 8;
                v |= v >> 16;
                v |= v >> 32;
                f = v + 1ull;

                unsigned long long dmax = (k64 + k64 - 1ull) / f;
                if (dmax < denom) {
                    dmax = denom;
                }
                if (dmax < denom_end) {
                    denom_end = dmax;
                }
            }
        }

        const double term = inv_n / (double)f;
        const float termf = (float)term;
        const int i_end = (int)denom_end;

        while (i < i_end) {
            size_t remaining = (size_t)(i_end - i);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
            vfloat32m1_t vtf = __riscv_vfmv_v_f_f32m1(termf, vl);
            vfloat32m1_t vbv = __riscv_vfadd_vv_f32m1(va, vtf, vl);
            __riscv_vse32_v_f32m1(b + i, vbv, vl);

            vfloat64m2_t vtd = __riscv_vfmv_v_f_f64m2(term, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, vtd, vl);

            i += (int)vl;
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vl_max);
    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, vred, 1);
    return ans;
}
