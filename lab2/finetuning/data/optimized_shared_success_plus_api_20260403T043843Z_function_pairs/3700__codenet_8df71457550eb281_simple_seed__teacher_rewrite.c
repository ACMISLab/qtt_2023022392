/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3700
 * Dataset record id: teacher::codenet_8df71457550eb281_simple_seed::grounded_direct_v1
 * sample_id: codenet_8df71457550eb281_simple_seed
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
void codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, long long k)
{
    double ldexp(double, int);

    int i = 0;
    while (i < n) {
        int cnt = 0;
        long long p = (long long)(i + 1);
        while (p < k) {
            p *= 2;
            cnt++;
        }
        double d = ldexp(1.0, -cnt);
        out[i] = (float)((double)in[i] * d);
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, long long k)
{
    double ldexp(double, int);

    const int k_positive = (k > 0);
    const unsigned long long ku = (unsigned long long)k;

    int i = 0;
    while (i < n) {
        int cnt = 0;
        long long p = (long long)(i + 1);
        while (p < k) {
            p *= 2;
            cnt++;
        }

        float scale = (float)ldexp(1.0, -cnt);

        int range_end_excl = n;
        if (cnt > 0 && k_positive) {
            unsigned shift = (unsigned)(cnt - 1);
            unsigned long long denom = 1ULL << shift;
            unsigned long long ce = (ku + denom - 1ULL) / denom;
            long long next_i = (long long)ce - 1LL;
            if (next_i < (long long)n) range_end_excl = (int)next_i;
            if (range_end_excl <= i) range_end_excl = i + 1;
        }

        while (i < range_end_excl) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(range_end_excl - i));
            vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
            vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vl);
            __riscv_vse32_v_f32m1(out + i, vout, vl);
            i += (int)vl;
        }
    }
}
