/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3803
 * Dataset record id: teacher::codenet_91da476485457c5f_simple_seed::grounded_direct_v1
 * sample_id: codenet_91da476485457c5f_simple_seed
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
long long next(long long n, const float *restrict in, float *restrict out, int len) {
    double acc = 0.0;
    for (int i = 0; i < len; ++i) {
        float v = in[i];
        out[i] = v;
        acc += (double)v;
    }

    long long ans = n;
    long long m = n % 1000003LL;
    if (m < 0) m = -m;
    double score = acc + (double)m * 1e-9;

    for (long long p = 10; p <= n && p > 0; p = (p <= n / 10) ? (p * 10) : (n + 1)) {
        long long rem = n % p;
        n -= rem;
        n += p - 1;

        long long m2 = n % 1000003LL;
        if (m2 < 0) m2 = -m2;
        double cand = acc + (double)m2 * 1e-9;

        if (cand < score) {
            ans = n;
            score = cand;
        }

        n -= p - 1;
        n += rem;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long next(long long n, const float *restrict in, float *restrict out, int len)
{
    double acc = 0.0;
    if (len > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(in + i, vl);
            __riscv_vse32_v_f32m1(out + i, v, vl);

            vfloat64m2_t v64 = __riscv_vfwcvt_f_f_v_f64m2(v, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, v64, vl);
            i += (int)vl;
        }

        vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(vacc, v0, vlmax);
        acc = __riscv_vfmv_f_s_f64m1_f64(red);
    }

    long long ans = n;
    long long m = n % 1000003LL;
    if (m < 0) m = -m;
    double score = acc + (double)m * 1e-9;

    for (long long p = 10; p <= n && p > 0; p = (p <= n / 10) ? (p * 10) : (n + 1)) {
        long long rem = n % p;
        n -= rem;
        n += p - 1;

        long long m2 = n % 1000003LL;
        if (m2 < 0) m2 = -m2;
        double cand = acc + (double)m2 * 1e-9;

        if (cand < score) {
            ans = n;
            score = cand;
        }

        n -= p - 1;
        n += rem;
    }

    return ans;
}
