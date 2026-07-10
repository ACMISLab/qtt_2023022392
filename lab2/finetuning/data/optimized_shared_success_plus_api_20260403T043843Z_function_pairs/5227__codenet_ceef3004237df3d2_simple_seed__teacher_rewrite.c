/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5227
 * Dataset record id: teacher::codenet_ceef3004237df3d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_ceef3004237df3d2_simple_seed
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
double rvv_seed_min_cost_fp(const float *restrict cxs, long long N, double X) {
    if (!cxs || N <= 0) return 0.0;

    double ans = 1e300;

    for (long long k = 1; k <= N; ++k) {
        double cAns = X * (double)k;
        long long iters = (N + k - 1) / k;  /* ceil((double)N / k) */

        for (long long i = 0; i < iters; ++i) {
            long long b = N - k * i - 1;
            double cur = (double)cxs[b];
            double prev = (b >= k) ? (double)cxs[b - k] : 0.0;
            double clen = cur - prev;
            double w = (i == 0) ? 5.0 : (double)(2 * i + 3);
            cAns += clen * w;
        }

        ans = (cAns < ans) ? cAns : ans;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_min_cost_fp(const float *restrict cxs, long long N, double X)
{
    if (!cxs || N <= 0) return 0.0;

    const double base = 5.0 * (double)cxs[N - 1];
    double ans = 1e300;

    for (long long k = 1; k <= N; ++k) {
        double cAns = X * (double)k + base;

        long long iters = (N + k - 1) / k;
        long long count = iters - 2;
        if (count > 0) {
            const float *ptr = cxs + (N - 1) - 2 * k;
            ptrdiff_t stride = -(ptrdiff_t)k * (ptrdiff_t)sizeof(float);

            long long remaining = count;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v = __riscv_vlse32_v_f32m1(ptr, stride, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                ptr -= (ptrdiff_t)k * (ptrdiff_t)vl;
                remaining -= (long long)vl;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vinit, vlmax);
            float sumf = 0.0f;
            __riscv_vse32_v_f32m1(&sumf, vsum, 1);
            cAns += 2.0 * (double)sumf;
        }

        if (cAns < ans) ans = cAns;
    }

    return ans;
}
