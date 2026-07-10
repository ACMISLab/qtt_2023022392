/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4931
 * Dataset record id: teacher::codenet_c0fcf58fa7486610_simple_seed::grounded_direct_v1
 * sample_id: codenet_c0fcf58fa7486610_simple_seed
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
double rvv_simple_seed_fp_v1(float *restrict out, int n, int k)
{
    double ans = 0.0;
    if (n <= 0) return 0.0;

    for (int i = 1; i <= n; ++i) {
        int j = i;
        double p = 1.0;
        while (j < k) {
            j <<= 1;
            p *= 0.5;
        }
        ans += p;
        out[i - 1] = (float)p;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(float *restrict out, int n, int k)
{
    if (n <= 0) return 0.0;

    if (k <= 1) {
        int idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
            vfloat32m1_t v = __riscv_vfmv_v_f_f32m1(1.0f, vl);
            __riscv_vse32_v_f32m1(out + idx, v, vl);
            idx += (int)vl;
        }
        return (double)n;
    }

    double ans = 0.0;

    uint64_t kk = (uint64_t)(uint32_t)k;
    int t_max = 0;
    uint64_t pow2 = 1;
    while (pow2 < kk && t_max < 62) {
        pow2 <<= 1;
        ++t_max;
    }

    double p = 1.0;
    for (int s = 0; s < t_max; ++s) p *= 0.5;

    for (int t = t_max; t >= 1; --t) {
        int64_t denom = (int64_t)1 << t;
        int64_t denom_prev = denom >> 1;
        int64_t L = ((int64_t)k + denom - 1) / denom;
        int64_t U = ((int64_t)k - 1) / denom_prev;

        if (L < 1) L = 1;
        if (U > (int64_t)n) U = (int64_t)n;

        if (L <= U) {
            int len = (int)(U - L + 1);
            ans += (double)len * p;

            float pf = (float)p;
            int idx = (int)L - 1;
            int end = (int)U;
            while (idx < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - idx));
                vfloat32m1_t v = __riscv_vfmv_v_f_f32m1(pf, vl);
                __riscv_vse32_v_f32m1(out + idx, v, vl);
                idx += (int)vl;
            }
        }

        p *= 2.0;
    }

    if (k <= n) {
        int len = n - k + 1;
        ans += (double)len;

        int idx = k - 1;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
            vfloat32m1_t v = __riscv_vfmv_v_f_f32m1(1.0f, vl);
            __riscv_vse32_v_f32m1(out + idx, v, vl);
            idx += (int)vl;
        }
    }

    return ans;
}
