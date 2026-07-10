/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3129
 * Dataset record id: teacher::codenet_76259a526229e582_simple_seed::grounded_direct_v1
 * sample_id: codenet_76259a526229e582_simple_seed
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
float simple_seed(const float *p, int n, float *dp) {
    dp[0] = 1.0f;
    for (int i = 0; i < n; ++i) {
        float pi = p[i];
        float qi = 1.0f - pi;
        dp[i + 1] = 0.0f;
        for (int j = i; j >= 0; --j) {
            float prev = dp[j];
            float next = dp[j + 1];
            dp[j + 1] = next + pi * prev;
            dp[j] = qi * prev;
        }
    }
    return dp[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed(const float *p, int n, float *dp)
{
    dp[0] = 1.0f;
    if (n <= 0) {
        return dp[0];
    }

    for (int i = 0; i < n; ++i) {
        float pi = p[i];
        float qi = 1.0f - pi;

        int end = i + 1;
        dp[end] = 0.0f;

        int k = end;
        while (k > 0) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)k);
            int start = k - (int)vl + 1;

            vfloat32m4_t vcur = __riscv_vle32_v_f32m4(dp + start, vl);
            vfloat32m4_t vprev = __riscv_vle32_v_f32m4(dp + start - 1, vl);

            vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vcur, qi, vl);
            vout = __riscv_vfmacc_vf_f32m4(vout, pi, vprev, vl);
            __riscv_vse32_v_f32m4(dp + start, vout, vl);

            k = start - 1;
        }

        dp[0] = dp[0] * qi;
    }

    return dp[n];
}
