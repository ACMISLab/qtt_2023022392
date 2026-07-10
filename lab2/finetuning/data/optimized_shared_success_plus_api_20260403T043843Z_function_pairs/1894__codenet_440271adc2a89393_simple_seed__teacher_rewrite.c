/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1894
 * Dataset record id: teacher::codenet_440271adc2a89393_simple_seed::grounded_direct_v1
 * sample_id: codenet_440271adc2a89393_simple_seed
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
float dp_k_probability(const float *arr, int n, int k, float *dp)
{
    if (n < 0) n = 0;
    if (k < 0) k = 0;
    if (k > n) k = n;

    dp[0] = 1.0f;
    for (int j = 1; j <= k; ++j) dp[j] = 0.0f;

    for (int i = 0; i < n; ++i) {
        float p = arr[i];
        float q = 1.0f - p;
        int jmax = i + 1;
        if (jmax > k) jmax = k;
        for (int j = jmax; j >= 1; --j) dp[j] = dp[j - 1] * p + dp[j] * q;
        dp[0] *= q;
    }

    return dp[k];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float dp_k_probability(const float *arr, int n, int k, float *dp)
{
    if (n < 0) n = 0;
    if (k < 0) k = 0;
    if (k > n) k = n;

    dp[0] = 1.0f;
    for (int j = 1; j <= k; ++j) dp[j] = 0.0f;

    for (int i = 0; i < n; ++i) {
        float p = arr[i];
        float q = 1.0f - p;
        int jmax = i + 1;
        if (jmax > k) jmax = k;

        int j = jmax;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat32m1_t vprev = __riscv_vle32_v_f32m1(dp + (start - 1), vl);
            vfloat32m1_t vcur = __riscv_vle32_v_f32m1(dp + start, vl);

            vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vcur, q, vl);
            vout = __riscv_vfmacc_vf_f32m1(vout, p, vprev, vl);

            __riscv_vse32_v_f32m1(dp + start, vout, vl);
            j -= (int)vl;
        }

        dp[0] *= q;
    }

    return dp[k];
}
