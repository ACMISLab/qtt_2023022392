/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1472
 * Dataset record id: teacher::codenet_35116c8ba6a441b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_35116c8ba6a441b7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
double rvv_seed_dp_update_fp(float (*restrict dp)[3000], const float *restrict ar, int n)
{
    for (int i = 1; i < n; ++i) {
        const float ai = ar[i];
        const float one_minus_ai = 1.0f - ai;

        float *restrict cur = dp[i];
        const float *restrict prev = dp[i - 1];

        cur[0] += prev[0] * one_minus_ai;
        for (int j = 1; j < 3000; ++j) {
            cur[j] += prev[j] * one_minus_ai + prev[j - 1] * ai;
        }
    }

    double ans = 0.0;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_dp_update_fp(float (*restrict dp)[3000], const float *restrict ar, int n)
{
    for (int i = 1; i < n; ++i) {
        const float ai = ar[i];
        const float one_minus_ai = 1.0f - ai;

        float *restrict cur = dp[i];
        const float *restrict prev = dp[i - 1];

        cur[0] += prev[0] * one_minus_ai;

        int j = 1;
        while (j < 3000) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(3000 - j));

            vfloat32m1_t vprev = __riscv_vle32_v_f32m1(prev + j, vl);
            vfloat32m1_t vprev_m1 = __riscv_vle32_v_f32m1(prev + (j - 1), vl);
            vfloat32m1_t vcur = __riscv_vle32_v_f32m1(cur + j, vl);

            vcur = __riscv_vfmacc_vf_f32m1(vcur, one_minus_ai, vprev, vl);
            vcur = __riscv_vfmacc_vf_f32m1(vcur, ai, vprev_m1, vl);
            __riscv_vse32_v_f32m1(cur + j, vcur, vl);

            j += (int)vl;
        }
    }

    double ans = 0.0;
    return ans;
}
