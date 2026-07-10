/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5728
 * Dataset record id: teacher::codenet_eb0cfd2f19061710_simple_seed::grounded_direct_v1
 * sample_id: codenet_eb0cfd2f19061710_simple_seed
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
float simple_seed(const float *arr, int n, float *dp) {
    if (n <= 0) {
        dp[0] = 1.0f;
        return 1.0f;
    }
    int half = (n + 1) / 2;
    dp[0] = 1.0f;
    float sum_high = 0.0f;
    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;
        float p = arr[i];
        float q = 1.0f - p;
        for (int j = i; j >= 1; --j) {
            float oldv = dp[j];
            float newv = oldv * q + dp[j - 1] * p;
            dp[j] = newv;
            if (j >= half) sum_high += newv - oldv;
        }
        dp[0] *= q;
    }
    return sum_high;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed(const float *arr, int n, float *dp)
{
    if (n <= 0) {
        dp[0] = 1.0f;
        return 1.0f;
    }

    int half = (n + 1) / 2;
    dp[0] = 1.0f;
    float sum_high = 0.0f;

    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;

        float p = arr[i];
        float q = 1.0f - p;

        if (i >= half) {
            size_t vl_acc = __riscv_vsetvl_e32m1((size_t)(i - half + 1));
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl_acc);

            int jh = i;
            while (jh >= half) {
                size_t avl = (size_t)(jh - half + 1);
                size_t vl = __riscv_vsetvl_e32m1(avl);
                int base = jh - (int)vl + 1;

                vfloat32m1_t v_old = __riscv_vle32_v_f32m1(dp + base, vl);
                vfloat32m1_t v_prev = __riscv_vle32_v_f32m1(dp + base - 1, vl);

                vfloat32m1_t v_old_q = __riscv_vfmul_vf_f32m1(v_old, q, vl);
                vfloat32m1_t v_prev_p = __riscv_vfmul_vf_f32m1(v_prev, p, vl);
                vfloat32m1_t v_new = __riscv_vfadd_vv_f32m1(v_old_q, v_prev_p, vl);

                vfloat32m1_t vdelta = __riscv_vfsub_vv_f32m1(v_new, v_old, vl);
                vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vdelta, vl);
                __riscv_vse32_v_f32m1(dp + base, v_new, vl);

                jh = base - 1;
            }

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl_acc);
            sum_high += __riscv_vfmv_f_s_f32m1_f32(vsum);
        }

        int jl = (half > 1) ? (half - 1) : 0;
        if (jl > i) jl = i;

        while (jl >= 1) {
            size_t avl = (size_t)jl;
            size_t vl = __riscv_vsetvl_e32m1(avl);
            int base = jl - (int)vl + 1;

            vfloat32m1_t v_old = __riscv_vle32_v_f32m1(dp + base, vl);
            vfloat32m1_t v_prev = __riscv_vle32_v_f32m1(dp + base - 1, vl);

            vfloat32m1_t v_old_q = __riscv_vfmul_vf_f32m1(v_old, q, vl);
            vfloat32m1_t v_prev_p = __riscv_vfmul_vf_f32m1(v_prev, p, vl);
            vfloat32m1_t v_new = __riscv_vfadd_vv_f32m1(v_old_q, v_prev_p, vl);

            __riscv_vse32_v_f32m1(dp + base, v_new, vl);

            jl = base - 1;
        }

        dp[0] *= q;
    }

    return sum_high;
}
