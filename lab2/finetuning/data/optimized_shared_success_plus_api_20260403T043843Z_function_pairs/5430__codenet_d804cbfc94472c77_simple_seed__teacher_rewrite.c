/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5430
 * Dataset record id: teacher::codenet_d804cbfc94472c77_simple_seed::grounded_direct_v1
 * sample_id: codenet_d804cbfc94472c77_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict heads, int N, double *restrict dp) {
    if (N <= 0) return 0.0;

    const int stride = N + 1;

    dp[0 * stride + 0] = 1.0 - heads[0];
    if (stride > 1) dp[0 * stride + 1] = heads[0];

    for (int i = 1; i < N; i++) {
        const double h = heads[i];
        const double one_minus_h = 1.0 - h;
        const int prev = (i - 1) * stride;
        const int cur = i * stride;

        dp[cur + 0] = dp[prev + 0] * one_minus_h;
        dp[cur + (i + 1)] = dp[prev + i] * h;

        for (int j = 1; j <= i; j++) {
            dp[cur + j] = dp[prev + (j - 1)] * h + dp[prev + j] * one_minus_h;
        }
    }

    double sum = 0.0;
    {
        const int last = (N - 1) * stride;
        for (int j = 0; j <= N; j++) sum += dp[last + j];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict heads, int N,
                                             double *restrict dp)
{
    if (N <= 0) return 0.0;

    const int stride = N + 1;

    dp[0] = 1.0 - heads[0];
    dp[1] = heads[0];

    for (int i = 1; i < N; ++i) {
        const double h = heads[i];
        const double one_minus_h = 1.0 - h;

        double *cur_row = dp + (size_t)i * (size_t)stride;
        const double *prev_row = cur_row - stride;

        cur_row[0] = prev_row[0] * one_minus_h;
        cur_row[i + 1] = prev_row[i] * h;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j + 1));

            vfloat64m1_t vprev_jm1 =
                __riscv_vle64_v_f64m1(prev_row + (j - 1), vl);
            vfloat64m1_t vprev_j = __riscv_vle64_v_f64m1(prev_row + j, vl);

            vfloat64m1_t a = __riscv_vfmul_vf_f64m1(vprev_jm1, h, vl);
            vfloat64m1_t b =
                __riscv_vfmul_vf_f64m1(vprev_j, one_minus_h, vl);
            vfloat64m1_t vcur = __riscv_vfadd_vv_f64m1(a, b, vl);

            __riscv_vse64_v_f64m1(cur_row + j, vcur, vl);

            j += (int)vl;
        }
    }

    const double *last_row = dp + (size_t)(N - 1) * (size_t)stride;
    double sum = 0.0;
    for (int j = 0; j <= N; ++j) sum += last_row[j];
    return sum;
}
