/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2074
 * Dataset record id: teacher::codenet_4a9db1d020244111_simple_seed::grounded_direct_v1
 * sample_id: codenet_4a9db1d020244111_simple_seed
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
long long codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n)
{
    double log10(double);

    int nn = (n > 0) ? n : 1;

    int d = (int)log10((double)nn) + 1;
    double MIN = 9.223372036854776e18;
    long long res = 0;

    for (long long i = 0; i <= (long long)d; i++) {
        long long p = 1;
        for (long long k = 0; k < i + 1; k++) p *= 10;

        long long cand = p * ((long long)nn / p + 1) - 1;
        double val = (double)cand;

        if (MIN > val) {
            MIN = val;
            res = cand;
        }
    }

    float scale = 1.0f / (1.0f + (float)(res & 1023LL));
    for (int i = 0; i < nn; i++) {
        float x = in[i];
        out[i] = x * scale;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n)
{
    double log10(double);

    int nn = (n > 0) ? n : 1;

    int d = (int)log10((double)nn) + 1;
    double MIN = 9.223372036854776e18;
    long long res = 0;

    for (long long i = 0; i <= (long long)d; i++) {
        long long p = 1;
        for (long long k = 0; k < i + 1; k++) p *= 10;

        long long cand = p * ((long long)nn / p + 1) - 1;
        double val = (double)cand;

        if (MIN > val) {
            MIN = val;
            res = cand;
        }
    }

    float scale = 1.0f / (1.0f + (float)(res & 1023LL));

    for (int i = 0; i < nn; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(nn - i));
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
        vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vx, scale, vl);
        __riscv_vse32_v_f32m4(out + i, vout, vl);
        i += (int)vl;
    }

    return res;
}
