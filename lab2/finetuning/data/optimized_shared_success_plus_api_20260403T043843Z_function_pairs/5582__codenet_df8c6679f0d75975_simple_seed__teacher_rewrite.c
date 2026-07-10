/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5582
 * Dataset record id: teacher::codenet_df8c6679f0d75975_simple_seed::grounded_direct_v1
 * sample_id: codenet_df8c6679f0d75975_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(int n, const float *restrict in, float *restrict out)
{
    int a = n;
    int b = 0;
    while (n > 0)
    {
        b += n % 10;
        n /= 10;
    }

    double r = a / (double)b;
    float rf = (float)r;

    int i = 0;
    while (i < a)
    {
        out[i] = in[i] * rf;
        ++i;
    }

    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(int n, const float *restrict in, float *restrict out)
{
    int a = n;
    int b = 0;
    while (n > 0)
    {
        b += n % 10;
        n /= 10;
    }

    double r = a / (double)b;
    float rf = (float)r;

    if (a > 0)
    {
        size_t i = 0;
        const size_t nn = (size_t)a;
        while (i < nn)
        {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + i, vl);
            vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, rf, vl);
            __riscv_vse32_v_f32m1(out + i, vy, vl);
            i += vl;
        }
    }

    return r;
}
