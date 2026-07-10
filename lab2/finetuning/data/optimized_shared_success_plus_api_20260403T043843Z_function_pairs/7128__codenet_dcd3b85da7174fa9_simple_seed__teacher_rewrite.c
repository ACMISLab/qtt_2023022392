/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7128
 * Dataset record id: teacher::codenet_dcd3b85da7174fa9_simple_seed::grounded_direct_v1
 * sample_id: codenet_dcd3b85da7174fa9_simple_seed
 * split: val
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
int codenet_simple_seed_fp_v1(int a, int *K, const float *restrict in, float *restrict out, int n, double (*f)(int))
{
    double mn = 1e15;
    int na = -1;
    int d = 1;

    while (a * 10 >= d) {
        int t = (a / d + 1) * d + d - 1;
        double sn = f(t);
        if (sn < mn) {
            na = t;
            mn = sn;
        }
        d *= 10;
    }

    a = na;
    --(*K);

    {
        float alpha = (float)a;
        float beta = (float)(*K);
        for (int i = 0; i < n; ++i) {
            out[i] = in[i] * alpha + beta;
        }
    }

    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(int a, int *K, const float *restrict in, float *restrict out, int n, double (*f)(int))
{
    double mn = 1e15;
    int na = -1;
    int d = 1;

    while (a * 10 >= d) {
        int t = (a / d + 1) * d + d - 1;
        double sn = f(t);
        if (sn < mn) {
            na = t;
            mn = sn;
        }
        d *= 10;
    }

    a = na;
    --(*K);

    {
        float alpha = (float)a;
        float beta = (float)(*K);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(n - i));
            vfloat32m2_t vin = __riscv_vle32_v_f32m2(in + i, vl);
            vfloat32m2_t vout = __riscv_vfmul_vf_f32m2(vin, alpha, vl);
            vout = __riscv_vfadd_vf_f32m2(vout, beta, vl);
            __riscv_vse32_v_f32m2(out + i, vout, vl);
            i += (int)vl;
        }
    }

    return a;
}
