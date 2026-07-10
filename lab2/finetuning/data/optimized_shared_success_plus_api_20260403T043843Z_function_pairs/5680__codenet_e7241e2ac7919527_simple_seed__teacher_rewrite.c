/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5680
 * Dataset record id: teacher::codenet_e7241e2ac7919527_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7241e2ac7919527_simple_seed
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
int rvv_codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n, int num)
{
    double sqrt(double);

    int prime = 1;
    int divisor = 3;

    if (num <= 1) {
        prime = 0;
    } else if (num == 2) {
        prime = 1;
    } else if ((num & 1) == 0) {
        prime = 0;
    } else {
        double num_d = (double)num;
        int upperLimit = (int)(sqrt(num_d) + 1.0);

        while (divisor <= upperLimit) {
            if (num % divisor == 0)
                prime = 0;
            divisor += 2;
        }
    }

    {
        float scale = prime ? 1.0f : 0.0f;
        for (int i = 0; i < n; ++i) {
            out[i] = in[i] * scale;
        }
    }

    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n, int num)
{
    double sqrt(double);

    int prime = 1;
    int divisor = 3;

    if (num <= 1) {
        prime = 0;
    } else if (num == 2) {
        prime = 1;
    } else if ((num & 1) == 0) {
        prime = 0;
    } else {
        double num_d = (double)num;
        int upperLimit = (int)(sqrt(num_d) + 1.0);

        while (divisor <= upperLimit) {
            if (num % divisor == 0)
                prime = 0;
            divisor += 2;
        }
    }

    {
        float scale = prime ? 1.0f : 0.0f;
        if (n > 0) {
            size_t vlmax = __riscv_vsetvlmax_e32m1();
            int vl_i = (int)vlmax;

            int i = 0;
            int vec_end = (vl_i > 0) ? ((n / vl_i) * vl_i) : 0;
            while (i < vec_end) {
                vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vlmax);
                vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vlmax);
                __riscv_vse32_v_f32m1(out + i, vout, vlmax);
                i += vl_i;
            }
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
                vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vl);
                __riscv_vse32_v_f32m1(out + i, vout, vl);
                i += (int)vl;
            }
        }
    }

    return prime;
}
