/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0883
 * Dataset record id: teacher::codenet_178b193febb4a9d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_178b193febb4a9d1_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n, int x, float alpha, float beta)
{
    double sqrt(double);

    int is_prime = 1;
    if (x < 2 || (x % 2) == 0) {
        is_prime = 0;
    } else {
        int i = 3;
        double limit = sqrt((double)x);
        while (is_prime && (double)i <= limit) {
            if (x % i == 0) is_prime = 0;
            i += 2;
        }
    }

    int j = 0;
    while (j < n) {
        float v = in[j];
        out[j] = v * alpha + beta;
        j++;
    }

    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n, int x, float alpha, float beta)
{
    double sqrt(double);

    int is_prime = 1;
    if (x < 2 || (x % 2) == 0) {
        is_prime = 0;
    } else {
        int i = 3;
        double limit = sqrt((double)x);
        while (is_prime && (double)i <= limit) {
            if (x % i == 0) is_prime = 0;
            i += 2;
        }
    }

    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + j, vl);
        vfloat32m1_t vtmp = __riscv_vfmul_vf_f32m1(vin, alpha, vl);
        vfloat32m1_t vout = __riscv_vfadd_vf_f32m1(vtmp, beta, vl);
        __riscv_vse32_v_f32m1(out + j, vout, vl);
        j += (int)vl;
    }

    return is_prime;
}
