/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3141
 * Dataset record id: teacher::codenet_76fd16eed38df713_simple_seed::grounded_direct_v1
 * sample_id: codenet_76fd16eed38df713_simple_seed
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
int simple_seed(int prime, const float *restrict in, float *restrict out, int n) {
    float sqrtf(float);
    float Asqrt = sqrtf((float)prime);

    int is_prime = 1;
    if (prime == 2) {
        is_prime = 1;
    } else if (prime <= 1 || (prime % 2) == 0) {
        is_prime = 0;
    }

    for (int i = 3; i <= Asqrt; i += 2) {
        int divisible = ((prime % i) == 0);
        is_prime = is_prime && (!divisible);
    }

    float keep = is_prime ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * keep;
    }

    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int prime, const float *restrict in, float *restrict out, int n)
{
    float sqrtf(float);
    float Asqrt = sqrtf((float)prime);

    int is_prime = 1;
    if (prime == 2) {
        is_prime = 1;
    } else if (prime <= 1 || (prime % 2) == 0) {
        is_prime = 0;
    }

    for (int i = 3; i <= Asqrt; i += 2) {
        int divisible = ((prime % i) == 0);
        is_prime = is_prime && (!divisible);
    }

    if (n > 0) {
        if (is_prime) {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
                __riscv_vse32_v_f32m1(out + i, vin, vl);
                i += (int)vl;
            }
        } else {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                __riscv_vse32_v_f32m1(out + i, vzero, vl);
                i += (int)vl;
            }
        }
    }

    return is_prime;
}
