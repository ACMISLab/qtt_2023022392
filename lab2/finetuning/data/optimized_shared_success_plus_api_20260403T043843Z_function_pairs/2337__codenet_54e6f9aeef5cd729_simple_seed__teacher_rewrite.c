/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2337
 * Dataset record id: teacher::codenet_54e6f9aeef5cd729_simple_seed::grounded_direct_v1
 * sample_id: codenet_54e6f9aeef5cd729_simple_seed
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
int prime_scale_mask_f32(int num, const float *restrict in, float *restrict out, int n)
{
    extern float sqrtf(float);

    int is_prime = 1;

    if (num <= 1) {
        is_prime = 0;
    } else if (num == 2) {
        is_prime = 1;
    } else {
        int max = (int)sqrtf((float)num);
        if (num % 2 == 0) {
            is_prime = 0;
        } else {
            for (int a = 3; a <= max; a += 2) {
                if (num % a == 0) {
                    is_prime = 0;
                }
            }
        }
    }

    float scale = is_prime ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * scale;
    }

    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_scale_mask_f32(int num, const float *restrict in, float *restrict out, int n)
{
float sqrtf(float);

    int is_prime = 1;

    if (num <= 1) {
        is_prime = 0;
    } else if (num == 2) {
        is_prime = 1;
    } else {
        int max = (int)sqrtf((float)num);
        if (num % 2 == 0) {
            is_prime = 0;
        } else {
            for (int a = 3; a <= max; a += 2) {
                if (num % a == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }
    }

    float scale = is_prime ? 1.0f : 0.0f;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vout = is_prime ? vin : __riscv_vfmul_vf_f32m1(vin, scale, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }

    return is_prime;
}
