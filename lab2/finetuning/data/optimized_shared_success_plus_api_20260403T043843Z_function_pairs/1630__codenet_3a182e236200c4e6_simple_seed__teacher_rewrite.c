/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1630
 * Dataset record id: teacher::codenet_3a182e236200c4e6_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a182e236200c4e6_simple_seed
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
int codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, int a)
{
    extern double sqrt(double);

    int is_prime = 1;

    if (a == 2) {
        is_prime = 1;
    } else {
        double bound = sqrt((double)a) + 1.0;
        for (int i = 2; (double)i <= bound; ++i) {
            if (a % i == 0) {
                is_prime = 0;
            }
        }
    }

    float scale = (float)is_prime;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * scale;
    }

    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, int a)
{
    double sqrt(double);

    int is_prime = 1;

    if (a == 2) {
        is_prime = 1;
    } else {
        double bound = sqrt((double)a) + 1.0;
        for (int i = 2; (double)i <= bound; ++i) {
            if (a % i == 0) {
                is_prime = 0;
                break;
            }
        }
    }

    float scale = (float)is_prime;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }

    return is_prime;
}
