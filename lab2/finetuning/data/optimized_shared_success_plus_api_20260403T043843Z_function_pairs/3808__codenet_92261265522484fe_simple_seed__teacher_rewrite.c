/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3808
 * Dataset record id: teacher::codenet_92261265522484fe_simple_seed::grounded_direct_v1
 * sample_id: codenet_92261265522484fe_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(float *restrict out, const float *restrict in, int n, int A) {
    int is_prime = 1;
    for (int j = 2; (long long)j * (long long)j <= (long long)A; ++j) {
        if (A % j == 0) {
            is_prime = 0;
            break;
        }
    }

    float m = is_prime ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * m;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(float *restrict out, const float *restrict in, int n, int A)
{
    int is_prime = 1;
    long long Al = (long long)A;
    for (int j = 2; (long long)j * (long long)j <= Al; ++j) {
        if (A % j == 0) {
            is_prime = 0;
            break;
        }
    }

    if (is_prime) {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
            __riscv_vse32_v_f32m1(out + i, vin, vl);
            i += (int)vl;
        }
    } else {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(out + i, vz, vl);
            i += (int)vl;
        }
    }

    return is_prime;
}
