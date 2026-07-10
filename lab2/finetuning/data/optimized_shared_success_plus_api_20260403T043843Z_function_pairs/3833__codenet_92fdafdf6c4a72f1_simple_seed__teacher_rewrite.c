/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3833
 * Dataset record id: teacher::codenet_92fdafdf6c4a72f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_92fdafdf6c4a72f1_simple_seed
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
int IsPrime(long num, const float *restrict in, float *restrict out, int n)
{
    int prime = 1;
    for (long i = 3; i <= num / i; i += 2) {
        prime &= (num % i != 0);
    }

    float scale = prime ? 1.0f : 0.0f;
    for (int k = 0; k < n; ++k) {
        out[k] = in[k] * scale;
    }

    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int IsPrime(long num, const float *restrict in, float *restrict out, int n)
{
    int prime = 1;
    for (long i = 3; i <= num / i; i += 2) {
        prime &= (num % i != 0);
    }

    float scale = prime ? 1.0f : 0.0f;

    for (int k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - k));
        vfloat32m8_t vin = __riscv_vle32_v_f32m8(in + k, vl);
        vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, scale, vl);
        __riscv_vse32_v_f32m8(out + k, vout, vl);
        k += (int)vl;
    }

    return prime;
}
