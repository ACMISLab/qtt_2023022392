/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5474
 * Dataset record id: teacher::codenet_d9b30e79abebb029_simple_seed::grounded_direct_v1
 * sample_id: codenet_d9b30e79abebb029_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
    int is_prime = 1;
    if (n <= 1) is_prime = 0;

    for (int d = 2; (long long)d * (long long)d <= (long long)n; ++d) {
        int divisible = (n % d) == 0;
        is_prime = is_prime && !divisible;
    }

    float k = is_prime ? 1.0f : -1.0f;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] + k;
    }

    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
    int is_prime = 1;
    if (n <= 1) is_prime = 0;

    for (int d = 2; (long long)d * (long long)d <= (long long)n; ++d) {
        if ((n % d) == 0) {
            is_prime = 0;
            break;
        }
    }

    float k = is_prime ? 1.0f : -1.0f;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vy = __riscv_vfadd_vf_f32m1(vx, k, vl);
        __riscv_vse32_v_f32m1(out + i, vy, vl);
        i += (int)vl;
    }

    return is_prime;
}
