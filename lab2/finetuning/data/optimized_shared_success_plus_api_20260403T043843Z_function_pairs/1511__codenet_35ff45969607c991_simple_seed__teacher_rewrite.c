/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1511
 * Dataset record id: teacher::codenet_35ff45969607c991_simple_seed::grounded_direct_v1
 * sample_id: codenet_35ff45969607c991_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n, int m) {
    double root_m = __builtin_sqrt((double)m);
    int is_prime = 1;

    for (int i = 3; i < root_m; i += 2) {
        if (is_prime && (m % i == 0)) is_prime = 0;
    }

    float add = (float)is_prime;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] + add;
    }

    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n, int m)
{
    double root_m = __builtin_sqrt((double)m);
    int is_prime = 1;

    for (int i = 3; i < root_m; i += 2) {
        if (is_prime && (m % i == 0)) is_prime = 0;
    }

    const float add = (float)is_prime;
    if (n <= 0) return is_prime;

    size_t i = 0;
    size_t n_sz = (size_t)n;
    while (i < n_sz) {
        size_t vl = __riscv_vsetvl_e32m1(n_sz - i);
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + (ptrdiff_t)i, vl);
        vfloat32m1_t vout = __riscv_vfadd_vf_f32m1(vin, add, vl);
        __riscv_vse32_v_f32m1(out + (ptrdiff_t)i, vout, vl);
        i += vl;
    }

    return is_prime;
}
