/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2722
 * Dataset record id: teacher::codenet_647ac4898f757f82_simple_seed::grounded_direct_v1
 * sample_id: codenet_647ac4898f757f82_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int count_segment_primes(const int *is_prime, long a, long b) {
    int cnt = 0;
    for (long i = 0; i < b - a; ++i) {
        cnt += (is_prime[i] != 0);
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_segment_primes(const int *is_prime, long a, long b)
{
    (void)a;

    long n_long = b - a;
    if (n_long <= 0) return 0;

    size_t n = (size_t)n_long;
    const int32_t *p = (const int32_t *)(const void *)is_prime;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(z, 1, nz, vl);
        acc = __riscv_vadd_vv_i32m1_tu(acc, acc, inc, vl);
        i += vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
