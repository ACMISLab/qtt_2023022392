/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7085
 * Dataset record id: teacher::codenet_c641a6e042e06b1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_c641a6e042e06b1a_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int init_primes(int n, int *is_prime) {
    int prime_count = 0;
    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            ++prime_count;
            for (int j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_primes(int n, int *is_prime)
{
    if (n >= 0) {
        int i = 0;
        int total = n + 1;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), vone, vl);
            i += (int)vl;
        }
        is_prime[0] = 0;
        if (n >= 1) is_prime[1] = 0;
    }

    if (n < 2) {
        return 0;
    }

    for (int i = 2; (long long)i * (long long)i <= (long long)n; ++i) {
        if (is_prime[i]) {
            int j = i * i;
            while (j <= n) {
                int remain = (n - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vj = __riscv_vmul_vx_u32m1(vid, (uint32_t)i, vl);
                vj = __riscv_vadd_vx_u32m1(vj, (uint32_t)j, vl);
                vuint32m1_t voff = __riscv_vsll_vx_u32m1(vj, 2, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsuxei32_v_i32m1((int32_t *)is_prime, voff, vzero, vl);
                j += (int)vl * i;
            }
        }
    }

    long long count = 0;
    int remaining = n - 1; // indices [2..n]
    const int *p = is_prime + 2;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)remaining);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        p += (int)vl;
        remaining -= (int)vl;
    }
    (void)__riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
    long tmp = 0;
    __riscv_vse64_v_i64m1(&tmp, vsum, 1);
    count = (long long)tmp;

    return (int)count;
}
