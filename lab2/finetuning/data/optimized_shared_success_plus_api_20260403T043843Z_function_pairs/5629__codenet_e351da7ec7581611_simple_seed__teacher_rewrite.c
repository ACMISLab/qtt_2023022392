/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5629
 * Dataset record id: teacher::codenet_e351da7ec7581611_simple_seed::grounded_direct_v1
 * sample_id: codenet_e351da7ec7581611_simple_seed
 * split: train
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
void sieve(int n, int *is_prime) {
    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve(int n, int *is_prime) {
    if (n < 0) {
        return;
    }

    int32_t *p = (int32_t *)is_prime;
    int limit = n + 1;

    for (int i = 0; i < limit;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, ones, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (n >= 1) {
        p[1] = 0;
    }

    for (int i = 2; i <= n / i; ++i) {
        if (p[i]) {
            long long j = (long long)i * (long long)i;
            ptrdiff_t bstride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j <= n) {
                size_t cnt = (size_t)(((long long)n - j) / i + 1);
                size_t vl = __riscv_vsetvl_e32m1(cnt);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + (ptrdiff_t)j, bstride, vz, vl);
                j += (long long)vl * (long long)i;
            }
        }
    }
}
