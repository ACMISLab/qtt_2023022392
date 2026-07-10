/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1180
 * Dataset record id: teacher::codenet_2a2c7a1612047080_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a2c7a1612047080_simple_seed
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
int sieve_mark_step(int *is_prime, int max_n, int i) {
    int cnt = 0;
    if (i >= 2 && i <= max_n && is_prime[i] != 0) {
        cnt = 1;
        for (int j = i * 2; j <= max_n; j += i) {
            is_prime[j] = 0;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_mark_step(int *is_prime, int max_n, int i)
{
    int cnt = 0;
    if (i >= 2 && i <= max_n && is_prime[i] != 0) {
        cnt = 1;

        int start = i * 2;
        if (start <= max_n) {
            int remaining = (max_n - start) / i + 1;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

            int32_t *p = (int32_t *)(is_prime + start);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
                vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vsse32_v_i32m8(p, stride_bytes, vz, vl);
                p = (int32_t *)((char *)p + (ptrdiff_t)vl * stride_bytes);
                remaining -= (int)vl;
            }
        }
    }
    return cnt;
}
