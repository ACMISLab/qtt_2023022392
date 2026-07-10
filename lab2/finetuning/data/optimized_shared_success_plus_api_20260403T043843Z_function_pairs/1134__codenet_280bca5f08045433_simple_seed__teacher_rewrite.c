/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1134
 * Dataset record id: teacher::codenet_280bca5f08045433_simple_seed::grounded_direct_v1
 * sample_id: codenet_280bca5f08045433_simple_seed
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
int sieve_collect_primes_simple(int n, int *pri1) {
    int p = 0;
    for (int i = 2; i <= n; ++i) {
        if (pri1[i]) {
            pri1[p++] = i;
            for (int j = 2 * i; j <= n; j += i) {
                pri1[j] = 0;
            }
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_primes_simple(int n, int *pri1)
{
    int p = 0;
    if (n < 2) {
        return 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (pri1[i]) {
            pri1[p++] = i;

            int j = i + i;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j <= n) {
                int count = (n - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(pri1 + j), stride_bytes, zeros, vl);
                j += (int)((size_t)vl * (size_t)i);
            }
        }
    }

    return p;
}
