/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6144
 * Dataset record id: teacher::codenet_89bf8e10aa290ddd_simple_seed::whitelist_strict_v1
 * sample_id: codenet_89bf8e10aa290ddd_simple_seed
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
void segment_sieve_step(long long a, int n, long long p, int *is_prime) {
    for (int i = 0; i < n; ++i) {
        long long x = a + i;
        int keep = (x == p) || (x % p != 0);
        is_prime[i] = is_prime[i] & keep;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void segment_sieve_step(long long a, int n, long long p, int *is_prime)
{
    if (n <= 0) {
        return;
    }

    // First apply the `& 1` mask to all entries (the keep==1 case).
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(is_prime + i), vl);
        v = __riscv_vand_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), v, vl);
        i += (int)vl;
    }

    // Then clear positions where (a + idx) is a non-p multiple of p.
    long long p_abs = p;
    if (p_abs < 0) {
        p_abs = -p_abs;
    }
    if (p_abs == 0) {
        return;
    }

    long long rem = a % p_abs;
    if (rem < 0) {
        rem += p_abs;
    }
    long long idx0 = (rem == 0) ? 0 : (p_abs - rem);

    for (long long idx = idx0; idx < (long long)n; idx += p_abs) {
        long long x = a + idx;
        if (x != p) {
            is_prime[(int)idx] = 0;
        }
    }
}
