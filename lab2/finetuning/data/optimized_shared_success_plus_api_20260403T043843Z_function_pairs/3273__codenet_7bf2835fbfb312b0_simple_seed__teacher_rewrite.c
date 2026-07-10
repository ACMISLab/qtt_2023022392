/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3273
 * Dataset record id: teacher::codenet_7bf2835fbfb312b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_7bf2835fbfb312b0_simple_seed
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
int build_primes_simple(int max_n, int *prime, unsigned char *flag) {
    int ptr = 0;
    for (int i = 2; i <= max_n; ++i) {
        if (!flag[i]) {
            prime[ptr++] = i;
            for (int j = i + i; j <= max_n; j += i) {
                flag[j] = 1;
            }
        }
    }
    return ptr;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_primes_simple(int max_n, int *prime, unsigned char *flag)
{
    int ptr = 0;

    for (int i = 2; i <= max_n; ++i) {
        if (!flag[i]) {
            prime[ptr++] = i;

            int64_t start64 = (int64_t)i + (int64_t)i;
            if (start64 > (int64_t)max_n) {
                continue;
            }

            int j = (int)start64;
            int remaining = (max_n - j) / i + 1;
            ptrdiff_t stride = (ptrdiff_t)i;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(flag + j), stride, vone, vl);
                j += (int)vl * i;
                remaining -= (int)vl;
            }
        }
    }

    return ptr;
}
