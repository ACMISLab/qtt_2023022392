/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1298
 * Dataset record id: teacher::codenet_2e3cc7ef8cc6d97f_simple_seed::grounded_direct_v1
 * sample_id: codenet_2e3cc7ef8cc6d97f_simple_seed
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
void sieve_mark(char *prime, int N) {
    for (int i = 2; i * i < N; ++i) {
        if (prime[i] == '1') {
            for (int j = i * 2; j < N; j += i) {
                prime[j] = '0';
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(char *prime, int N)
{
    for (int i = 2; i * i < N; ++i) {
        if (prime[i] == '1') {
            int j = i * 2;
            while (j < N) {
                int rem = N - j;
                if (rem <= 0) {
                    break;
                }

                size_t count = (size_t)((rem + i - 1) / i);
                size_t vl = __riscv_vsetvl_e8m1(count);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(prime + j), (ptrdiff_t)i, vzero, vl);

                j += (int)((int64_t)vl * (int64_t)i);
            }
        }
    }
}
