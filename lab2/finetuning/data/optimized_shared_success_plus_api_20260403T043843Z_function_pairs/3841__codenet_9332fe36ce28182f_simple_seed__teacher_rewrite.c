/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3841
 * Dataset record id: teacher::codenet_9332fe36ce28182f_simple_seed::grounded_direct_v1
 * sample_id: codenet_9332fe36ce28182f_simple_seed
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
void sieve_mark_non_primes(int N, unsigned char *prime) {
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i * i <= N; ++i) {
        if (prime[i]) {
            for (int j = i; i * j <= N; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_non_primes(int N, unsigned char *prime)
{
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= N / i; ++i) {
        if (prime[i]) {
            const size_t start = (size_t)i * (size_t)i;
            const size_t step = (size_t)i;
            const size_t count = (((size_t)N - start) / step) + 1u;

            size_t off = 0;
            while (off < count) {
                size_t vl = __riscv_vsetvl_e8m1(count - off);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(prime + start + off * step), (ptrdiff_t)step, vz, vl);
                off += vl;
            }
        }
    }
}
