/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6327
 * Dataset record id: teacher::codenet_4015e112e70ff904_simple_seed::skeleton_first_v1
 * sample_id: codenet_4015e112e70ff904_simple_seed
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
int simple_sieve_collect(int n, _Bool *restrict bprime, int *restrict prime) {
    int psize = 0;
    for (int i = 2; i <= n; ++i) {
        if (bprime[i]) {
            prime[psize++] = i;
            for (int j = i + i; j <= n; j += i) {
                bprime[j] = 0;
            }
        }
    }
    return psize;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_sieve_collect(int n, _Bool *restrict bprime, int *restrict prime)
{
    int psize = 0;

    for (int i = 2; i <= n; ++i) {
        if (bprime[i]) {
            prime[psize++] = i;

            int start = i + i;
            if (start <= n) {
                int remaining = (n - start) / i + 1;
                uint8_t *p = (uint8_t *)bprime + (size_t)start * sizeof(*bprime);
                long stride = (long)i * (long)sizeof(*bprime);
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                    vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                    __riscv_vsse8_v_u8m1(p, stride, vz, vl);
                    p += (size_t)vl * (size_t)stride;
                    remaining -= (int)vl;
                }
            }
        }
    }

    return psize;
}
