/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5379
 * Dataset record id: teacher::codenet_d5ea45ed23a19e14_simple_seed::grounded_direct_v1
 * sample_id: codenet_d5ea45ed23a19e14_simple_seed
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
void sieve_mark(int N, unsigned char *restrict prime) {
    for (int i = 0; i <= N; ++i) {
        prime[i] = 1u;
    }
    if (N >= 0) prime[0] = 0u;
    if (N >= 1) prime[1] = 0u;
    for (int i = 2; i * i <= N; ++i) {
        if (prime[i]) {
            for (int j = i; i * j <= N; ++j) {
                prime[i * j] = 0u;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int N, unsigned char *restrict prime)
{
    if (N < 0) return;

    size_t total = (size_t)N + 1u;

    for (size_t i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(total - i));
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(prime + i), vone, vl);
        i += vl;
    }

    if (N >= 0) prime[0] = 0u;
    if (N >= 1) prime[1] = 0u;

    for (int k = 2; (int64_t)k * (int64_t)k <= (int64_t)N; ++k) {
        if (prime[k]) {
            int64_t start = (int64_t)k * (int64_t)k;
            for (int64_t j = start; j <= (int64_t)N; j += k) {
                prime[(int)j] = 0u;
            }
        }
    }
}
