/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0933
 * Dataset record id: teacher::codenet_1c899f06b4f3b6fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c899f06b4f3b6fd_simple_seed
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
void init_simple_sieve(unsigned char *restrict is_prime, int lim) {
    for (int i = 0; i < lim; ++i) {
        is_prime[i] = 1;
    }
    if (lim > 0) is_prime[0] = 0;
    if (lim > 1) is_prime[1] = 0;

    for (int i = 2; (long long)i * (long long)i < lim; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j < lim; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_simple_sieve(unsigned char *restrict is_prime, int lim)
{
    if (lim <= 0) return;

    int i = 0;
    while (i < lim) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(lim - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(is_prime + i), vone, vl);
        i += (int)vl;
    }

    is_prime[0] = 0;
    if (lim > 1) is_prime[1] = 0;

    for (int p = 2; (long long)p * (long long)p < lim; ++p) {
        if (!is_prime[p]) continue;

        long long start_ll = (long long)p * (long long)p;
        if (start_ll >= lim) continue;
        int start = (int)start_ll;
        int step = p;
        int count = (lim - 1 - start) / step + 1;

        int t = 0;
        while (t < count) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(count - t));
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            size_t off = (size_t)start + (size_t)t * (size_t)step;
            __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + off), (ptrdiff_t)step, vzero,
                                vl);
            t += (int)vl;
        }
    }
}
