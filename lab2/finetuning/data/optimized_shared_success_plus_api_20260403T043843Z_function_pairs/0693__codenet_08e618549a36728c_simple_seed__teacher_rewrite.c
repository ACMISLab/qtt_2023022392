/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0693
 * Dataset record id: teacher::codenet_08e618549a36728c_simple_seed::grounded_direct_v1
 * sample_id: codenet_08e618549a36728c_simple_seed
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
void init_is_prime(unsigned char *restrict is_prime, int n) {
    for (int i = 0; i < n; ++i) {
        is_prime[i] = (unsigned char)(i >= 2);
    }
    for (int i = 2; i < n; ++i) {
        for (int j = i + i; j < n; j += i) {
            is_prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_is_prime(unsigned char *restrict is_prime, int n)
{
    if (n <= 0) return;

    is_prime[0] = 0;
    if (n == 1) return;
    is_prime[1] = 0;

    for (int i = 2; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(is_prime + i), vone, vl);
        i += (int)vl;
    }

    for (int i = 2; i < n; ++i) {
        size_t j = (size_t)i * 2u;
        const ptrdiff_t stride = (ptrdiff_t)i;
        while (j < (size_t)n) {
            const size_t count = ((size_t)n - j + (size_t)i - 1u) / (size_t)i;
            const size_t vl = __riscv_vsetvl_e8m1(count);
            const vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + j), stride, vzero, vl);
            j += vl * (size_t)i;
        }
    }
}
