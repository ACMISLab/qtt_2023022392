/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6807
 * Dataset record id: teacher::codenet_54eb9b60156e220e_simple_seed::grounded_direct_v1
 * sample_id: codenet_54eb9b60156e220e_simple_seed
 * split: val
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
void init_is_prime(int *isPrime, int n) {
    for (int i = 0; i < n; ++i) {
        isPrime[i] = (i > 1) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_is_prime(int *isPrime, int n)
{
    if (n <= 0) return;

    isPrime[0] = 0;
    if (n == 1) return;

    isPrime[1] = 0;
    if (n <= 2) return;

    size_t i = 2;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(void *)(isPrime + i), vone, vl);
        i += vl;
    }
}
