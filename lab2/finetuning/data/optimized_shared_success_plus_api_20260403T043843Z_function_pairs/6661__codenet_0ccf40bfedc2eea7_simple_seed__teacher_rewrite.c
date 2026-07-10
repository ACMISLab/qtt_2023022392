/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6661
 * Dataset record id: teacher::codenet_0ccf40bfedc2eea7_simple_seed::grounded_direct_v1
 * sample_id: codenet_0ccf40bfedc2eea7_simple_seed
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
void Eratosthenes(int N, int *is_prime){
    for (int i = 0; i < N; ++i){
        is_prime[i] = 1;
    }
    if (N > 0) is_prime[0] = 0;
    if (N > 1) is_prime[1] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Eratosthenes(int N, int *is_prime)
{
    if (N <= 0) {
        return;
    }

    size_t i = 0;
    size_t nn = (size_t)N;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m8(nn - i);
        vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(is_prime + i), vone, vl);
        i += vl;
    }

    is_prime[0] = 0;
    if (N > 1) {
        is_prime[1] = 0;
    }
}
