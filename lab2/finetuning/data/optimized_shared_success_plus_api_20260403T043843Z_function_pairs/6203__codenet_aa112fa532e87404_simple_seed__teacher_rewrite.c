/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6203
 * Dataset record id: teacher::codenet_aa112fa532e87404_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aa112fa532e87404_simple_seed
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
void update_prime_sum(const int *is_prime, int *sum, int n) {
    for (int i = 0; i < n; ++i) {
        sum[i] += is_prime[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_prime_sum(const int *is_prime, int *sum, int n)
{
    if (n <= 0) {
        return;
    }

    const int32_t *pprime = (const int32_t *)is_prime;
    int32_t *psum = (int32_t *)sum;

    size_t i = 0;
    const size_t n_u = (size_t)n;
    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e32m4(n_u - i);
        vint32m4_t vprime = __riscv_vle32_v_i32m4(pprime + i, vl);
        vint32m4_t vsum = __riscv_vle32_v_i32m4(psum + i, vl);
        vsum = __riscv_vadd_vv_i32m4(vsum, vprime, vl);
        __riscv_vse32_v_i32m4(psum + i, vsum, vl);
        i += vl;
    }
}
