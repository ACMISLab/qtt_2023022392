/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0670
 * Dataset record id: teacher::codenet_06f94eb23dd7e032_simple_seed::grounded_direct_v1
 * sample_id: codenet_06f94eb23dd7e032_simple_seed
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
void is_prime(int n, int *prime) {
    int limit = n * 2;
    for (int i = 0; i <= limit; ++i) {
        prime[i] = (i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime(int n, int *prime)
{
    int limit = n * 2;
    if (limit < 0) {
        return;
    }

    prime[0] = 0;
    if (limit >= 1) {
        prime[1] = 0;
    }

    int i = 2;
    while (i <= limit) {
        size_t remaining = (size_t)(limit - i) + 1u;
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(prime + i), vone, vl);
        i += (int)vl;
    }
}
