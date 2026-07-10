/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6669
 * Dataset record id: teacher::codenet_13deda5f636857c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_13deda5f636857c9_simple_seed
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
void build_prime_flags(int *prime, int max_n) {
    int limit = max_n * 2;
    for (int i = 0; i < limit; ++i) {
        prime[i] = (i > 1) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_flags(int *prime, int max_n)
{
    int limit = max_n * 2;
    if (limit <= 0) return;

    prime[0] = 0;
    if (limit <= 1) return;
    prime[1] = 0;

    int i = 2;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime + i), v1, vl);
        i += (int)vl;
    }
}
