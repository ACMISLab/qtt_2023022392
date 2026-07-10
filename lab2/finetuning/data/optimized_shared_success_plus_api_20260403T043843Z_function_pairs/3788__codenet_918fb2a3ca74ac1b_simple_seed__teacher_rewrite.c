/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3788
 * Dataset record id: teacher::codenet_918fb2a3ca74ac1b_simple_seed::grounded_direct_v1
 * sample_id: codenet_918fb2a3ca74ac1b_simple_seed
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
void mark_primes(int *primes, int max_num) {
    int top_prime = 2;
    for (int i = 0; i <= max_num; ++i) {
        int count = i % top_prime;
        primes[i] = (i >= 2) && (i == top_prime || count != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes(int *primes, int max_num)
{
    if (max_num < 0) {
        return;
    }

    primes[0] = 0;
    if (max_num == 0) {
        return;
    }

    primes[1] = 0;
    if (max_num == 1) {
        return;
    }

    primes[2] = 1;
    if (max_num == 2) {
        return;
    }

    int i = 3;
    while (i <= max_num) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_num - i + 1));
        vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t n = __riscv_vadd_vx_u32m1(idx, (uint32_t)i, vl);
        vuint32m1_t parity = __riscv_vand_vx_u32m1(n, 1u, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(primes + i), parity, vl);
        i += (int)vl;
    }
}
