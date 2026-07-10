/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3441
 * Dataset record id: teacher::codenet_829466d918b34505_simple_seed::grounded_direct_v1
 * sample_id: codenet_829466d918b34505_simple_seed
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
void simple_sieve_seed(int M, int *isPrime) {
    int limit = 2 * M;
    for (int i = 0; i <= limit; ++i) {
        isPrime[i] = (i >= 2) && (i == 2 || (i & 1));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve_seed(int M, int *isPrime)
{
    int limit = 2 * M;
    if (limit < 0) return;

    isPrime[0] = 0;
    if (limit >= 1) isPrime[1] = 0;
    if (limit >= 2) isPrime[2] = 1;
    if (limit < 3) return;

    for (int i = 3; i <= limit; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i + 1));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t odd = __riscv_vand_vx_u32m1(idx, 1u, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(isPrime + i), odd, vl);
        i += (int)vl;
    }
}
