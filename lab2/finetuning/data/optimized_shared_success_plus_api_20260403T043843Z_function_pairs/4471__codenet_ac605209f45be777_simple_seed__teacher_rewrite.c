/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4471
 * Dataset record id: teacher::codenet_ac605209f45be777_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac605209f45be777_simple_seed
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
int init_prime_candidates(int *prime, int max) {
    int count = 0;
    for (int i = 0; i < max; ++i) {
        prime[i] = 1;
        if (i < 2) {
            prime[i] = 0;
        } else if (i >= 4 && (i % 2 == 0)) {
            prime[i] = 0;
        }
        if (prime[i]) {
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_prime_candidates(int *prime, int max)
{
    int count;
    if (max <= 0) return 0;

    if (max <= 2) count = 0;
    else if (max == 3) count = 1;
    else count = 2 + (max - 4) / 2;

    int i = 0;
    for (; i < max && i < 4; ++i) {
        prime[i] = (i >= 2) ? 1 : 0;
    }

    if (i < max) {
        for (; i < max; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t v = __riscv_vand_vx_u32m1(vidx, 1u, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(prime + i), v, vl);
            i += (int)vl;
        }
    }

    return count;
}
