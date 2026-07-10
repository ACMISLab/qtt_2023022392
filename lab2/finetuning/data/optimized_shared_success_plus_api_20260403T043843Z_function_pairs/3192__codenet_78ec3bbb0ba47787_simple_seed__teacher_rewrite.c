/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3192
 * Dataset record id: teacher::codenet_78ec3bbb0ba47787_simple_seed::grounded_direct_v1
 * sample_id: codenet_78ec3bbb0ba47787_simple_seed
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
void seed_prime_flags(int n, unsigned char *restrict bIsPrime) {
    for (int i = 0; i < n; ++i) {
        unsigned char v = (unsigned char)(i & 1);
        bIsPrime[i] = (unsigned char)((i == 1) ? 0 : ((i == 2) ? 1 : v));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_prime_flags(int n, unsigned char *restrict bIsPrime)
{
    if (n <= 0) {
        return;
    }

    size_t i = 0;
    size_t n_u = (size_t)n;
    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e8m1(n_u - i);
        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t v = __riscv_vadd_vx_u8m1(vid, (uint8_t)(i & 1u), vl);
        v = __riscv_vand_vx_u8m1(v, 1u, vl);
        __riscv_vse8_v_u8m1((uint8_t *)bIsPrime + i, v, vl);
        i += vl;
    }

    if (n > 1) bIsPrime[1] = (unsigned char)0;
    if (n > 2) bIsPrime[2] = (unsigned char)1;
}
