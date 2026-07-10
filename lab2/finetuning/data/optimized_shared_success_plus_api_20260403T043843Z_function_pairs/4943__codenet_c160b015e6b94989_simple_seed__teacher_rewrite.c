/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4943
 * Dataset record id: teacher::codenet_c160b015e6b94989_simple_seed::grounded_direct_v1
 * sample_id: codenet_c160b015e6b94989_simple_seed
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
void mark_non_primes(int *isprime, int max) {
    for (int i = 2; i < max + 1; i++) {
        if (isprime[i]) {
            for (int j = i * 2; j < max + 1; j += i) {
                isprime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(int *isprime, int max)
{
    for (int i = 2; i <= max; i++) {
        if (isprime[i]) {
            int j = i + i;
            while (j <= max) {
                size_t remaining = (size_t)((max - j) / i) + 1u;
                size_t vl = __riscv_vsetvl_e32m1(remaining);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vid, (uint32_t)i, vl);
                vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)j, vl);
                vidx = __riscv_vmul_vx_u32m1(vidx, (uint32_t)sizeof(int), vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsuxei32_v_i32m1((int32_t *)isprime, vidx, vzero, vl);

                j += (int)(vl * (size_t)i);
            }
        }
    }
}
