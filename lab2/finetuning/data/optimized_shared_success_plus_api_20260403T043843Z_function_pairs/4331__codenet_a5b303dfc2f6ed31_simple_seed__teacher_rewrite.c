/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4331
 * Dataset record id: teacher::codenet_a5b303dfc2f6ed31_simple_seed::grounded_direct_v1
 * sample_id: codenet_a5b303dfc2f6ed31_simple_seed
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
void simple_seed(int maxnum, _Bool *restrict isprime) {
    if (maxnum > 1) isprime[1] = 0;
    if (maxnum > 2) isprime[2] = 1;

    for (int i = 3; i * i < maxnum; i += 2) {
        for (int j = i + 2; j < maxnum; j += 2) {
            isprime[j] = (j % i == 0) ? 0 : isprime[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int maxnum, _Bool *restrict isprime)
{
    if (maxnum > 1) isprime[1] = 0;
    if (maxnum > 2) isprime[2] = 1;

    for (int i = 3; i * i < maxnum; i += 2) {
        int base = i + 2;
        while (base < maxnum) {
            int remaining = maxnum - base;
            size_t count = (size_t)((remaining + 1) >> 1);
            size_t vl = __riscv_vsetvl_e32m1(count);

            vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vj =
                __riscv_vadd_vx_u32m1(__riscv_vsll_vx_u32m1(idx, 1, vl), (unsigned int)base, vl);
            vbool32_t m =
                __riscv_vmseq_vx_u32m1_b32(__riscv_vremu_vx_u32m1(vj, (unsigned int)i, vl), 0u, vl);

            vuint8mf4_t z = __riscv_vmv_v_x_u8mf4((unsigned char)0, vl);
            __riscv_vsse8_v_u8mf4_m(m, (unsigned char *)isprime + base, (ptrdiff_t)2, z, vl);

            base += (int)(vl * 2);
        }
    }
}
