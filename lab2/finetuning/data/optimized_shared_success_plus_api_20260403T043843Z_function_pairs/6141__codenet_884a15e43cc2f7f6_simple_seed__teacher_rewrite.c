/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6141
 * Dataset record id: teacher::codenet_884a15e43cc2f7f6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_884a15e43cc2f7f6_simple_seed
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
void sieve_even_filter(int *is_Prime, int max) {
    for (int i = 2; i < max; ++i) {
        is_Prime[i] = is_Prime[i] & ((i & 1) | (i == 2));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_even_filter(int *is_Prime, int max)
{
    if (max <= 2) return;

    is_Prime[2] = is_Prime[2] & 1;

    for (int i = 3; i < max; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(is_Prime + i), vl);

        vint32m1_t vodd = __riscv_vand_vx_i32m1(v, 1, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vres = __riscv_vmerge_vvm_i32m1(vzero, vodd, modd, vl);
        __riscv_vse32_v_i32m1((int32_t *)(is_Prime + i), vres, vl);

        i += (int)vl;
    }
}
