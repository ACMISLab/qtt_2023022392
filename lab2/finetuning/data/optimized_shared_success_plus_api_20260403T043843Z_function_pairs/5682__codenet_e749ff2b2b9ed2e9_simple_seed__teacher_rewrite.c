/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5682
 * Dataset record id: teacher::codenet_e749ff2b2b9ed2e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_e749ff2b2b9ed2e9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int isStoneDrop(const int stone[restrict 10][5]) {
    int found = 0;
    for (int i = 0; i < 5; ++i) {
        int seen_zero = 0;
        for (int j = 0; j < 10; ++j) {
            int v = stone[j][i];
            found |= (seen_zero & (v != 0));
            seen_zero |= (v == 0);
        }
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isStoneDrop(const int stone[restrict 10][5])
{
    size_t vl = __riscv_vsetvl_e32m1(5);
    vbool32_t seen_zero = __riscv_vmclr_m_b32(vl);
    vbool32_t found_mask = __riscv_vmclr_m_b32(vl);

    for (int j = 0; j < 10; ++j) {
        vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&stone[j][0], vl);
        vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(vrow, 0, vl);
        vbool32_t is_nonzero = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);

        vbool32_t drop = __riscv_vmand_mm_b32(seen_zero, is_nonzero, vl);
        found_mask = __riscv_vmor_mm_b32(found_mask, drop, vl);
        seen_zero = __riscv_vmor_mm_b32(seen_zero, is_zero, vl);
    }

    return (__riscv_vcpop_m_b32(found_mask, vl) != 0) ? 1 : 0;
}
