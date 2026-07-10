/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2967
 * Dataset record id: teacher::codenet_6d7cb6d2c83cbf4e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d7cb6d2c83cbf4e_simple_seed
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
void apply_row_flips(int R, int i, int *isFlipped)
{
    for (int r = 0; r < R; ++r) {
        if ((((i >> r) & 1) ^ isFlipped[r]) != 0) {
            isFlipped[r] = 1 - isFlipped[r];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_row_flips(int R, int i, int *isFlipped)
{
    int r = 0;
    while (r < R) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(R - r));

        vint32m1_t v_old = __riscv_vle32_v_i32m1((const int32_t *)(isFlipped + r), vl);

        vuint32m1_t v_i = __riscv_vmv_v_x_u32m1((uint32_t)i, vl);
        vuint32m1_t v_shift = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)r, vl);
        vuint32m1_t v_bits_u = __riscv_vand_vx_u32m1(__riscv_vsrl_vv_u32m1(v_i, v_shift, vl), 1u, vl);
        vint32m1_t v_bits = __riscv_vreinterpret_v_u32m1_i32m1(v_bits_u);

        vint32m1_t v_xor = __riscv_vxor_vv_i32m1(v_old, v_bits, vl);
        vbool32_t m_flip = __riscv_vmsne_vx_i32m1_b32(v_xor, 0, vl);

        vint32m1_t v_toggled = __riscv_vrsub_vx_i32m1(v_old, 1, vl);
        vint32m1_t v_new = __riscv_vmerge_vvm_i32m1(v_old, v_toggled, m_flip, vl);

        __riscv_vse32_v_i32m1((int32_t *)(isFlipped + r), v_new, vl);
        r += (int)vl;
    }
}
