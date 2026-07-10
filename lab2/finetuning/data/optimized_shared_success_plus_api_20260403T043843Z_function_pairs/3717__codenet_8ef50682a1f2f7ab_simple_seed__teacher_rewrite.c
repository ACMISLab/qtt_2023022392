/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3717
 * Dataset record id: teacher::codenet_8ef50682a1f2f7ab_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ef50682a1f2f7ab_simple_seed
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
void apply_gravity5(int h, int (*restrict cell)[5]) {
    for (int j = 0; j < 5; ++j) {
        for (int i = h - 1; i > 0; --i) {
            if (cell[i][j] == -1) {
                for (int above = i - 1; above >= 0; --above) {
                    if (cell[above][j] != -1) {
                        cell[i][j] = cell[above][j];
                        cell[above][j] = -1;
                        break;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_gravity5(int h, int (*restrict cell)[5])
{
    if (h <= 1) {
        return;
    }

    const size_t vl = __riscv_vsetvl_e32m2((size_t)5);
    const vuint32m2_t vcol = __riscv_vid_v_u32m2(vl);

    const vint32m2_t vneg1 = __riscv_vmv_v_x_i32m2(-1, vl);
    vuint32m2_t vwrite = __riscv_vmv_v_x_u32m2((uint32_t)(h - 1), vl);

    int32_t *const base = (int32_t *)&cell[0][0];

    for (int r = h - 1; r >= 0; --r) {
        const vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)&cell[r][0], vl);
        const vbool16_t m_nonempty = __riscv_vmsne_vx_i32m2_b16(vrow, -1, vl);

        const vuint32m2_t vdest_elems =
            __riscv_vadd_vv_u32m2(__riscv_vmul_vx_u32m2(vwrite, 5, vl), vcol, vl);
        const vuint32m2_t vdest_bytes = __riscv_vsll_vx_u32m2(vdest_elems, 2, vl);
        __riscv_vsuxei32_v_i32m2_m(m_nonempty, base, vdest_bytes, vrow, vl);

        const vbool16_t m_stay =
            __riscv_vmand_mm_b16(m_nonempty, __riscv_vmseq_vx_u32m2_b16(vwrite, (uint32_t)r, vl), vl);
        const vint32m2_t vnewrow = __riscv_vmerge_vvm_i32m2(vneg1, vrow, m_stay, vl);
        __riscv_vse32_v_i32m2((int32_t *)&cell[r][0], vnewrow, vl);

        const vuint32m2_t vdec = __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), 1u, m_nonempty, vl);
        vwrite = __riscv_vsub_vv_u32m2(vwrite, vdec, vl);
    }
}
