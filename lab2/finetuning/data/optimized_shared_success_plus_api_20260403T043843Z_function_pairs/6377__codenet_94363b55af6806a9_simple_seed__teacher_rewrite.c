/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6377
 * Dataset record id: teacher::codenet_94363b55af6806a9_simple_seed::skeleton_first_v1
 * sample_id: codenet_94363b55af6806a9_simple_seed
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
void compact_nonzero_down_5cols(int rows, int (*restrict pz)[5]) {
    for (int j = 0; j < 5; ++j) {
        int lowest = rows;
        int set = 0;
        for (int i = rows - 1; i >= 0; --i) {
            if (pz[i][j] == 0 && !set) {
                lowest = i;
                set = 1;
            } else if (pz[i][j] != 0 && set) {
                int tmp = pz[i][j];
                pz[i][j] = pz[lowest][j];
                pz[lowest][j] = tmp;
                --lowest;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_down_5cols(int rows, int (*restrict pz)[5]) {
    if (rows <= 1) return;

    size_t vl = __riscv_vsetvl_e32m2(5);
    if (vl > 5) vl = 5;

    if (vl != 0) {
        int32_t *base = (int32_t *)&pz[0][0];

        vuint32m2_t vcol = __riscv_vid_v_u32m2(vl);
        vuint32m2_t vlowest = __riscv_vmv_v_x_u32m2((uint32_t)rows, vl);
        vbool16_t vset = __riscv_vmclr_m_b16(vl);

        for (int i = rows - 1; i >= 0; --i) {
            vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)&pz[i][0], vl);

            vbool16_t m_zero = __riscv_vmseq_vx_i32m2_b16(vrow, 0, vl);
            vbool16_t m_notset = __riscv_vmnot_m_b16(vset, vl);
            vbool16_t m_new = __riscv_vmand_mm_b16(m_zero, m_notset, vl);

            vlowest = __riscv_vmerge_vxm_u32m2(vlowest, (uint32_t)i, m_new, vl);
            vset = __riscv_vmor_mm_b16(vset, m_new, vl);

            vbool16_t m_nz = __riscv_vmsne_vx_i32m2_b16(vrow, 0, vl);
            vbool16_t m_swap = __riscv_vmand_mm_b16(vset, m_nz, vl);

            vuint32m2_t idx_elem = __riscv_vadd_vv_u32m2(__riscv_vmul_vx_u32m2(vlowest, 5, vl), vcol, vl);
            vuint32m2_t idx_byte = __riscv_vsll_vx_u32m2(idx_elem, 2, vl);

            vint32m2_t vlow = __riscv_vluxei32_v_i32m2_m(m_swap, base, idx_byte, vl);

            vint32m2_t vrow_new = __riscv_vmerge_vvm_i32m2(vrow, vlow, m_swap, vl);
            __riscv_vse32_v_i32m2((int32_t *)&pz[i][0], vrow_new, vl);

            __riscv_vsuxei32_v_i32m2_m(m_swap, base, idx_byte, vrow, vl);

            vuint32m2_t vlowest_dec = __riscv_vsub_vx_u32m2(vlowest, 1, vl);
            vlowest = __riscv_vmerge_vvm_u32m2(vlowest, vlowest_dec, m_swap, vl);
        }
    }

    for (int j = (int)vl; j < 5; ++j) {
        int lowest = rows;
        int set = 0;
        for (int i = rows - 1; i >= 0; --i) {
            if (pz[i][j] == 0 && !set) {
                lowest = i;
                set = 1;
            } else if (pz[i][j] != 0 && set) {
                int tmp = pz[i][j];
                pz[i][j] = pz[lowest][j];
                pz[lowest][j] = tmp;
                --lowest;
            }
        }
    }
}
