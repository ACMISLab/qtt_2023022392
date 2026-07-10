/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5110
 * Dataset record id: teacher::codenet_c8ad098f5dd694e8_variant_b::grounded_direct_v1
 * sample_id: codenet_c8ad098f5dd694e8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_block_matches(const int *matrix, int rows, int cols, int n) {
    int rtn = 0;
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int base = r * cols + c;
            int v00 = matrix[base];
            int v01 = matrix[base + 1];
            int v10 = matrix[base + cols];
            int v11 = matrix[base + cols + 1];

            if (v00 == v01 && v00 == v10 && v00 == v11) {
                rtn++;
            } else {
                int block_sum = v00 + v01 + v10 + v11;
                for (int x = 0; x <= 9; ++x) {
                    if (x * 4 == block_sum - n) {
                        rtn++;
                        break;
                    }
                }
            }
        }
    }

    return rtn;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_matches(const int *matrix, int rows, int cols, int n)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int col_limit = cols - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)col_limit);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = row0 + cols;
        int c = 0;
        while (c < col_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(col_limit - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vbool32_t m01 = __riscv_vmseq_vv_i32m1_b32(v00, v01, vl);
            vbool32_t m10 = __riscv_vmseq_vv_i32m1_b32(v00, v10, vl);
            vbool32_t m11 = __riscv_vmseq_vv_i32m1_b32(v00, v11, vl);
            vbool32_t mall = __riscv_vmand_mm_b32(m01, m10, vl);
            mall = __riscv_vmand_mm_b32(mall, m11, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vint32m1_t vdiff = __riscv_vadd_vx_i32m1(vsum, -n, vl);

            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vdiff, 0, vl);
            vbool32_t m_le36 = __riscv_vmsle_vx_i32m1_b32(vdiff, 36, vl);
            vint32m1_t vmod = __riscv_vand_vx_i32m1(vdiff, 3, vl);
            vbool32_t m_mod0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
            vbool32_t mdiff = __riscv_vmand_mm_b32(m_ge0, m_le36, vl);
            mdiff = __riscv_vmand_mm_b32(mdiff, m_mod0, vl);

            vbool32_t mmatch = __riscv_vmor_mm_b32(mall, mdiff, vl);
            vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, mmatch, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vhit, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
