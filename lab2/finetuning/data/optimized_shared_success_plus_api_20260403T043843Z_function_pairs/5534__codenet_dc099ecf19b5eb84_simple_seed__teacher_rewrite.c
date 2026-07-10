/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5534
 * Dataset record id: teacher::codenet_dc099ecf19b5eb84_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc099ecf19b5eb84_simple_seed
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
void collapse_cells(int cell[restrict static 12][5]) {
    for (int col = 0; col < 5; ++col) {
        int found_empty = 0;
        int empty_row = 11;
        for (int row = 11; row >= 0; --row) {
            if (!found_empty && cell[row][col] == 0) {
                found_empty = 1;
                empty_row = row;
            } else if (found_empty && cell[row][col] != 0) {
                cell[empty_row][col] = cell[row][col];
                cell[row][col] = 0;
                --empty_row;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_cells(int cell[restrict static 12][5])
{
    const size_t vl = __riscv_vsetvl_e32m4(12);
    const vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    const ptrdiff_t stride = (ptrdiff_t)(5 * (int)sizeof(int32_t));

    for (int col = 0; col < 5; ++col) {
        int32_t *base = (int32_t *)&cell[0][col];
        vint32m4_t vcol = __riscv_vlse32_v_i32m4(base, stride, vl);
        vbool8_t mnz = __riscv_vmsne_vx_i32m4_b8(vcol, 0, vl);
        unsigned long nz = __riscv_vcpop_m_b8(mnz, vl);
        size_t shift = 12 - (size_t)nz;

        vint32m4_t packed = __riscv_vcompress_vm_i32m4(vcol, mnz, vl);
        vint32m4_t vout = __riscv_vslideup_vx_i32m4(vzero, packed, shift, vl);
        __riscv_vsse32_v_i32m4(base, stride, vout, vl);
    }
}
