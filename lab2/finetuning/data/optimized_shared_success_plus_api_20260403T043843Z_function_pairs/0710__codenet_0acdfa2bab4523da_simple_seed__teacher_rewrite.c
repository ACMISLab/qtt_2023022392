/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0710
 * Dataset record id: teacher::codenet_0acdfa2bab4523da_simple_seed::grounded_direct_v1
 * sample_id: codenet_0acdfa2bab4523da_simple_seed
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
void FallBlock(int height, int (*restrict cell)[5]) {
    for (int col = 0; col < 5; ++col) {
        int empty_row = height - 1;
        for (int row = height - 1; row >= 0; --row) {
            int v = cell[row][col];
            if (v != 0) {
                cell[empty_row][col] = v;
                cell[row][col] = (empty_row == row) ? v : 0;
                --empty_row;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void FallBlock(int height, int (*restrict cell)[5])
{
    if (height <= 0) return;

    const ptrdiff_t stride = (ptrdiff_t)(5 * (int)sizeof(cell[0][0]));

    for (int col = 0; col < 5; ++col) {
        int write_row = height - 1;
        for (int row = height - 1; row >= 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(row + 1));

            const int *src = &cell[row][col];
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, -stride, vl);

            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(m, vl);

            __riscv_vsse32_v_i32m1(&cell[row][col], -stride, __riscv_vmv_v_x_i32m1(0, vl), vl);

            if (cnt != 0) {
                vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(v, m, vl);
                size_t vl2 = __riscv_vsetvl_e32m1(cnt);
                __riscv_vsse32_v_i32m1(&cell[write_row][col], -stride, vcomp, vl2);
                write_row -= (int)cnt;
            }

            row -= (int)vl;
        }
    }
}
