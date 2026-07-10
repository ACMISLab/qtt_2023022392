/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3341
 * Dataset record id: teacher::codenet_7f0d5ab4e451e3b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_7f0d5ab4e451e3b7_simple_seed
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
void simple_seed(int h, int (*restrict a)[5]) {
    for (int i = 1; i < h; ++i) {
        for (int j = 0; j < 5; ++j) {
            int ni = i - 1;
            while (ni >= 0 && a[ni][j] == 0) {
                a[ni][j] = a[ni + 1][j];
                a[ni + 1][j] = 0;
                --ni;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, int (*restrict a)[5])
{
    for (int i = 1; i < h; ++i) {
        int ni_start = i - 1;

        for (int col = 0; col < 5;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - col));

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t active = __riscv_vmseq_vx_i32m1_b32(vzero, 0, vl);

            for (int ni = ni_start; ni >= 0; --ni) {
                int32_t *above = (int32_t *)&a[ni][col];
                int32_t *below = (int32_t *)&a[ni + 1][col];

                vint32m1_t vabove = __riscv_vle32_v_i32m1(above, vl);
                vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(vabove, 0, vl);
                vbool32_t mask = __riscv_vmand_mm_b32(active, is_zero, vl);

                vint32m1_t vbelow = __riscv_vle32_v_i32m1(below, vl);
                __riscv_vse32_v_i32m1_m(mask, above, vbelow, vl);
                __riscv_vse32_v_i32m1_m(mask, below, vzero, vl);

                active = mask;
            }

            col += (int)vl;
        }
    }
}
