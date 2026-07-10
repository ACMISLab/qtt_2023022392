/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6133
 * Dataset record id: teacher::codenet_86eb0eec34e18e2a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_86eb0eec34e18e2a_simple_seed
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
void move_up_row_step_5x5(int fld[restrict static 5][5], int i) {
    for (int j = 0; j < 5; ++j) {
        int v = fld[i][j];
        if (v != 0) {
            int y = i - 1;
            while (y >= 0 && fld[y][j] == 0) {
                --y;
            }
            ++y;
            if (y != i) {
                fld[y][j] = v;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_up_row_step_5x5(int fld[restrict static 5][5], int i) {
    size_t vl = __riscv_vsetvl_e32m1(5);
    vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&fld[i][0], vl);
    vbool32_t nonzero_v = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);

    if (i <= 0) {
        return;
    }

    vbool32_t search = nonzero_v;
    vbool32_t z = __riscv_vmsne_vv_i32m1_b32(vrow, vrow, vl);
    vbool32_t dest0 = z;
    vbool32_t dest1 = z;
    vbool32_t dest2 = z;
    vbool32_t dest3 = z;
    vbool32_t dest4 = z;

    for (int y = i - 1; y >= 0; --y) {
        vint32m1_t above = __riscv_vle32_v_i32m1((const int32_t *)&fld[y][0], vl);
        vbool32_t above_nonzero = __riscv_vmsne_vx_i32m1_b32(above, 0, vl);
        vbool32_t stop = __riscv_vmand_mm_b32(search, above_nonzero, vl);

        if (y == 0) {
            dest1 = __riscv_vmor_mm_b32(dest1, stop, vl);
        } else if (y == 1) {
            dest2 = __riscv_vmor_mm_b32(dest2, stop, vl);
        } else if (y == 2) {
            dest3 = __riscv_vmor_mm_b32(dest3, stop, vl);
        } else if (y == 3) {
            dest4 = __riscv_vmor_mm_b32(dest4, stop, vl);
        }

        vbool32_t above_zero = __riscv_vmseq_vx_i32m1_b32(above, 0, vl);
        search = __riscv_vmand_mm_b32(search, above_zero, vl);
    }

    dest0 = __riscv_vmor_mm_b32(dest0, search, vl);

    if (i != 0) {
        __riscv_vse32_v_i32m1_m(dest0, (int32_t *)&fld[0][0], vrow, vl);
    }
    if (i != 1) {
        __riscv_vse32_v_i32m1_m(dest1, (int32_t *)&fld[1][0], vrow, vl);
    }
    if (i != 2) {
        __riscv_vse32_v_i32m1_m(dest2, (int32_t *)&fld[2][0], vrow, vl);
    }
    if (i != 3) {
        __riscv_vse32_v_i32m1_m(dest3, (int32_t *)&fld[3][0], vrow, vl);
    }
    if (i != 4) {
        __riscv_vse32_v_i32m1_m(dest4, (int32_t *)&fld[4][0], vrow, vl);
    }
}
