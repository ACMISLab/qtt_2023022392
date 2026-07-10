/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2776
 * Dataset record id: teacher::codenet_6654054ac7810b1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_6654054ac7810b1f_simple_seed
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
void settle_grid_columns(int h, int w, int *restrict grid) {
    for (int x = 0; x < w; ++x) {
        int flag = 1;
        while (flag) {
            flag = 0;
            for (int y = h - 1; y > 0; --y) {
                int idx = y * w + x;
                int above = idx - w;
                if (grid[idx] == 0 && grid[above] > 0) {
                    int tmp = grid[idx];
                    grid[idx] = grid[above];
                    grid[above] = tmp;
                    flag = 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_grid_columns(int h, int w, int *restrict grid)
{
    if (h <= 1 || w <= 0) {
        return;
    }

    for (int pass = 0; pass < h - 1; ++pass) {
        for (int y = h - 1; y > 0; --y) {
            int32_t *row = (int32_t *)(grid + y * w);
            int32_t *above = row - w;

            int x = 0;
            while (x < w) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - x));

                vint32m1_t vcur = __riscv_vle32_v_i32m1(row + x, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(above + x, vl);

                vbool32_t mcur0 = __riscv_vmseq_vx_i32m1_b32(vcur, 0, vl);
                vbool32_t mup_pos = __riscv_vmsgt_vx_i32m1_b32(vup, 0, vl);
                vbool32_t mswap = __riscv_vmand_mm_b32(mcur0, mup_pos, vl);

                __riscv_vse32_v_i32m1_m(mswap, row + x, vup, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1_m(mswap, above + x, vzero, vl);

                x += (int)vl;
            }
        }
    }
}
