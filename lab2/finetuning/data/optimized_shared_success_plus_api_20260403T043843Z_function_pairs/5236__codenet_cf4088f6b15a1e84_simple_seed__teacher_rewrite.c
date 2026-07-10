/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5236
 * Dataset record id: teacher::codenet_cf4088f6b15a1e84_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf4088f6b15a1e84_simple_seed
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
void fall_down(int h, int w, int *restrict ts) {
    for (int y = h - 1; y >= 0; --y) {
        for (int y2 = y + 1; y2 < h; ++y2) {
            int row = y2 * w;
            int up_row = row - w;
            for (int x = 0; x < w; ++x) {
                int i = row + x;
                int j = up_row + x;
                int below = ts[i];
                int above = ts[j];
                int move = (below == 0);
                ts[i] = move ? above : below;
                ts[j] = move ? 0 : above;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall_down(int h, int w, int *restrict ts)
{
    for (int y = h - 1; y >= 0; --y) {
        for (int y2 = y + 1; y2 < h; ++y2) {
            int row = y2 * w;
            int up_row = row - w;
            int x = 0;
            while (x < w) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - x));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t *belowp = (int32_t *)(ts + row + x);
                int32_t *abovep = (int32_t *)(ts + up_row + x);

                vint32m1_t belowv = __riscv_vle32_v_i32m1(belowp, vl);
                vint32m1_t abovev = __riscv_vle32_v_i32m1(abovep, vl);

                vbool32_t move = __riscv_vmseq_vx_i32m1_b32(belowv, 0, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1_mu(move, vzero, abovev, belowv, vl);
                vint32m1_t new_below = __riscv_vadd_vv_i32m1(belowv, vdiff, vl);
                vint32m1_t new_above = __riscv_vsub_vv_i32m1_mu(move, abovev, abovev, abovev, vl);

                __riscv_vse32_v_i32m1(belowp, new_below, vl);
                __riscv_vse32_v_i32m1(abovep, new_above, vl);

                x += (int)vl;
            }
        }
    }
}
