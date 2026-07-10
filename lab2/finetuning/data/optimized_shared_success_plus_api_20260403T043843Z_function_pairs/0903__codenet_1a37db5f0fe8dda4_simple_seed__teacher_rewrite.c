/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0903
 * Dataset record id: teacher::codenet_1a37db5f0fe8dda4_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a37db5f0fe8dda4_simple_seed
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
void update_newfield(int h, int w, int *restrict newfield, const int *restrict field) {
    int clamp_cols = (w < 5) ? w : 5;
    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            newfield[row + x] += field[row + x];
        }
        for (int i = 0; i < clamp_cols; ++i) {
            int idx = row + i;
            int v = newfield[idx];
            newfield[idx] = (v < 0) ? 0 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_newfield(int h, int w, int *restrict newfield, const int *restrict field)
{
    if (h <= 0 || w <= 0) return;

    int clamp_cols = (w < 5) ? w : 5;

    for (int y = 0; y < h; ++y) {
        int row = y * w;
        int *restrict newrow = newfield + row;
        const int *restrict fldrow = field + row;

        int x = 0;
        while (x < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - x));
            vint32m1_t vnf = __riscv_vle32_v_i32m1((const int32_t *)(newrow + x), vl);
            vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(fldrow + x), vl);
            vnf = __riscv_vadd_vv_i32m1(vnf, vf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(newrow + x), vnf, vl);
            x += (int)vl;
        }

        if (clamp_cols > 0) {
            size_t vlc = __riscv_vsetvl_e32m1((size_t)clamp_cols);
            vint32m1_t vn = __riscv_vle32_v_i32m1((const int32_t *)newrow, vlc);
            vn = __riscv_vmax_vx_i32m1(vn, 0, vlc);
            __riscv_vse32_v_i32m1((int32_t *)newrow, vn, vlc);
        }
    }
}
