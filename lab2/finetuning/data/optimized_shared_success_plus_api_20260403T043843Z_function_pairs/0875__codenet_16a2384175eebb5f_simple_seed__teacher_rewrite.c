/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0875
 * Dataset record id: teacher::codenet_16a2384175eebb5f_simple_seed::grounded_direct_v1
 * sample_id: codenet_16a2384175eebb5f_simple_seed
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
_Bool simple_seed(int h, int W, int *restrict m) {
    _Bool hit = 0;
    for (int y = h - 1; y > 0; --y) {
        int row = y * W;
        int prev = row - W;
        for (int x = 0; x < W; ++x) {
            int below = m[row + x];
            int above = m[prev + x];
            int move = (below == 0 && above != 0);
            hit = hit || move;
            m[row + x] = move ? above : below;
            m[prev + x] = move ? 0 : above;
        }
    }
    return hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool simple_seed(int h, int W, int *restrict m)
{
    _Bool hit = 0;
    for (int y = h - 1; y > 0; --y) {
        int row = y * W;
        int prev = row - W;
        int x = 0;
        size_t vl = __riscv_vsetvl_e32m1((size_t)W);

        vint32m1_t vhit = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);

        for (; x + (int)vl <= W; x += (int)vl) {
            int32_t *below_p = (int32_t *)(m + row + x);
            int32_t *above_p = (int32_t *)(m + prev + x);

            vint32m1_t vbelow = __riscv_vle32_v_i32m1(below_p, vl);
            vint32m1_t vabove = __riscv_vle32_v_i32m1(above_p, vl);

            vbool32_t below_is_zero = __riscv_vmseq_vx_i32m1_b32(vbelow, 0, vl);
            vbool32_t above_is_nz = __riscv_vmsne_vx_i32m1_b32(vabove, 0, vl);
            vbool32_t move_mask = __riscv_vmand_mm_b32(below_is_zero, above_is_nz, vl);

            vint32m1_t vnew_below = __riscv_vmerge_vvm_i32m1(vbelow, vabove, move_mask, vl);
            vint32m1_t vnew_above = __riscv_vmerge_vxm_i32m1(vabove, 0, move_mask, vl);

            __riscv_vse32_v_i32m1(below_p, vnew_below, vl);
            __riscv_vse32_v_i32m1(above_p, vnew_above, vl);

            vint32m1_t vmove_i = __riscv_vmerge_vvm_i32m1(vzeros, vones, move_mask, vl);
            vhit = __riscv_vor_vv_i32m1(vhit, vmove_i, vl);
        }

        vint32m1_t vred = __riscv_vredor_vs_i32m1_i32m1(vhit, vzeros, vl);
        hit = hit || (__riscv_vmv_x_s_i32m1_i32(vred) != 0);

        for (; x < W; ++x) {
            int below = m[row + x];
            int above = m[prev + x];
            int move = (below == 0 && above != 0);
            hit = hit || (_Bool)move;
            m[row + x] = move ? above : below;
            m[prev + x] = move ? 0 : above;
        }
    }
    return hit;
}
