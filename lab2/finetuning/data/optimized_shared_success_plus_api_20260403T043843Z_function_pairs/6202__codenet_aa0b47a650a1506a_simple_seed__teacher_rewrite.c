/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6202
 * Dataset record id: teacher::codenet_aa0b47a650a1506a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aa0b47a650a1506a_simple_seed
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
_Bool move(int H, int W, int *restrict S) {
    int moved = 0;
    for (int i = H - 2; i >= 0; --i) {
        int row = i * W;
        int row_below = row + W;
        for (int j = 0; j < W; ++j) {
            int idx = row + j;
            int below_idx = row_below + j;
            int v = S[idx];
            int b = S[below_idx];
            int can_move = (v != -1) && (b == -1);
            S[below_idx] = can_move ? v : b;
            S[idx] = can_move ? -1 : v;
            moved |= can_move;
        }
    }
    return moved != 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool move(int H, int W, int *restrict S)
{
    if (H <= 1 || W <= 0) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)W);
    vbool32_t moved_mask = __riscv_vmclr_m_b32(vlmax);
    const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);

    for (int i = H - 2; i >= 0; --i) {
        int row = i * W;
        int row_below = row + W;

        for (int j = 0; j < W; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - j));

            int idx = row + j;
            int below_idx = row_below + j;

            vint32m1_t vvec = __riscv_vle32_v_i32m1((const int32_t *)(S + idx), vl);
            vint32m1_t bvec = __riscv_vle32_v_i32m1((const int32_t *)(S + below_idx), vl);

            vbool32_t m_v = __riscv_vmsne_vx_i32m1_b32(vvec, -1, vl);
            vbool32_t m_b = __riscv_vmseq_vx_i32m1_b32(bvec, -1, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_v, m_b, vl);

            moved_mask = __riscv_vmor_mm_b32(moved_mask, m, vl);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)(S + below_idx), vvec, vl);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)(S + idx), vneg1, vl);

            j += (int)vl;
        }
    }

    return __riscv_vcpop_m_b32(moved_mask, vlmax) != 0;
}
