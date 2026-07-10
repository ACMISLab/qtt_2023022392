/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4821
 * Dataset record id: teacher::codenet_bbdbfcb0c286f4c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbdbfcb0c286f4c1_simple_seed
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
    _Bool fl = 0;
    int last = (H - 1) * W - 1;

    for (int idx = last; idx >= 0; --idx) {
        int cur = S[idx];
        int below = S[idx + W];
        int can_move = (cur != -1) && (below == -1);

        S[idx + W] = can_move ? cur : below;
        S[idx] = can_move ? -1 : cur;
        fl |= (_Bool)can_move;
    }

    return fl;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool move(int H, int W, int *restrict S)
{
    if (H <= 1 || W <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vid, (uint32_t)sizeof(int32_t), vlmax);
    vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int r = H - 2; r >= 0; --r) {
        int *row = S + r * W;
        int *below_row = row + W;

        int j = 0;
        while (j < W) {
            int32_t remaining = W - j;
            int32_t limit = remaining - 1;
            vbool32_t m_active = __riscv_vmsle_vx_i32m1_b32(vid_i, limit, vlmax);

            const int32_t *row32 = (const int32_t *)(row + j);
            const int32_t *below32 = (const int32_t *)(below_row + j);
            vint32m1_t cur = __riscv_vluxei32_v_i32m1_m(m_active, row32, vidx, vlmax);
            vint32m1_t below = __riscv_vluxei32_v_i32m1_m(m_active, below32, vidx, vlmax);

            vbool32_t cur_valid = __riscv_vmsne_vx_i32m1_b32(cur, -1, vlmax);
            vbool32_t below_empty = __riscv_vmseq_vx_i32m1_b32(below, -1, vlmax);
            vbool32_t can_move = __riscv_vmand_mm_b32(cur_valid, below_empty, vlmax);
            can_move = __riscv_vmand_mm_b32(can_move, m_active, vlmax);

            vint32m1_t new_below = __riscv_vmerge_vvm_i32m1(below, cur, can_move, vlmax);
            vint32m1_t minus1v = __riscv_vmv_v_x_i32m1(-1, vlmax);
            vint32m1_t new_cur = __riscv_vmerge_vvm_i32m1(cur, minus1v, can_move, vlmax);

            __riscv_vsuxei32_v_i32m1_m(m_active, (int32_t *)(below_row + j), vidx, new_below,
                                       vlmax);
            __riscv_vsuxei32_v_i32m1_m(m_active, (int32_t *)(row + j), vidx, new_cur, vlmax);

            vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(vzero, 1, can_move, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vlmax);

            j += (int)vlmax;
        }
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, vsum, vl1);
    return (_Bool)(tmp != 0);
}
