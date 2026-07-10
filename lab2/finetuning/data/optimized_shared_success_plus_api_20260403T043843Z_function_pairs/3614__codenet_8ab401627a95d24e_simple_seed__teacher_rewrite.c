/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3614
 * Dataset record id: teacher::codenet_8ab401627a95d24e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ab401627a95d24e_simple_seed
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
_Bool simple_seed(int H, int W, int maps[restrict H][W]) {
    _Bool res = 0;
    for (int j = 0; j < W; ++j) {
        for (int i = H - 2; i >= 0; --i) {
            int cur = maps[i][j];
            int down = maps[i + 1][j];
            int can_move = (down == 0 && cur != 0);
            maps[i + 1][j] = can_move ? cur : down;
            maps[i][j] = can_move ? 0 : cur;
            res = (_Bool)(res | can_move);
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool simple_seed(int H, int W, int maps[restrict H][W])
{
    _Bool res = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = H - 2; i >= 0; --i) {
        int32_t *curp = (int32_t *)&maps[i][0];
        int32_t *downp = (int32_t *)&maps[i + 1][0];
        vint32m1_t vany = vzero;

        int j = 0;
        while (j < W) {
            const size_t rem = (size_t)(W - j);
            const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

            vint32m1_t vcur = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(curp + j), vlmax);
            vint32m1_t vdown = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(downp + j), vlmax);

            vbool32_t m_down0 = __riscv_vmseq_vx_i32m1_b32_m(mask, vdown, 0, vlmax);
            vbool32_t m_can = __riscv_vmsne_vx_i32m1_b32_m(m_down0, vcur, 0, vlmax);

            vint32m1_t vnew_down = __riscv_vmerge_vvm_i32m1(vdown, vcur, m_can, vlmax);
            vint32m1_t vnew_cur = __riscv_vmerge_vxm_i32m1(vcur, 0, m_can, vlmax);

            __riscv_vse32_v_i32m1_m(mask, (int32_t *)(downp + j), vnew_down, vlmax);
            __riscv_vse32_v_i32m1_m(mask, (int32_t *)(curp + j), vnew_cur, vlmax);

            vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, m_can, vlmax);
            vany = __riscv_vor_vv_i32m1(vany, vflags, vlmax);

            j += (int)vlmax;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vany, vzero, vlmax);
        int32_t any = 0;
        __riscv_vse32_v_i32m1(&any, red, 1);
        res = (_Bool)(res | (any != 0));
    }

    return res;
}
