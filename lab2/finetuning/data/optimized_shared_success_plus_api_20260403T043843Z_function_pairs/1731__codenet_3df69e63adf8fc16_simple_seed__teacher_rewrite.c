/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1731
 * Dataset record id: teacher::codenet_3df69e63adf8fc16_simple_seed::grounded_direct_v1
 * sample_id: codenet_3df69e63adf8fc16_simple_seed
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
int CountIsland(int w, int h, const int c[restrict][50]) {
    int r = 0;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            r += (c[i][j] == 1);
        }
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int CountIsland(int w, int h, const int c[restrict][50])
{
    if (w <= 0 || h <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)w);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vacc = vzero;
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    for (int i = 0; i < h; ++i) {
        int j = 0;

        for (; j + (int)vl <= w; j += (int)vl) {
            const int32_t *p = (const int32_t *)(const void *)&c[i][j];
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, meq1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        }

        if (j < w) {
            int remaining = w - j;
            int tail_start = w - (int)vl;
            const int32_t *p = (const int32_t *)(const void *)&c[i][tail_start];
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, meq1, vl);

            int offset = (int)vl - remaining;
            vbool32_t mtail =
                __riscv_vmsgtu_vx_u32m1_b32(vid, (uint32_t)(offset - 1), vl);
            vcnt = __riscv_vmerge_vvm_i32m1(vzero, vcnt, mtail, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t r = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&r, vred, vl1);
    return (int)r;
}
