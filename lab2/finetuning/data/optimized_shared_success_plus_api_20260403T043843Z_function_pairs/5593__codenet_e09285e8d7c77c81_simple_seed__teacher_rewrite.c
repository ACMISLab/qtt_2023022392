/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5593
 * Dataset record id: teacher::codenet_e09285e8d7c77c81_simple_seed::grounded_direct_v1
 * sample_id: codenet_e09285e8d7c77c81_simple_seed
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
_Bool down(int h, int w, int *restrict fie) {
    _Bool moved = 0;
    for (int i = h - 1; i > 0; --i) {
        int row = i * w;
        int up_row = row - w;
        for (int j = 0; j < w; ++j) {
            int idx = row + j;
            int up = up_row + j;
            int cur = fie[idx];
            int src = fie[up];
            int take = (cur == 0);
            fie[idx] = take ? src : cur;
            fie[up] = take ? 0 : src;
            moved |= (_Bool)(take && src != 0);
        }
    }
    return moved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool down(int h, int w, int *restrict fie)
{
    _Bool moved = 0;
    if (w <= 0 || h <= 1) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
    vint32m1_t vacc_moved = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = h - 1; i > 0; --i) {
        int row = i * w;
        int up_row = row - w;

        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));

            int32_t *curp = (int32_t *)(fie + row + j);
            int32_t *srcp = (int32_t *)(fie + up_row + j);

            vint32m1_t vcur = __riscv_vle32_v_i32m1(curp, vl);
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(srcp, vl);

            vbool32_t mtake = __riscv_vmseq_vx_i32m1_b32(vcur, 0, vl);

            vint32m1_t vnew_cur = __riscv_vmerge_vvm_i32m1(vcur, vsrc, mtake, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vnew_src = __riscv_vmerge_vvm_i32m1(vsrc, vzero, mtake, vl);

            __riscv_vse32_v_i32m1(curp, vnew_cur, vl);
            __riscv_vse32_v_i32m1(srcp, vnew_src, vl);

            vbool32_t msrc_nz = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);
            vbool32_t mmoved = __riscv_vmand_mm_b32(mtake, msrc_nz, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vmoved_lane = __riscv_vmerge_vvm_i32m1(vzero, vone, mmoved, vl);
            vacc_moved = __riscv_vor_vv_i32m1(vacc_moved, vmoved_lane, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc_moved, vzero, vlmax);
    int32_t sum_buf[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(sum_buf, vsum, vl1);
    moved = (_Bool)(sum_buf[0] != 0);
    return moved;
}
