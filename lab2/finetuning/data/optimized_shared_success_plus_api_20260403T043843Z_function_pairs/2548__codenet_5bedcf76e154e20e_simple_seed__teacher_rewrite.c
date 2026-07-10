/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2548
 * Dataset record id: teacher::codenet_5bedcf76e154e20e_simple_seed::grounded_direct_v1
 * sample_id: codenet_5bedcf76e154e20e_simple_seed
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
int fill_remaining_cells(int H, int W, const unsigned char *restrict used_mask, int *restrict C, int used) {
    for (int hi = 0; hi < H; ++hi) {
        int row = hi * W;
        for (int wi = 0; wi < W; ++wi) {
            int idx = row + wi;
            int is_free = (used_mask[idx] == 0);
            C[idx] = is_free ? used : C[idx];
            used -= is_free;
        }
    }
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_remaining_cells(int H, int W, const unsigned char *restrict used_mask, int *restrict C, int used)
{
    for (int hi = 0; hi < H; ++hi) {
        int row = hi * W;
        int wi = 0;
        while (wi < W) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(W - wi));

            const unsigned char *mask_row = used_mask + row + wi;
            int32_t *c_row = (int32_t *)(C + row + wi);

            vuint8m1_t vmask = __riscv_vle8_v_u8m1(mask_row, vl);
            vbool8_t mfree = __riscv_vmseq_vx_u8m1_b8(vmask, 0, vl);

            vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t vfree = __riscv_vmerge_vxm_i32m4(vzero32, 1, mfree, vl);

            vint32m4_t scan = vfree;
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m4_t shifted = __riscv_vslideup_vx_i32m4(vzero32, scan, off, vl);
                scan = __riscv_vadd_vv_i32m4(scan, shifted, vl);
            }

            vint32m4_t prefix_excl = __riscv_vsub_vv_i32m4(scan, vfree, vl);
            vint32m4_t vused = __riscv_vmv_v_x_i32m4(used, vl);
            vint32m4_t vout = __riscv_vsub_vv_i32m4(vused, prefix_excl, vl);

            __riscv_vse32_v_i32m4_m(mfree, c_row, vout, vl);

            vint32m4_t vlast = __riscv_vslidedown_vx_i32m4(scan, vl - 1, vl);
            int32_t free_cnt = __riscv_vmv_x_s_i32m4_i32(vlast);
            used -= (int)free_cnt;

            wi += (int)vl;
        }
    }
    return used;
}
