/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1809
 * Dataset record id: teacher::codenet_410cf26f897e3c75_simple_seed::grounded_direct_v1
 * sample_id: codenet_410cf26f897e3c75_simple_seed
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
    _Bool f = 0;
    for (int j = 0; j < w; ++j) {
        int base = j * h;
        for (int i = h - 1; i > 0; --i) {
            int idx = base + i;
            int up_idx = idx - 1;
            int cur = fie[idx];
            int up = fie[up_idx];
            int move = (cur == 0);
            fie[idx] = move ? up : cur;
            fie[up_idx] = move ? 0 : up;
            f |= (_Bool)(move & (up != 0));
        }
    }
    return f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool down(int h, int w, int *restrict fie)
{
    _Bool f = 0;
    if (h <= 1 || w <= 0) return 0;

    for (int j = 0; j < w; ++j) {
        int32_t *col = (int32_t *)fie + (size_t)j * (size_t)h;

        int carry_has_zero = 0;
        for (int end = h; end > 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)end);
            int n = (int)vl;
            int start = end - n;

            vint32m1_t vcur = __riscv_vle32_v_i32m1(col + start, vl);

            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vcur, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vz = __riscv_vmerge_vxm_i32m1(vzero, 1, mzero, vl);

            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vz, shift, vl);
                vz = __riscv_vor_vv_i32m1(vz, vshift, vl);
            }

            if (carry_has_zero) {
                vz = __riscv_vmv_v_x_i32m1(1, vl);
            }

            vbool32_t msuf = __riscv_vmsne_vx_i32m1_b32(vz, 0, vl);

            int32_t prev = (start > 0) ? col[start - 1] : 0;
            vint32m1_t vup = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);

            __riscv_vse32_v_i32m1(col + start, vcur, vl);
            __riscv_vse32_v_i32m1_m(msuf, col + start, vup, vl);

            if (!carry_has_zero) {
                carry_has_zero = (__riscv_vmv_x_s_i32m1_i32(vz) != 0);
            }

            if (!f) {
                vbool32_t mup_nz = __riscv_vmsne_vx_i32m1_b32(vup, 0, vl);
                vint32m1_t vup_nz = __riscv_vmerge_vxm_i32m1(vzero, 1, mup_nz, vl);
                vint32m1_t vmove = __riscv_vand_vv_i32m1(vz, vup_nz, vl);

                for (size_t shift = 1; shift < vl; shift <<= 1) {
                    vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vmove, shift, vl);
                    vmove = __riscv_vor_vv_i32m1(vmove, vshift, vl);
                }
                if (__riscv_vmv_x_s_i32m1_i32(vmove) != 0) f = 1;
            }

            end = start;
        }
    }

    return f;
}
