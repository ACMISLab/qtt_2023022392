/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3034
 * Dataset record id: teacher::codenet_70d1497fb0088361_simple_seed::grounded_direct_v1
 * sample_id: codenet_70d1497fb0088361_simple_seed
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
void simple_seed_fill_column(int h, int width, int j, int *restrict b) {
    for (int i = h - 1; i >= 1; --i) {
        int pos = i * width + j;
        if (b[pos] == 0) {
            int idx = i - 1;
            while (idx >= 0 && b[idx * width + j] == 0) {
                --idx;
            }
            if (idx >= 0) {
                b[pos] = b[idx * width + j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fill_column(int h, int width, int j, int *restrict b)
{
    if (h <= 1) return;

    int32_t *base = (int32_t *)b + j;
    ptrdiff_t stride = (ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);

    int32_t last = base[0];

    int i = 1;
    while (i < h) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
        int32_t *p = base + (ptrdiff_t)i * (ptrdiff_t)width;

        vint32m1_t v = __riscv_vlse32_v_i32m1(p, stride, vl);
        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t mlane0 = __riscv_vmseq_vx_u32m1_b32(vid, 0, vl);
        vbool32_t mfill0 = __riscv_vmand_mm_b32(mlane0, mzero, vl);
        v = __riscv_vmerge_vxm_i32m1(v, last, mfill0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            mzero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vzero, v, shift, vl);
            v = __riscv_vmerge_vvm_i32m1(v, vsh, mzero, vl);
        }

        __riscv_vsse32_v_i32m1(p, stride, v, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, (size_t)(vl - 1), vl);
        int32_t last_buf[1];
        __riscv_vse32_v_i32m1(last_buf, vlast, (size_t)1);
        last = last_buf[0];

        i += (int)vl;
    }
}
