/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0703
 * Dataset record id: teacher::codenet_09e012a87523f0f6_simple_seed::grounded_direct_v1
 * sample_id: codenet_09e012a87523f0f6_simple_seed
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
void simple_seed(int h, int (*restrict vv)[5], const int (*restrict ww)[5]) {
    for (int j = 0; j < 5; ++j) {
        int write = h - 1;
        for (int i = h - 1; i >= 0; --i) {
            int x = ww[i][j] ? 0 : vv[i][j];
            if (x != 0) {
                vv[i][j] = 0;
                vv[write][j] = x;
                --write;
            } else {
                vv[i][j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, int (*restrict vv)[5], const int (*restrict ww)[5])
{
    if (h <= 0) {
        return;
    }

    int32_t *vptr = (int32_t *)(void *)&vv[0][0];
    const int32_t *wptr = (const int32_t *)(const void *)&ww[0][0];

    ptrdiff_t byte_stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);

    for (int j = 0; j < 5; ++j) {
        int write = h;
        int i = h;

        while (i > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)i);
            i -= (int)vl;

            int32_t *vbase = vptr + (size_t)i * 5u + (size_t)j;
            const int32_t *wbase = wptr + (size_t)i * 5u + (size_t)j;

            vint32m1_t vvals = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
            vint32m1_t wvals = __riscv_vlse32_v_i32m1(wbase, byte_stride, vl);

            vbool32_t w0 = __riscv_vmseq_vx_i32m1_b32(wvals, 0, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vvals, 0, vl);
            vbool32_t keep = __riscv_vmand_mm_b32(w0, nz, vl);
            size_t selected = __riscv_vcpop_m_b32(keep, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(vbase, byte_stride, vzero, vl);

            if (selected) {
                write -= (int)selected;
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(vvals, keep, vl);
                int32_t *dst = vptr + (size_t)write * 5u + (size_t)j;
                __riscv_vsse32_v_i32m1(dst, byte_stride, packed, selected);
            }
        }
    }
}
