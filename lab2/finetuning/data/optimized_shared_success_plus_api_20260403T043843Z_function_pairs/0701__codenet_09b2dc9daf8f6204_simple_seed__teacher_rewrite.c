/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0701
 * Dataset record id: teacher::codenet_09b2dc9daf8f6204_simple_seed::grounded_direct_v1
 * sample_id: codenet_09b2dc9daf8f6204_simple_seed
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
void compact_column_holes(int H, int W, int *restrict v) {
    for (int i = H - 1; i >= 0; --i) {
        for (int j = 0; j < W; ++j) {
            int ij = i * W + j;
            if (v[ij] == -1) {
                for (int y = i - 1; y >= 0; --y) {
                    int yj = y * W + j;
                    if (v[yj] != -1) {
                        int t = v[yj];
                        v[yj] = v[ij];
                        v[ij] = t;
                        break;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_column_holes(int H, int W, int *restrict v)
{
    if (H <= 0 || W <= 0) {
        return;
    }

    int32_t *restrict a = (int32_t *)(void *)v;
    ptrdiff_t byte_stride = (ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);

    for (int j = 0; j < W; ++j) {
        int write = H;
        int i = H;

        while (i > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)i);
            i -= (int)vl;

            int32_t *base = a + (size_t)i * (size_t)W + (size_t)j;
            vint32m1_t vcol = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vcol, -1, vl);
            size_t selected = __riscv_vcpop_m_b32(keep, vl);

            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vsse32_v_i32m1(base, byte_stride, vneg1, vl);

            if (selected) {
                write -= (int)selected;
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(vcol, keep, vl);
                int32_t *dst = a + (size_t)write * (size_t)W + (size_t)j;
                __riscv_vsse32_v_i32m1(dst, byte_stride, packed, selected);
            }
        }
    }
}
