/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6040
 * Dataset record id: teacher::codenet_3bbf08b1c3c7cf67_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3bbf08b1c3c7cf67_simple_seed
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
void compact_columns_remove_neg1(int h, int w, int *restrict a) {
    for (int i = 0; i < w; ++i) {
        int pos = 0;
        for (int j = 0; j < h; ++j) {
            int v = a[j * w + i];
            if (v != -1) {
                a[pos * w + i] = v;
                ++pos;
            }
        }
        for (int j = pos; j < h; ++j) {
            a[j * w + i] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_columns_remove_neg1(int h, int w, int *restrict a)
{
    if (h <= 0 || w <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)w * (ptrdiff_t)sizeof(int32_t);

    for (int col = 0; col < w; ++col) {
        int pos = 0;
        int row = 0;
        while (row < h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - row));

            const int32_t *colp = (const int32_t *)&a[row * w + col];
            vint32m1_t v = __riscv_vlse32_v_i32m1(colp, stride_bytes, vl);

            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(v, -1, vl);
            size_t cnt = __riscv_vcpop_m_b32(keep, vl);
            if (cnt != 0) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, keep, vl);
                size_t vl_store = __riscv_vsetvl_e32m1(cnt);
                int32_t *outp = (int32_t *)&a[pos * w + col];
                __riscv_vsse32_v_i32m1(outp, stride_bytes, packed, vl_store);
                pos += (int)cnt;
            }

            row += (int)vl;
        }

        for (int row2 = pos; row2 < h;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - row2));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            int32_t *outp = (int32_t *)&a[row2 * w + col];
            __riscv_vsse32_v_i32m1(outp, stride_bytes, vneg1, vl);
            row2 += (int)vl;
        }
    }
}
