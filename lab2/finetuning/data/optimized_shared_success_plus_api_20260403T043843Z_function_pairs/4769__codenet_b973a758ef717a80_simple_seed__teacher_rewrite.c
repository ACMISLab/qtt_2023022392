/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4769
 * Dataset record id: teacher::codenet_b973a758ef717a80_simple_seed::grounded_direct_v1
 * sample_id: codenet_b973a758ef717a80_simple_seed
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
int compact_columns_down(int h, int w, int *restrict a, int ret) {
    for (int x = 0; x < w; ++x) {
        int y2 = h - 1;
        for (int y = h - 1; y >= 0; --y) {
            int src = y * w + x;
            int v = a[src];
            int keep = (v != -1);
            int move = keep && (y < y2);
            int dst = y2 * w + x;

            a[dst] = move ? v : a[dst];
            a[src] = move ? -1 : a[src];
            y2 -= keep;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_columns_down(int h, int w, int *restrict a, int ret)
{
    if (h <= 0 || w <= 0) {
        return ret;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int32_t);

    for (int x = 0; x < w; ++x) {
        int y2 = h - 1;
        for (int y = h - 1; y >= 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y + 1));

            const int32_t *src_base = (const int32_t *)(a + y * w + x);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(src_base, -byte_stride, vl);
            vbool32_t m_keep = __riscv_vmsne_vx_i32m1_b32(vs, -1, vl);
            size_t kept = __riscv_vcpop_m_b32(m_keep, vl);

            if (kept) {
                vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vs, m_keep, vl);
                int32_t *dst_base = (int32_t *)(a + y2 * w + x);
                __riscv_vsse32_v_i32m1(dst_base, -byte_stride, vpack, kept);
                y2 -= (int)kept;
            }

            y -= (int)vl;
        }

        while (y2 >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y2 + 1));

            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            int32_t *dst_base = (int32_t *)(a + y2 * w + x);
            __riscv_vsse32_v_i32m1(dst_base, -byte_stride, vneg1, vl);

            y2 -= (int)vl;
        }
    }

    return ret;
}
