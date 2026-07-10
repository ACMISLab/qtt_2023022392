/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0846
 * Dataset record id: teacher::codenet_13ef02d1a9d34438_variant_a::grounded_direct_v1
 * sample_id: codenet_13ef02d1a9d34438_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int reduce_gcd_strided_conditional(const int *arr, int length, int stride, int min_abs, int *used_count)
{
    if (used_count) {
        *used_count = 0;
    }
    if (!arr || length <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int i = 0;
    int used = 0;

    while (i < length) {
        int v = *(arr + i);
        int abs_v = v < 0 ? -v : v;

        if (abs_v >= min_abs && abs_v != 0) {
            if (g == 0) {
                g = abs_v;
            } else {
                int a = g;
                int b = abs_v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
            used++;
        }

        i += stride;
    }

    if (used_count) {
        *used_count = used;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_gcd_strided_conditional(const int *arr, int length, int stride, int min_abs, int *used_count)
{
    if (used_count) {
        *used_count = 0;
    }
    if (!arr || length <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int used = 0;

    const int32_t *arr32 = (const int32_t *)arr;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int count = (length - 1) / stride + 1;
    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *base = arr32 + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vbool32_t m;
        if (min_abs <= 0) {
            m = m_nz;
        } else {
            vbool32_t m_pos = __riscv_vmsge_vx_i32m1_b32(v, min_abs, vl);
            vbool32_t m_neg = __riscv_vmsle_vx_i32m1_b32(v, -min_abs, vl);
            vbool32_t m_abs = __riscv_vmor_mm_b32(m_pos, m_neg, vl);
            m = __riscv_vmand_mm_b32(m_abs, m_nz, vl);
        }

        for (vbool32_t todo = m;;) {
            long pos = __riscv_vfirst_m_b32(todo, vl);
            if (pos < 0) {
                break;
            }

            vint32m1_t slid = __riscv_vslidedown_vx_i32m1(v, (size_t)pos, vl);
            int val = (int)__riscv_vmv_x_s_i32m1_i32(slid);
            int abs_v = val < 0 ? -val : val;

            if (g == 0) {
                g = abs_v;
            } else {
                int a = g;
                int b = abs_v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
            used++;

            vbool32_t first = __riscv_vmsof_m_b32(todo, vl);
            todo = __riscv_vmxor_mm_b32(todo, first, vl);
        }

        idx += (int)vl;
    }

    if (used_count) {
        *used_count = used;
    }
    return g;
}
