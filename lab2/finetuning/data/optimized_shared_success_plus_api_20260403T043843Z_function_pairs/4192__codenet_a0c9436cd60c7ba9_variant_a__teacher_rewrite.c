/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4192
 * Dataset record id: teacher::codenet_a0c9436cd60c7ba9_variant_a::grounded_direct_v1
 * sample_id: codenet_a0c9436cd60c7ba9_variant_a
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
int gcd_reduce_strided_positive(const int *data, int length, int stride, int threshold, int *used_count) {
    if (data == 0 || used_count == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int used = 0;

    for (int i = 0; i < length; ++i) {
        int v = data[i * stride];
        if (v <= threshold || v <= 0) {
            continue;
        }

        if (g == 0) {
            g = v;
        } else {
            int x = g;
            int y = v;
            while (y != 0) {
                int r = x % y;
                x = y;
                y = r;
            }
            g = x;
        }

        ++used;
        if (g == 1) {
            break;
        }
    }

    *used_count = used;
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_strided_positive(const int *data, int length, int stride, int threshold, int *used_count)
{
    if (data == 0 || used_count == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int used = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length && g != 1; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const int32_t *base = (const int32_t *)data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t gt_threshold = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
        vbool32_t gt_zero = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vbool32_t active = __riscv_vmand_mm_b32(gt_threshold, gt_zero, vl);

        const int *base_scalar = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        while (g != 1) {
            long idx = __riscv_vfirst_m_b32(active, vl);
            if (idx < 0) {
                break;
            }

            int v = base_scalar[(ptrdiff_t)idx * (ptrdiff_t)stride];
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }

            ++used;
            if (g == 1) {
                break;
            }

            vbool32_t first = __riscv_vmsof_m_b32(active, vl);
            vbool32_t not_first = __riscv_vmnot_m_b32(first, vl);
            active = __riscv_vmand_mm_b32(active, not_first, vl);
        }

        i += (int)vl;
    }

    *used_count = used;
    return g;
}
