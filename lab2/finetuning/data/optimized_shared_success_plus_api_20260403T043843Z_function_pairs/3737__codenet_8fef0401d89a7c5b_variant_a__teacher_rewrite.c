/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3737
 * Dataset record id: teacher::codenet_8fef0401d89a7c5b_variant_a::grounded_direct_v1
 * sample_id: codenet_8fef0401d89a7c5b_variant_a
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
int gcd_reduce_strided_conditional(const int *arr, int n, int stride, int threshold) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = 0;

    while (i < n) {
        int v = *(arr + i * stride);
        if (v < 0) {
            v = -v;
        }

        if (v >= threshold && v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
                if (g == 1) {
                    return 1;
                }
            }
        }

        i++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_strided_conditional(const int *arr, int n, int stride, int threshold)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t v_neg = __riscv_vneg_v_i32m1(v, vl);
        vint32m1_t v_abs = __riscv_vmerge_vvm_i32m1(v, v_neg, m_neg, vl);

        vbool32_t m_thr = __riscv_vmsge_vx_i32m1_b32(v_abs, threshold, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v_abs, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_thr, m_nz, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        for (;;) {
            long lane = __riscv_vfirst_m_b32(m, vl);
            if (lane < 0) {
                break;
            }

            vint32m1_t v_lane = __riscv_vslidedown_vx_i32m1(v_abs, (size_t)lane, vl);
            int v_scalar = __riscv_vmv_x_s_i32m1_i32(v_lane);

            if (g == 0) {
                g = v_scalar;
            } else {
                int a = g;
                int b = v_scalar;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
                if (g == 1) {
                    return 1;
                }
            }

            vbool32_t m_one = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)lane, vl);
            m = __riscv_vmxor_mm_b32(m, m_one, vl);
        }

        i += (int)vl;
    }

    return g;
}
