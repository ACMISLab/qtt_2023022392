/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3142
 * Dataset record id: teacher::codenet_770b9e7b2319cf06_variant_a::grounded_direct_v1
 * sample_id: codenet_770b9e7b2319cf06_variant_a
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
int reduce_stride_gcd_if_ge(const int *arr, int n, int stride, int cutoff) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int acc = 0;
    int has_acc = 0;

    while (idx < n) {
        int cur = *(arr + idx);
        if (cur < 0) {
            cur = -cur;
        }

        if (cur >= cutoff) {
            if (!has_acc) {
                acc = cur;
                has_acc = 1;
            } else {
                int a = acc;
                int b = cur;
                while (b > 0) {
                    int rem = a % b;
                    a = b;
                    b = rem;
                }
                acc = a;
            }
        }

        idx += stride;
    }

    return has_acc ? acc : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_gcd_if_ge(const int *arr, int n, int stride, int cutoff)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int processed = 0; processed < count; processed += (int)vlmax) {
        int remaining = count - processed;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remaining, vlmax);

        const int *base = arr + (ptrdiff_t)processed * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_valid, (const int32_t *)base, byte_stride, vlmax);

        vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v, 31, vlmax);
        vint32m1_t v_abs =
            __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, v_sign, vlmax), v_sign, vlmax);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v_abs, cutoff, vlmax);
        vbool32_t m_use = __riscv_vmand_mm_b32(m_valid, m_ge, vlmax);
        vint32m1_t v_b = __riscv_vmerge_vvm_i32m1(v_zero, v_abs, m_use, vlmax);

        vint32m1_t a = v_acc;
        vint32m1_t b = v_b;
        while (1) {
            vbool32_t b_ne0 = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
            if (__riscv_vfirst_m_b32(b_ne0, vlmax) < 0) {
                break;
            }

            vint32m1_t r = __riscv_vrem_vv_i32m1_m(b_ne0, a, b, vlmax);
            a = __riscv_vmerge_vvm_i32m1(a, b, b_ne0, vlmax);
            b = __riscv_vmerge_vvm_i32m1(b, r, b_ne0, vlmax);
        }
        v_acc = a;
    }

    int32_t lane_gcd[vlmax];
    __riscv_vse32_v_i32m1(lane_gcd, v_acc, vlmax);

    int acc = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        int cur = (int)lane_gcd[i];
        if (cur < 0) {
            cur = -cur;
        }

        int a = acc;
        int b = cur;
        while (b > 0) {
            int rem = a % b;
            a = b;
            b = rem;
        }
        acc = a;
    }

    return acc;
}
