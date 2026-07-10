/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4101
 * Dataset record id: teacher::codenet_9d98fd2ca9a872cd_variant_a::grounded_direct_v1
 * sample_id: codenet_9d98fd2ca9a872cd_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_gcd_reduce(const int *data, int length, int stride, int cutoff)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int acc = 0;

    while (i < length) {
        int v = *(data + i * stride);

        if (v < 0) {
            if (v == (-2147483647 - 1)) {
                v = 2147483647;
            } else {
                v = -v;
            }
        }

        if ((i & 1) == 0) {
            if (v > cutoff) {
                v -= cutoff;
            }
        } else {
            if (v < cutoff) {
                v += cutoff - v;
            }
        }

        if (v != 0) {
            if (acc == 0) {
                acc = v;
            } else {
                int m = acc;
                int n = v;
                int r = m % n;

                while (r != 0) {
                    m = n;
                    n = r;
                    r = m % n;
                }

                acc = n;
            }
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_reduce(const int *data, int length, int stride, int cutoff)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t x = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(x, 0, vl);
        vint32m1_t xneg = __riscv_vneg_v_i32m1(x, vl);
        vint32m1_t v = __riscv_vmerge_vvm_i32m1(x, xneg, neg, vl);
        vbool32_t is_min = __riscv_vmseq_vx_i32m1_b32(x, (-2147483647 - 1), vl);
        v = __riscv_vmerge_vxm_i32m1(v, 2147483647, is_min, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t parity = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t even = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);
        vbool32_t odd = __riscv_vmnot_m_b32(even, vl);

        vint32m1_t diff = __riscv_vsub_vx_i32m1(v, cutoff, vl);
        vbool32_t diff_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vbool32_t diff_zero = __riscv_vmseq_vx_i32m1_b32(diff, 0, vl);
        vbool32_t diff_nonneg = __riscv_vmnot_m_b32(diff_neg, vl);
        vbool32_t diff_nonzero = __riscv_vmnot_m_b32(diff_zero, vl);
        vbool32_t gt = __riscv_vmand_mm_b32(diff_nonneg, diff_nonzero, vl);
        vbool32_t even_gt = __riscv_vmand_mm_b32(even, gt, vl);
        v = __riscv_vmerge_vvm_i32m1(v, diff, even_gt, vl);

        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, cutoff, vl);
        vbool32_t odd_lt = __riscv_vmand_mm_b32(odd, lt, vl);
        v = __riscv_vmerge_vxm_i32m1(v, cutoff, odd_lt, vl);

        vint32m1_t a = vacc;
        vint32m1_t b = v;
        for (;;) {
            vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            if (__riscv_vcpop_m_b32(bnz, vl) == 0) {
                break;
            }

            vbool32_t bz = __riscv_vmnot_m_b32(bnz, vl);
            vint32m1_t b_safe = __riscv_vmerge_vxm_i32m1(b, 1, bz, vl);
            vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vl);

            a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vl);
            b = __riscv_vmerge_vvm_i32m1(b, r, bnz, vl);
        }

        vacc = a;
        i += (int)vl;
    }

    size_t vl = vlmax;
    while (vl > 1) {
        (void)__riscv_vsetvl_e32m1(vl);
        size_t half = (vl + 1u) >> 1;
        vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(vacc, half, vl);

        size_t vlh = __riscv_vsetvl_e32m1(half);
        vint32m1_t a = vacc;
        vint32m1_t b = shifted;
        for (;;) {
            vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vlh);
            if (__riscv_vcpop_m_b32(bnz, vlh) == 0) {
                break;
            }

            vbool32_t bz = __riscv_vmnot_m_b32(bnz, vlh);
            vint32m1_t b_safe = __riscv_vmerge_vxm_i32m1(b, 1, bz, vlh);
            vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vlh);

            a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vlh);
            b = __riscv_vmerge_vvm_i32m1(b, r, bnz, vlh);
        }

        vacc = a;
        vl = half;
    }

    (void)__riscv_vsetvl_e32m1(1);
    return __riscv_vmv_x_s_i32m1_i32(vacc);
}
