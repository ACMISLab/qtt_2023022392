/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3403
 * Dataset record id: teacher::codenet_813b81c59d170c50_variant_a::grounded_direct_v1
 * sample_id: codenet_813b81c59d170c50_variant_a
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
int stride_masked_accumulate(const int *src, int n, int stride, int threshold, unsigned char *mask) {
    if (src == 0 || mask == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    int bound = 1;
    while (bound <= n / bound) {
        ++bound;
    }

    for (int i = 2; i < bound; ++i) {
        if (mask[i]) {
            continue;
        }

        int anchor = src[i];
        if (anchor < 0) anchor = -anchor;

        for (int j = i + i; j < n; j += i) {
            int v = src[j];
            if (v < 0) v = -v;
            if (v > anchor + threshold) {
                mask[j] = 1;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        int x = src[i];
        if (mask[i] == 0) {
            total += x;
            if (x < 0 && -x > threshold) {
                mask[i] = 2;
            }
        } else if (x > threshold) {
            total -= x / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_masked_accumulate(const int *src, int n, int stride, int threshold, unsigned char *mask)
{
    if (src == 0 || mask == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(mask + i, vzero, vl);
        i += (int)vl;
    }

    int bound = 1;
    while (bound <= n / bound) {
        ++bound;
    }

    for (int i = 2; i < bound; ++i) {
        if (mask[i]) {
            continue;
        }

        int anchor = src[i];
        if (anchor < 0) anchor = -anchor;
        const int limit = anchor + threshold;
        const ptrdiff_t src_byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        const ptrdiff_t mask_byte_stride = (ptrdiff_t)i;

        for (int j = i + i; j < n; ) {
            const int count = ((n - 1) - j) / i + 1;
            const size_t vl = __riscv_vsetvl_e32m4((size_t)count);

            const vint32m4_t vs = __riscv_vlse32_v_i32m4((const int32_t *)(src + j), src_byte_stride, vl);
            const vbool8_t m_neg = __riscv_vmslt_vx_i32m4_b8(vs, 0, vl);
            const vint32m4_t vabs = __riscv_vmerge_vvm_i32m4(vs, __riscv_vneg_v_i32m4(vs, vl), m_neg, vl);

            const vbool8_t m_gt = __riscv_vmsgt_vx_i32m4_b8(vabs, limit, vl);
            const vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vsse8_v_u8m1_m(m_gt, (uint8_t *)(mask + j), mask_byte_stride, ones, vl);

            j += (int)vl * i;
        }
    }

    const size_t count = (size_t)(((n - 1) / stride) + 1);
    const ptrdiff_t src_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t mask_byte_stride = (ptrdiff_t)stride;

    const size_t vlmax = __riscv_vsetvl_e32m4(count);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t idx = 0;
    while (idx < count) {
        const size_t vl = __riscv_vsetvl_e32m4(count - idx);
        const int32_t *sbase = (const int32_t *)(src + (ptrdiff_t)idx * (ptrdiff_t)stride);
        uint8_t *mbase = (uint8_t *)(mask + (ptrdiff_t)idx * (ptrdiff_t)stride);

        const vint32m4_t vx = __riscv_vlse32_v_i32m4(sbase, src_byte_stride, vl);
        const vuint8m1_t vm = __riscv_vlse8_v_u8m1(mbase, mask_byte_stride, vl);

        const vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(vm, 0, vl);
        const vbool8_t m_nonzero = __riscv_vmnot_m_b8(m_zero, vl);

        vacc = __riscv_vadd_vv_i32m4_m(m_zero, vacc, vx, vl);

        const vbool8_t m_neg = __riscv_vmslt_vx_i32m4_b8(vx, 0, vl);
        const vint32m4_t vneg = __riscv_vneg_v_i32m4(vx, vl);
        const vbool8_t m_abs_gt = __riscv_vmsgt_vx_i32m4_b8(vneg, threshold, vl);
        vbool8_t m_update = __riscv_vmand_mm_b8(m_zero, m_neg, vl);
        m_update = __riscv_vmand_mm_b8(m_update, m_abs_gt, vl);

        const vint32m4_t vshr = __riscv_vsra_vx_i32m4(vx, 1, vl);
        const vint32m4_t vodd = __riscv_vand_vx_i32m4(vx, 1, vl);
        const vint32m4_t vadj =
            __riscv_vmerge_vvm_i32m4(__riscv_vmv_v_x_i32m4(0, vl), vodd, m_neg, vl);
        const vint32m4_t vdiv2 = __riscv_vadd_vv_i32m4(vshr, vadj, vl);

        const vbool8_t m_gt = __riscv_vmsgt_vx_i32m4_b8(vx, threshold, vl);
        const vbool8_t m_sub = __riscv_vmand_mm_b8(m_nonzero, m_gt, vl);
        vacc = __riscv_vsub_vv_i32m4_m(m_sub, vacc, vdiv2, vl);

        const vuint8m1_t twos = __riscv_vmv_v_x_u8m1(2, vl);
        __riscv_vsse8_v_u8m1_m(m_update, mbase, mask_byte_stride, twos, vl);

        idx += vl;
    }

    const vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
