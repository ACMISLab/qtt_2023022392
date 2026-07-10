/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6503
 * Dataset record id: teacher::codenet_1a03b246c448ba4b_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1a03b246c448ba4b_variant_a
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
int stride_pair_meet_reduce(const int *src, int *dst, int n, int stride, int max_iter) {
    if (src == 0 || dst == 0 || n <= 1 || stride <= 0 || max_iter <= 0) {
        return 0;
    }

    int checksum = 0;
    int i = 0;
    while (i + stride < n) {
        const int *p = src + i;
        int a_base = p[0];
        int b_base = p[stride];

        if (a_base <= 0 || b_base <= 0) {
            dst[i] = 0;
            i += stride;
            continue;
        }

        int a = a_base;
        int b = b_base;
        int step = 0;
        while (a != b && step < max_iter) {
            if (a < b) {
                a += a_base;
            } else {
                b += b_base;
            }
            step++;
        }

        dst[i] = (a == b) ? a : (a > b ? (a - b) : (b - a));
        checksum += dst[i];
        i += stride;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_pair_meet_reduce(const int *src, int *dst, int n, int stride, int max_iter)
{
    if (src == 0 || dst == 0 || n <= 1 || stride <= 0 || max_iter <= 0) {
        return 0;
    }

    int count = (n - 1) / stride;
    if (count <= 0) {
        return 0;
    }
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        const int *a_ptr = src + (ptrdiff_t)j * (ptrdiff_t)stride;
        const int *b_ptr = a_ptr + stride;

        vint32m1_t va_base = __riscv_vlse32_v_i32m1((const int32_t *)a_ptr, byte_stride, vl);
        vint32m1_t vb_base = __riscv_vlse32_v_i32m1((const int32_t *)b_ptr, byte_stride, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(va_base, 0, vl);
        m_pos = __riscv_vmand_mm_b32(m_pos, __riscv_vmsgt_vx_i32m1_b32(vb_base, 0, vl), vl);

        vint32m1_t va = va_base;
        vint32m1_t vb = vb_base;

        for (int step = 0; step < max_iter; ++step) {
            vbool32_t m_ne = __riscv_vmsne_vv_i32m1_b32(va, vb, vl);
            vbool32_t m_act = __riscv_vmand_mm_b32(m_pos, m_ne, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(va, vb, vl);
            m_lt = __riscv_vmand_mm_b32(m_act, m_lt, vl);
            vbool32_t m_gt = __riscv_vmslt_vv_i32m1_b32(vb, va, vl);
            m_gt = __riscv_vmand_mm_b32(m_act, m_gt, vl);

            vint32m1_t va_add = __riscv_vadd_vv_i32m1(va, va_base, vl);
            vint32m1_t vb_add = __riscv_vadd_vv_i32m1(vb, vb_base, vl);

            va = __riscv_vmerge_vvm_i32m1(va, va_add, m_lt, vl);
            vb = __riscv_vmerge_vvm_i32m1(vb, vb_add, m_gt, vl);
        }

        vbool32_t m_met = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
        m_met = __riscv_vmand_mm_b32(m_pos, m_met, vl);

        vbool32_t m_va_gt = __riscv_vmslt_vv_i32m1_b32(vb, va, vl);

        vint32m1_t diff_ab = __riscv_vsub_vv_i32m1(va, vb, vl);
        vint32m1_t diff_ba = __riscv_vsub_vv_i32m1(vb, va, vl);
        vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff_ba, diff_ab, m_va_gt, vl);

        vint32m1_t res_pos = __riscv_vmerge_vvm_i32m1(absdiff, va, m_met, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t res = __riscv_vmerge_vvm_i32m1(vzero, res_pos, m_pos, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(dst + (ptrdiff_t)j * (ptrdiff_t)stride), byte_stride, res, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, res, vl);
        j += (int)vl;
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, v0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
