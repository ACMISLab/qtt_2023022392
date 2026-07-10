/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2133
 * Dataset record id: teacher::codenet_4d56c03460a51e4e_variant_a::grounded_direct_v1
 * sample_id: codenet_4d56c03460a51e4e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int conditional_stride_reduce(const int *a, unsigned long long n, unsigned int stride)
{
    if (a == 0 || n == 0 || stride == 0) {
        return 0;
    }

    int acc = 0;
    for (unsigned long long i = 0; i < n; i += stride) {
        long long v = (long long)a[i];
        if (v < 0) {
            v = -v;
        }

        int div_hits = 0;
        for (unsigned int d = 2; d <= 9; ++d) {
            if (v % (long long)d == 0) {
                div_hits++;
            } else if (i + d < n && a[i + d] < 0) {
                acc -= 1;
            }
        }

        if (div_hits >= 5) {
            acc += a[i];
        } else {
            acc -= 8 - div_hits;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_reduce(const int *a, unsigned long long n, unsigned int stride)
{
    if (a == 0 || n == 0 || stride == 0) {
        return 0;
    }

    unsigned long long total = (n + (unsigned long long)stride - 1ULL) / (unsigned long long)stride;
    unsigned long long iter = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    uint32_t n32 = (n > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)n;

    while (iter < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - iter));
        const int *base = a + iter * (unsigned long long)stride;
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t viter = __riscv_vmv_v_x_u32m1((uint32_t)iter, vl);
        vuint32m1_t idx = __riscv_vmul_vx_u32m1(__riscv_vadd_vv_u32m1(viter, vid, vl), stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vcur, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vcur, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vcur, vneg, m_neg, vl);
        vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vl);
        for (unsigned int d = 2; d <= 9; ++d) {
            vuint32m1_t rem = __riscv_vremu_vx_u32m1(mag, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl);
            vhits = __riscv_vadd_vx_i32m1_m(m_div, vhits, 1, vl);

            vbool32_t m_notdiv = __riscv_vmnot_m_b32(m_div, vl);
            vuint32m1_t idx_d = __riscv_vadd_vx_u32m1(idx, d, vl);
            vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(idx_d, n32, vl);
            vbool32_t m_chk = __riscv_vmand_mm_b32(m_notdiv, m_in, vl);

            vuint32m1_t off = __riscv_vmul_vx_u32m1(idx_d, (uint32_t)sizeof(int), vl);
            vint32m1_t vneigh = __riscv_vluxei32_v_i32m1_m(m_chk, (const int32_t *)a, off, vl);
            vbool32_t m_negn = __riscv_vmslt_vx_i32m1_b32(vneigh, 0, vl);
            vbool32_t m_pen = __riscv_vmand_mm_b32(m_chk, m_negn, vl);
            vacc = __riscv_vadd_vx_i32m1_m(m_pen, vacc, -1, vl);
        }

        vbool32_t m_ge5 = __riscv_vmsge_vx_i32m1_b32(vhits, 5, vl);
        vint32m1_t velse = __riscv_vadd_vx_i32m1(vhits, -8, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(velse, vcur, m_ge5, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        iter += (unsigned long long)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
