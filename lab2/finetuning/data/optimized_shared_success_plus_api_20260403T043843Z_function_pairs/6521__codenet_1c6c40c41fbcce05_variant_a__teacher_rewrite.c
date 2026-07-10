/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6521
 * Dataset record id: teacher::codenet_1c6c40c41fbcce05_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1c6c40c41fbcce05_variant_a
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
int copy_stride_until_marker(const int *src, int *dst, int length, int stride, int marker, int *reduction)
{
    int si = 0;
    int di = 0;
    int acc = 0;

    if (stride <= 0) {
        stride = 1;
    }

    while (si < length && di < length) {
        int v = *(src + si);
        *(dst + di) = v;

        if (v == marker) {
            di++;
            break;
        }

        if ((di & 1) == 0) {
            acc += v;
        } else if (v > marker) {
            acc += v - marker;
            *(dst + di) = v - 1;
        } else {
            acc -= v;
            *(dst + di) = 0;
        }

        di++;
        si += stride;
    }

    if (reduction != 0) {
        *reduction = acc;
    }

    return di;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int copy_stride_until_marker(const int *src, int *dst, int length, int stride, int marker, int *reduction)
{
    int si = 0;
    int di = 0;
    int acc = 0;

    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t src_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (si < length && di < length) {
        int rem_di = length - di;
        int rem_si = (length - si + stride - 1) / stride;
        int count = rem_di < rem_si ? rem_di : rem_si;
        if (count <= 0) {
            break;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + si, src_byte_stride, vl);

        vbool32_t m_mark = __riscv_vmseq_vx_i32m1_b32(vs, marker, vl);
        long first = __riscv_vfirst_m_b32(m_mark, vl);
        size_t proc = (first >= 0) ? (size_t)first : vl;

        if (proc) {
            size_t vproc = __riscv_vsetvl_e32m1(proc);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vproc);
            vuint32m1_t vdi = __riscv_vadd_vx_u32m1(vid, (unsigned)di, vproc);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vdi, 1u, vproc);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vproc);
            vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vproc);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, marker, vproc);

            vint32m1_t v_minus1 = __riscv_vadd_vx_i32m1(vs, -1, vproc);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vproc);
            vint32m1_t voddres = __riscv_vmerge_vvm_i32m1(v_zero, v_minus1, m_gt, vproc);
            vint32m1_t vdst = __riscv_vmerge_vvm_i32m1(vs, voddres, m_odd, vproc);
            __riscv_vse32_v_i32m1(dst + di, vdst, vproc);

            vint32m1_t v_sub_marker = __riscv_vsub_vx_i32m1(vs, marker, vproc);
            vint32m1_t v_neg = __riscv_vneg_v_i32m1(vs, vproc);
            vint32m1_t voddcontrib = __riscv_vmerge_vvm_i32m1(v_neg, v_sub_marker, m_gt, vproc);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vs, voddcontrib, m_odd, vproc);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vproc);

            di += (int)vproc;
            si += (int)vproc * stride;
        }

        if (first >= 0) {
            dst[di] = marker;
            di += 1;
            break;
        }
    }

    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        acc = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    if (reduction != 0) {
        *reduction = acc;
    }

    return di;
}
