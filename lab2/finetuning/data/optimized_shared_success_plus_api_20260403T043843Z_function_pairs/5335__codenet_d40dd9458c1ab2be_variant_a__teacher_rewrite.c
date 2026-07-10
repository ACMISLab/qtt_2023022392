/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5335
 * Dataset record id: teacher::codenet_d40dd9458c1ab2be_variant_a::grounded_direct_v1
 * sample_id: codenet_d40dd9458c1ab2be_variant_a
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
int strided_selective_copy_reduce(const int *src, int *dst, int n, int stride, int cutoff)
{
    if (src == 0 || dst == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cutoff < 0) {
        cutoff = -cutoff;
    }

    int write_idx = 0;
    int reduction = 0;

    for (int i = 0; i < n; i += stride) {
        const int *in_ptr = src + i;
        int v = *in_ptr;

        if (v > cutoff) {
            v = cutoff + (v - cutoff) / 2;
        } else if (v < -cutoff) {
            v = -cutoff + (v + cutoff) / 2;
        } else if ((v & 1) != 0) {
            v = v - 1;
        }

        *(dst + write_idx) = v;
        reduction += v;
        write_idx++;
    }

    for (int i = write_idx; i < n; ++i) {
        dst[i] = 0;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_selective_copy_reduce(const int *src, int *dst, int n, int stride, int cutoff)
{
    if (src == 0 || dst == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cutoff < 0) {
        cutoff = -cutoff;
    }

    int low = -cutoff;
    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)count);
    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(count - idx));

        vint32m8_t v = __riscv_vlse32_v_i32m8(
            (const int32_t *)(src + (ptrdiff_t)idx * (ptrdiff_t)stride),
            byte_stride,
            vl
        );

        vint32m8_t odd = __riscv_vand_vx_i32m8(v, 1, vl);
        vint32m8_t vres = __riscv_vsub_vv_i32m8(v, odd, vl);

        vbool4_t m_hi = __riscv_vmsgt_vx_i32m8_b4(v, (int32_t)cutoff, vl);
        vbool4_t m_lo = __riscv_vmslt_vx_i32m8_b4(v, (int32_t)low, vl);

        vint32m8_t diff_hi = __riscv_vsub_vx_i32m8(v, (int32_t)cutoff, vl);
        vint32m8_t half_hi = __riscv_vsra_vx_i32m8(diff_hi, 1, vl);
        vint32m8_t vhi = __riscv_vadd_vx_i32m8(half_hi, (int32_t)cutoff, vl);

        vint32m8_t x = __riscv_vadd_vx_i32m8(v, (int32_t)cutoff, vl);
        vint32m8_t half = __riscv_vsra_vx_i32m8(x, 1, vl);
        vint32m8_t sign = __riscv_vsra_vx_i32m8(x, 31, vl);
        vint32m8_t xodd = __riscv_vand_vx_i32m8(x, 1, vl);
        vint32m8_t corr = __riscv_vand_vv_i32m8(sign, xodd, vl);
        vint32m8_t half_corr = __riscv_vadd_vv_i32m8(half, corr, vl);
        vint32m8_t vlo = __riscv_vadd_vx_i32m8(half_corr, (int32_t)low, vl);

        vres = __riscv_vmerge_vvm_i32m8(vres, vlo, m_lo, vl);
        vres = __riscv_vmerge_vvm_i32m8(vres, vhi, m_hi, vl);

        __riscv_vse32_v_i32m8((int32_t *)(dst + idx), vres, vl);
        vacc = __riscv_vadd_vv_i32m8(vacc, vres, vl);
        idx += (int)vl;
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, v0, vlmax);
    int reduction = __riscv_vmv_x_s_i32m1_i32(vred);

    int tail = count;
    while (tail < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - tail));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(dst + tail), vzero, vl);
        tail += (int)vl;
    }

    return reduction;
}
