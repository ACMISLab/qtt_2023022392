/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1440
 * Dataset record id: teacher::codenet_341ce946192a6b5f_variant_a::grounded_direct_v1
 * sample_id: codenet_341ce946192a6b5f_variant_a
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
int build_strided_row(int rowIndex, const int *src, int srcLen, int stride, int *out, int *outSize) {
    if (rowIndex < 0 || src == 0 || out == 0 || outSize == 0 || srcLen <= 0 || stride <= 0) {
        return -1;
    }

    int n = rowIndex + 1;
    *outSize = n;

    int running = 0;
    for (int i = 0; i < n; ++i) {
        int base = src[(i * stride) % srcLen];
        if (i == 0) {
            out[i] = 1 + (base & 3);
        } else if ((base & 1) == 0) {
            out[i] = out[i - 1] + base;
        } else {
            out[i] = out[i - 1] + base - i;
        }
        running += out[i];
    }

    for (int i = 1; i < n; i += 2) {
        running -= out[i] / 2;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_row(int rowIndex, const int *src, int srcLen, int stride, int *out, int *outSize)
{
    if (rowIndex < 0 || src == 0 || out == 0 || outSize == 0 || srcLen <= 0 || stride <= 0) {
        return -1;
    }

    int n = rowIndex + 1;
    *outSize = n;

    int running = 0;
    int prev_out = 0;

    const int step = stride % srcLen;
    int idx = 0;
    for (int i = 0; i < n; ++i) {
        const int base = src[idx];
        int outv;
        if (i == 0) {
            outv = 1 + (base & 3);
        } else if ((base & 1) == 0) {
            outv = prev_out + base;
        } else {
            outv = prev_out + base - i;
        }

        out[i] = outv;
        prev_out = outv;
        running += outv;

        idx += step;
        if (idx >= srcLen) idx -= srcLen;
    }

    const int oddCount = n / 2;
    if (oddCount > 0) {
        const ptrdiff_t byte_stride_out = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)oddCount);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        int k = 0;
        while (k < oddCount) {
            const int rem = oddCount - k;
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            const int32_t *base = (const int32_t *)(out + 1 + 2 * k);
            const vint32m1_t vodd = __riscv_vlse32_v_i32m1_m(m, base, byte_stride_out, vlmax);

            const vint32m1_t vshift = __riscv_vsra_vx_i32m1(vodd, 1, vlmax);
            const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vodd, 1, vlmax);
            const vbool32_t m_lsb = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vlmax);
            const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vodd, 0, vlmax);
            const vbool32_t m_corr = __riscv_vmand_mm_b32(m_lsb, m_neg, vlmax);
            const vint32m1_t vhalf = __riscv_vadd_vx_i32m1_m(m_corr, vshift, 1, vlmax);

            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vhalf, vlmax);
            k += (int)vlmax;
        }

        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        const int sub = __riscv_vmv_x_s_i32m1_i32(vsum);
        running -= sub;
    }

    return running;
}
