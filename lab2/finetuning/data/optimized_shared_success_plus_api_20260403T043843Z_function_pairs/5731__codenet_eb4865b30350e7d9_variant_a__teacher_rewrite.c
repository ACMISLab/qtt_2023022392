/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5731
 * Dataset record id: teacher::codenet_eb4865b30350e7d9_variant_a::grounded_direct_v1
 * sample_id: codenet_eb4865b30350e7d9_variant_a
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
int reverse_digits_stride_reduce(const char *buffer, int length, int stride, int *out_digits, long *reduced_score)
{
    if (buffer == 0 || out_digits == 0 || reduced_score == 0 || length < 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < length; ++i) {
        unsigned char ch = (unsigned char)buffer[i];
        if (ch < '0' || ch > '9') {
            return -2;
        }
        *(out_digits + (length - 1 - i)) = (int)(ch - '0');
    }

    long acc = 0;
    int running_cap = 0;
    for (int i = 0; i < length; i += stride) {
        int v = out_digits[i];
        if (v >= running_cap) {
            acc += (long)v * (i + 1);
            running_cap = v;
        } else {
            int adjusted = running_cap - v;
            out_digits[i] = adjusted;
            acc -= adjusted;
        }
    }

    *reduced_score = acc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_digits_stride_reduce(const char *buffer, int length, int stride, int *out_digits,
                                 long *reduced_score)
{
    if (buffer == 0 || out_digits == 0 || reduced_score == 0 || length < 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    while (i < length) {
        __SIZE_TYPE__ vl = __riscv_vsetvl_e32m4((__SIZE_TYPE__)(length - i));

        vuint8m1_t vch =
            __riscv_vle8_v_u8m1((const unsigned char *)(buffer + i), (__SIZE_TYPE__)vl);
        vbool8_t m_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vch, (unsigned char)'0', vl);
        vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(vch, (unsigned char)'9', vl);
        vbool8_t m_ok = __riscv_vmand_mm_b8(m_ge0, m_le9, vl);

        __SIZE_TYPE__ ok_cnt = __riscv_vcpop_m_b8(m_ok, vl);
        if (ok_cnt != vl) {
            vbool8_t m_bad = __riscv_vmnot_m_b8(m_ok, vl);
            long first_bad = __riscv_vfirst_m_b8(m_bad, vl);
            for (long j = 0; j < first_bad; ++j) {
                unsigned char ch = (unsigned char)buffer[i + (int)j];
                out_digits[length - 1 - (i + (int)j)] = (int)(ch - (unsigned char)'0');
            }
            return -2;
        }

        vint8m1_t vchs = __riscv_vle8_v_i8m1((const signed char *)(buffer + i), vl);
        vint16m2_t vdig16 = __riscv_vwsub_vx_i16m2(vchs, (signed char)'0', vl);
        vint32m4_t vdig32 = __riscv_vwadd_vx_i32m4(vdig16, 0, vl);

        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
        int32_t *dst = (int32_t *)out_digits + (ptrdiff_t)(length - 1 - i);
        __riscv_vsse32_v_i32m4(dst, neg_stride, vdig32, vl);

        i += (int)vl;
    }

    long acc = 0;
    int running_cap = 0;
    for (int idx = 0; idx < length; idx += stride) {
        int v = out_digits[idx];
        if (v >= running_cap) {
            acc += (long)v * (long)(idx + 1);
            running_cap = v;
        } else {
            int adjusted = running_cap - v;
            out_digits[idx] = adjusted;
            acc -= (long)adjusted;
        }
    }

    *reduced_score = acc;
    return 0;
}
