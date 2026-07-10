/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0596
 * Dataset record id: teacher::codenet_0234ffb25a1c1e11_variant_a::spill_safe_v1
 * sample_id: codenet_0234ffb25a1c1e11_variant_a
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
int trim_stride_reduce(const unsigned char *number, int length, int start_pos, int end_pos, int stride, int threshold, int *reduction) {
    int i;
    int sum = 0;
    int used = 0;
    unsigned char th;

    if (number == 0 || reduction == 0 || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    if (start_pos >= length) {
        start_pos = length - 1;
    } else if (start_pos < 0) {
        start_pos = 0;
    }

    while (start_pos >= 0 && number[start_pos] == 0) {
        start_pos--;
    }

    if (start_pos < 0) {
        *reduction = 0;
        return 0;
    }

    if (end_pos < 0) {
        end_pos = 0;
    }
    if (end_pos > start_pos) {
        end_pos = start_pos;
    }

    if (threshold < 0) {
        th = 0;
    } else if (threshold > 255) {
        th = 255;
    } else {
        th = (unsigned char)threshold;
    }

    i = start_pos;
    while (i >= end_pos) {
        unsigned char v = *(number + i);
        if (((start_pos - i) % stride) == 0) {
            if (v >= th) {
                sum += (int)v;
            } else {
                sum -= (int)v;
            }
            if (v != 0) {
                used++;
            }
        }
        i--;
    }

    *reduction = sum;
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trim_stride_reduce(const unsigned char *number, int length, int start_pos, int end_pos, int stride, int threshold, int *reduction)
{
    int i;
    int sum = 0;
    int used = 0;
    unsigned char th;

    if (number == 0 || reduction == 0 || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    if (start_pos >= length) {
        start_pos = length - 1;
    } else if (start_pos < 0) {
        start_pos = 0;
    }

    while (start_pos >= 0 && number[start_pos] == 0) {
        start_pos--;
    }

    if (start_pos < 0) {
        *reduction = 0;
        return 0;
    }

    if (end_pos < 0) {
        end_pos = 0;
    }
    if (end_pos > start_pos) {
        end_pos = start_pos;
    }

    if (threshold < 0) {
        th = 0;
    } else if (threshold > 255) {
        th = 255;
    } else {
        th = (unsigned char)threshold;
    }

    i = start_pos;
    if (i >= end_pos) {
        int count = ((i - end_pos) / stride) + 1;
        int remaining = count;
        const unsigned char *p = number + i;
        ptrdiff_t byte_stride = -(ptrdiff_t)stride;
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, 1);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
            vuint8m1_t v8 = __riscv_vlse8_v_u8m1(p, byte_stride, vl);

            vbool8_t m_ge = __riscv_vmsgeu_vx_u8m1_b8(v8, th, vl);
            vuint16m2_t v16u = __riscv_vzext_vf2_u16m2(v8, vl);
            vint16m2_t v16 = __riscv_vreinterpret_v_u16m2_i16m2(v16u);

            vint16m2_t sign = __riscv_vmv_v_x_i16m2(-1, vl);
            sign = __riscv_vadd_vx_i16m2_m(m_ge, sign, 2, vl);
            vint16m2_t contrib = __riscv_vmul_vv_i16m2(sign, v16, vl);

            {
                vint32m1_t red = __riscv_vwredsum_vs_i16m2_i32m1(contrib, vzero32, vl);
                sum += __riscv_vmv_x_s_i32m1_i32(red);
            }

            {
                vbool8_t m_nz = __riscv_vmsne_vx_u8m1_b8(v8, 0, vl);
                used += (int)__riscv_vcpop_m_b8(m_nz, vl);
            }

            p += (ptrdiff_t)vl * byte_stride;
            remaining -= (int)vl;
        }
    }

    *reduction = sum;
    return used;
}
