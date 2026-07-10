/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4130
 * Dataset record id: teacher::codenet_9e74ac0ca6b35d64_variant_a::grounded_direct_v1
 * sample_id: codenet_9e74ac0ca6b35d64_variant_a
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
int update_strided_digits(unsigned int *digits, int count, int stride,
                          unsigned int factor, unsigned int base,
                          unsigned int cap, unsigned long long bias,
                          unsigned long long *sum_out)
{
    if (digits == 0 || count <= 0 || stride <= 0 || base < 2u) {
        if (sum_out != 0) {
            *sum_out = 0u;
        }
        return 0;
    }

    unsigned long long carry = bias;
    unsigned long long sum = 0u;
    int clipped = 0;

    for (int i = count - 1; i >= 0; --i) {
        int idx = i * stride;
        unsigned int *cell = digits + idx;
        unsigned long long temp = (unsigned long long)(*cell) * factor + carry;
        unsigned int value = (unsigned int)(temp % base);
        carry = temp / base;

        if (value > cap) {
            value = cap;
            clipped++;
        } else if ((value & 1u) == 0u && value < cap && i > 0) {
            value += 1u;
        }

        *cell = value;
        sum += value;
    }

    if (carry > 0u) {
        unsigned int old0 = digits[0];
        unsigned long long temp = (unsigned long long)old0 + carry;
        unsigned int merged = (unsigned int)(temp % base);

        if (merged > cap) {
            merged = cap;
            clipped++;
        }

        digits[0] = merged;
        sum -= old0;
        sum += merged;
    }

    if (sum_out != 0) {
        *sum_out = sum;
    }
    return clipped;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_digits(unsigned int *digits, int count, int stride, unsigned int factor, unsigned int base, unsigned int cap, unsigned long long bias, unsigned long long *sum_out)
{
    if (digits == 0 || count <= 0 || stride <= 0 || base < 2u) {
        if (sum_out != 0) {
            *sum_out = 0u;
        }
        return 0;
    }

    unsigned long long carry = bias;
    int clipped = 0;

    for (int i = count - 1; i >= 0; --i) {
        unsigned int *cell = digits + (ptrdiff_t)i * (ptrdiff_t)stride;
        unsigned long long temp = (unsigned long long)(*cell) * (unsigned long long)factor + carry;
        unsigned int value = (unsigned int)(temp % (unsigned long long)base);
        carry = temp / (unsigned long long)base;

        if (value > cap) {
            value = cap;
            clipped++;
        } else if ((value & 1u) == 0u && value < cap && i > 0) {
            value += 1u;
        }

        *cell = value;
    }

    if (carry > 0u) {
        unsigned int old0 = digits[0];
        unsigned long long temp = (unsigned long long)old0 + carry;
        unsigned int merged = (unsigned int)(temp % (unsigned long long)base);

        if (merged > cap) {
            merged = cap;
            clipped++;
        }

        digits[0] = merged;
    }

    if (sum_out != 0) {
        unsigned long long sum = 0u;

        if (stride == 1) {
            for (int i = 0; i < count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(digits + i), vl);
                vuint64m2_t v64 = __riscv_vwaddu_vx_u64m2(v, 0u, vl);
                vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0u, vl);
                vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(v64, vinit, vl);
                sum += (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred);
                i += (int)vl;
            }
        } else {
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);
            for (int i = 0; i < count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                const uint32_t *base_ptr = (const uint32_t *)(digits + (ptrdiff_t)i * (ptrdiff_t)stride);
                vuint32m1_t v = __riscv_vlse32_v_u32m1(base_ptr, byte_stride, vl);
                vuint64m2_t v64 = __riscv_vwaddu_vx_u64m2(v, 0u, vl);
                vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0u, vl);
                vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(v64, vinit, vl);
                sum += (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred);
                i += (int)vl;
            }
        }

        *sum_out = sum;
    }
    return clipped;
}
