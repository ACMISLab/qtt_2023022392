/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2507
 * Dataset record id: teacher::codenet_5aab3b39ea140b45_variant_a::grounded_direct_v1
 * sample_id: codenet_5aab3b39ea140b45_variant_a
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
unsigned long long reduce_strided_digit_score(const unsigned int *input, unsigned int *output, int length, int stride, unsigned int digit_threshold) {
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned long long total = 0ULL;
    int i = 0;
    while (i < length) {
        unsigned int value = *(input + i);
        unsigned int digits = 1U;
        unsigned int t = value;

        while (t / 10U != 0U) {
            t /= 10U;
            ++digits;
        }

        if (digits >= digit_threshold) {
            output[i] = value;
            total += (unsigned long long)digits * (unsigned long long)value;
        } else {
            output[i] = value + digits;
            total += (unsigned long long)output[i];
        }

        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_strided_digit_score(const unsigned int *input, unsigned int *output, int length, int stride, unsigned int digit_threshold)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0ULL;
    }

    int count = (length - 1) / stride + 1;
    long byte_stride = (long)stride * (long)sizeof(unsigned int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vl);

    int processed = 0;
    int limit = count - (int)vl;
    while (processed <= limit) {
        const unsigned int *in_ptr = input + (long)processed * (long)stride;
        unsigned int *out_ptr = output + (long)processed * (long)stride;

        vuint32m1_t vin = __riscv_vlse32_v_u32m1(in_ptr, byte_stride, vl);

        vuint32m1_t vdigits = __riscv_vmv_v_x_u32m1(1, vl);
        vbool32_t m10 = __riscv_vmsgeu_vx_u32m1_b32(vin, 10U, vl);
        vbool32_t m100 = __riscv_vmsgeu_vx_u32m1_b32(vin, 100U, vl);
        vbool32_t m1k = __riscv_vmsgeu_vx_u32m1_b32(vin, 1000U, vl);
        vbool32_t m10k = __riscv_vmsgeu_vx_u32m1_b32(vin, 10000U, vl);
        vbool32_t m100k = __riscv_vmsgeu_vx_u32m1_b32(vin, 100000U, vl);
        vbool32_t m1m = __riscv_vmsgeu_vx_u32m1_b32(vin, 1000000U, vl);
        vbool32_t m10m = __riscv_vmsgeu_vx_u32m1_b32(vin, 10000000U, vl);
        vbool32_t m100m = __riscv_vmsgeu_vx_u32m1_b32(vin, 100000000U, vl);
        vbool32_t m1b = __riscv_vmsgeu_vx_u32m1_b32(vin, 1000000000U, vl);

        vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m10, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m100, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m1k, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m10k, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m100k, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m1m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m10m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m100m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero32, 1U, m1b, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        vbool32_t m_ge = __riscv_vmsgeu_vx_u32m1_b32(vdigits, digit_threshold, vl);
        vuint32m1_t vadd = __riscv_vadd_vv_u32m1(vin, vdigits, vl);
        vuint32m1_t vout = __riscv_vmerge_vvm_u32m1(vadd, vin, m_ge, vl);
        __riscv_vsse32_v_u32m1(out_ptr, byte_stride, vout, vl);

        vuint64m2_t prod = __riscv_vwmulu_vv_u64m2(vdigits, vin, vl);
        vuint64m2_t out64 = __riscv_vwmulu_vx_u64m2(vout, 1U, vl);
        vuint64m2_t contrib = __riscv_vmerge_vvm_u64m2(out64, prod, m_ge, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, contrib, vl);

        processed += (int)vl;
    }

    vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t red = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero64, vl);
    unsigned long long total = __riscv_vmv_x_s_u64m1_u64(red);

    for (; processed < count; ++processed) {
        int idx = processed * stride;
        unsigned int value = input[idx];
        unsigned int digits = 1U;
        unsigned int t = value;
        while (t / 10U != 0U) {
            t /= 10U;
            ++digits;
        }

        if (digits >= digit_threshold) {
            output[idx] = value;
            total += (unsigned long long)digits * (unsigned long long)value;
        } else {
            unsigned int outv = value + digits;
            output[idx] = outv;
            total += (unsigned long long)outv;
        }
    }

    return total;
}
