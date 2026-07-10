/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1858
 * Dataset record id: teacher::codenet_426d513a58f7f4b3_variant_a::grounded_direct_v1
 * sample_id: codenet_426d513a58f7f4b3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
unsigned int sum_digit_counts_stride(const unsigned int *arr, unsigned int length, unsigned int stride){
    unsigned int i = 0;
    unsigned int total = 0;
    if (stride == 0) {
        return 0;
    }
    while (i < length) {
        unsigned int n = *(arr + i);
        unsigned int digit = 1;
        if (n > 0) {
            digit = 0;
            while (n > 0) {
                n /= 10;
                ++digit;
            }
        }
        total += digit;
        i += stride;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int sum_digit_counts_stride(const unsigned int *arr, unsigned int length, unsigned int stride)
{
    if (stride == 0) {
        return 0;
    }
    if (length == 0) {
        return 0;
    }

    size_t count = ((size_t)(length - 1) / (size_t)stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    size_t idx = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1(count);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - idx);
        const unsigned int *base = arr + idx * (size_t)stride;
        vuint32m1_t v = __riscv_vlse32_v_u32m1((const uint32_t *)base, byte_stride, vl);

        vuint32m1_t digits = __riscv_vmv_v_x_u32m1(1u, vl);
        vbool32_t m;

        m = __riscv_vmsgeu_vx_u32m1_b32(v, 10u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 100u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 1000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 10000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 100000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 1000000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 10000000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 100000000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(v, 1000000000u, vl);
        digits = __riscv_vadd_vx_u32m1_m(m, digits, 1u, vl);

        vacc = __riscv_vadd_vv_u32m1_tu(vacc, vacc, digits, vl);
        idx += vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t out[1];
    __riscv_vse32_v_u32m1(out, vred, 1);
    return (unsigned int)out[0];
}
