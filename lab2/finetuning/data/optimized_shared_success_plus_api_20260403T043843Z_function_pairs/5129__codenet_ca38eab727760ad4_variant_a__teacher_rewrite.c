/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5129
 * Dataset record id: teacher::codenet_ca38eab727760ad4_variant_a::grounded_direct_v1
 * sample_id: codenet_ca38eab727760ad4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_digit_weighted_update(const int *input, int *output, int length, int stride, int pivot)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int acc = 0;
    while (i < length) {
        int x = *(input + i);
        unsigned int v = (x < 0) ? (unsigned int)(-(long long)x) : (unsigned int)x;
        int digits = 1;

        while (v >= 10u) {
            v /= 10u;
            digits++;
        }

        int y;
        if (digits > pivot) {
            y = x - digits;
            acc += y;
        } else {
            y = x + digits;
            acc += digits;
        }

        *(output + i) = y;
        i += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_digit_weighted_update(const int *input, int *output, int length, int stride, int pivot)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t remaining = (size_t)count;
    size_t vlmax = __riscv_vsetvl_e32m1(remaining);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int base = 0;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        const int *in_ptr = input + (ptrdiff_t)base * (ptrdiff_t)stride;
        int *out_ptr = output + (ptrdiff_t)base * (ptrdiff_t)stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(in_ptr, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        vuint32m1_t vneg_u = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
        vuint32m1_t u = __riscv_vmerge_vvm_u32m1(vu, vneg_u, m_neg, vl);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl), digits, 1, vl);

        vbool32_t m_gt_pivot = __riscv_vmsgt_vx_i32m1_b32(digits, pivot, vl);

        vint32m1_t vadd = __riscv_vadd_vv_i32m1(vx, digits, vl);
        vint32m1_t vsub = __riscv_vsub_vv_i32m1(vx, digits, vl);
        vint32m1_t vy = __riscv_vmerge_vvm_i32m1(vadd, vsub, m_gt_pivot, vl);

        __riscv_vsse32_v_i32m1(out_ptr, byte_stride, vy, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(digits, vy, m_gt_pivot, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        base += (int)vl;
        remaining -= vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
