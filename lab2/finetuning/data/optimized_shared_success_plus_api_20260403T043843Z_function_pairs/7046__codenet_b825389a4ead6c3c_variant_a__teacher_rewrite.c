/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7046
 * Dataset record id: teacher::codenet_b825389a4ead6c3c_variant_a::grounded_direct_v1
 * sample_id: codenet_b825389a4ead6c3c_variant_a
 * split: val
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
int analyze_digit_pairs_stride(const int *x, const int *y, int n, int stride, int *reduction) {
    int total = 0;
    int all_single_digit = 1;

    if (stride <= 0 || n <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int a = x[i];
        int b = y[i];

        if (a <= -10 || a >= 10 || b <= -10 || b >= 10) {
            all_single_digit = 0;
            total += a + b;
        } else {
            total += a - b;
        }
    }

    if (reduction) {
        *reduction = total;
    }
    return all_single_digit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_digit_pairs_stride(const int *x, const int *y, int n, int stride, int *reduction)
{
    if (stride <= 0 || n <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vbool32_t any_outside = __riscv_vmsne_vx_i32m1_b32(vzero, 0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *px = x + (ptrdiff_t)k * (ptrdiff_t)stride;
        const int *py = y + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)px, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1((const int32_t *)py, byte_stride, vl);

        vbool32_t ax_lt_m9 = __riscv_vmslt_vx_i32m1_b32(vx, -9, vl);
        vbool32_t ay_lt_m9 = __riscv_vmslt_vx_i32m1_b32(vy, -9, vl);

        vbool32_t ax_lt_10 = __riscv_vmslt_vx_i32m1_b32(vx, 10, vl);
        vbool32_t ay_lt_10 = __riscv_vmslt_vx_i32m1_b32(vy, 10, vl);
        vbool32_t ax_ge_10 = __riscv_vmnot_m_b32(ax_lt_10, vl);
        vbool32_t ay_ge_10 = __riscv_vmnot_m_b32(ay_lt_10, vl);

        vbool32_t outside = __riscv_vmor_mm_b32(ax_lt_m9, ax_ge_10, vl);
        outside = __riscv_vmor_mm_b32(outside, ay_lt_m9, vl);
        outside = __riscv_vmor_mm_b32(outside, ay_ge_10, vl);

        vint32m1_t sum_sub = __riscv_vsub_vv_i32m1(vx, vy, vl);
        vint32m1_t sum_add = __riscv_vadd_vv_i32m1(vx, vy, vl);
        vint32m1_t sum = __riscv_vmerge_vvm_i32m1(sum_sub, sum_add, outside, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, sum, vl);
        any_outside = __riscv_vmor_mm_b32(any_outside, outside, vl);

        k += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(red);
    int all_single_digit = (__riscv_vcpop_m_b32(any_outside, vlmax) == 0);

    if (reduction) {
        *reduction = total;
    }
    return all_single_digit;
}
