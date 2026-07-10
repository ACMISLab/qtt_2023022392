/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6266
 * Dataset record id: teacher::codenet_d5fdd8bcca7b945e_variant_a::whitelist_strict_v1
 * sample_id: codenet_d5fdd8bcca7b945e_variant_a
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
int strided_digit_reduction(const int *arr, int n, int stride, int gate)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int acc = 0;

    while (idx < n) {
        int x = *(arr + idx);
        long long mag = (long long)x;
        if (mag < 0) {
            mag = -mag;
        }

        int digits = 1;
        while (mag >= 10) {
            mag /= 10;
            digits++;
        }

        if (x >= gate) {
            acc += digits;
        } else {
            acc -= digits;
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_digit_reduction(const int *arr, int n, int stride, int gate)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t total = (size_t)((n - 1) / stride) + 1u;
    size_t vlmax = __riscv_vsetvl_e32m1(total);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t remaining = (size_t)((n - idx + stride - 1) / stride);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vx = __riscv_vlse32_v_i32m1(arr + idx, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        vuint32m1_t uneg = __riscv_vrsub_vx_u32m1(ux, 0u, vl);
        vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(ux, uneg, mneg, vl);

        vuint32m1_t digits = __riscv_vmv_v_x_u32m1(1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), digits, 1u, vl);
        digits = __riscv_vadd_vx_u32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), digits, 1u, vl);

        vint32m1_t dig_i = __riscv_vreinterpret_v_u32m1_i32m1(digits);
        vint32m1_t neg_dig = __riscv_vneg_v_i32m1(dig_i, vl);
        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vx, gate, vl);
        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(neg_dig, dig_i, mge, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);
        idx += (int)vl * stride;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
