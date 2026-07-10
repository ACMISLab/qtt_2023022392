/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2376
 * Dataset record id: teacher::codenet_56426b03beccbc48_variant_a::grounded_direct_v1
 * sample_id: codenet_56426b03beccbc48_variant_a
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
int stride_conditional_reduce(int *arr, int n, int stride, int a, int b) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long base = (long long)a + (long long)b;
    if (base < 0) {
        base = -base;
    }

    int ref_digits = 1;
    while (base >= 10) {
        base /= 10;
        ref_digits++;
    }

    int i = 0;
    int acc = 0;
    while (i < n) {
        int idx = i * stride;
        int v = arr[idx];

        long long t = v;
        if (t < 0) {
            t = -t;
        }

        int digits = 1;
        while (t >= 10) {
            t /= 10;
            digits++;
        }

        if (digits <= ref_digits) {
            arr[idx] = v + ref_digits;
            acc += arr[idx];
        } else {
            arr[idx] = v - digits;
            acc += arr[idx] * ref_digits;
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(int *arr, int n, int stride, int a, int b)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long base = (long long)a + (long long)b;
    if (base < 0) {
        base = -base;
    }

    int ref_digits = 1;
    while (base >= 10) {
        base /= 10;
        ref_digits++;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        int *ap = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(ap, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t ax = __riscv_vxor_vv_i32m1(v, sign, vl);
        vint32m1_t absbits = __riscv_vsub_vv_i32m1(ax, sign, vl);
        vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(absbits);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(10, vl);
        vbool32_t mlt;
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 1000000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 100000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 10000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 1000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 100000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 10000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 1000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 100u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 10u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vdigits, ref_digits, vl);
        vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vdigits, ref_digits, vl);

        vint32m1_t vadd = __riscv_vadd_vx_i32m1(v, ref_digits, vl);
        vint32m1_t vsub = __riscv_vsub_vv_i32m1(v, vdigits, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vadd, vsub, mgt, vl);

        __riscv_vsse32_v_i32m1(ap, byte_stride, vnew, vl);

        vint32m1_t vprod = __riscv_vmul_vx_i32m1(vnew, ref_digits, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vprod, vnew, mle, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
