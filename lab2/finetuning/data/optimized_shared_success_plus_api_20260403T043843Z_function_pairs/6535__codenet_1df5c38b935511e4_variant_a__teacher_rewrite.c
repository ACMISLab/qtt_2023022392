/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6535
 * Dataset record id: teacher::codenet_1df5c38b935511e4_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1df5c38b935511e4_variant_a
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
int gcd_reduce_stride(const int *arr, int n, int stride) {
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    int idx = 0;
    int a = *(arr + idx);
    if (a < 0) {
        a = -a;
    }
    idx += stride;
    while (idx < n) {
        int b = *(arr + idx);
        if (b < 0) {
            b = -b;
        }
        while (b != 0) {
            int c = a % b;
            a = b;
            b = c;
        }
        idx += stride;
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int vlmax_i = (int)vlmax;
    vint32m1_t vg = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + vlmax_i <= count; i += vlmax_i) {
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)i * stride), byte_stride, vlmax);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vlmax);

        vint32m1_t va = vg;
        vint32m1_t vb = vabs;
        for (;;) {
            vbool32_t mb_nz = __riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax);
            if (__riscv_vcpop_m_b32(mb_nz, vlmax) == 0) {
                break;
            }

            vbool32_t mb_z = __riscv_vmseq_vx_i32m1_b32(vb, 0, vlmax);
            vint32m1_t vb_safe = __riscv_vmerge_vxm_i32m1(vb, 1, mb_z, vlmax);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1(va, vb_safe, vlmax);
            va = __riscv_vmerge_vvm_i32m1(va, vb, mb_nz, vlmax);
            vb = __riscv_vmerge_vvm_i32m1(vb, vrem, mb_nz, vlmax);
        }
        vg = va;
    }

    size_t vl_red = vlmax;
    vint32m1_t vred = vg;
    while (vl_red > 1) {
        size_t half = (vl_red + 1) >> 1;
        vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vred, (long)half, vl_red);

        vint32m1_t va = vred;
        vint32m1_t vb = vshift;
        for (;;) {
            vbool32_t mb_nz = __riscv_vmsne_vx_i32m1_b32(vb, 0, half);
            if (__riscv_vcpop_m_b32(mb_nz, half) == 0) {
                break;
            }

            vbool32_t mb_z = __riscv_vmseq_vx_i32m1_b32(vb, 0, half);
            vint32m1_t vb_safe = __riscv_vmerge_vxm_i32m1(vb, 1, mb_z, half);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1(va, vb_safe, half);
            va = __riscv_vmerge_vvm_i32m1(va, vb, mb_nz, half);
            vb = __riscv_vmerge_vvm_i32m1(vb, vrem, mb_nz, half);
        }

        vred = va;
        vl_red = half;
    }

    int g = __riscv_vmv_x_s_i32m1_i32(vred);

    for (int k = i; k < count; ++k) {
        int b = arr[(ptrdiff_t)k * stride];
        if (b < 0) {
            b = -b;
        }
        while (b != 0) {
            int c = g % b;
            g = b;
            b = c;
        }
    }

    return g;
}
