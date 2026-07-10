/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5791
 * Dataset record id: teacher::codenet_f100336d785986ac_variant_a::grounded_direct_v1
 * sample_id: codenet_f100336d785986ac_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int keta(const int *arr, int n, int stride){
    int total = 0;
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    for (int i = 0; i < n; i += stride) {
        long long x = arr[i];
        int digits = 0;
        if (x < 0) {
            x = -x;
        }
        if (x == 0) {
            digits = 1;
        } else {
            for (; x > 0; x /= 10) {
                digits++;
            }
        }
        if (digits > 3) {
            total += digits;
        } else {
            total += 1;
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int keta(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long tmp = (long long)n + (long long)stride - 1;
    int count = (int)(tmp / (long long)stride);
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        const int32_t *base = (const int32_t *)(arr + (long long)j * (long long)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vneg = __riscv_vmul_vx_i32m1(vs, (int32_t)-1, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vs, vneg, vl);
        vint32m1_t vbit = __riscv_vmv_v_x_i32m1((int32_t)0x80000000u, vl);
        vint32m1_t vbias = __riscv_vxor_vv_i32m1(vabs, vbit, vl);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(10, vl);
        vbool32_t m;
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(1000000000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(9, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(100000000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(8, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(10000000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(7, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(1000000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(6, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(100000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(5, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(10000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(4, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(1000u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(3, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(100u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(2, vl), m, vl);
        m = __riscv_vmslt_vx_i32m1_b32(vbias, (int32_t)(10u ^ 0x80000000u), vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(1, vl), m, vl);

        m = __riscv_vmslt_vx_i32m1_b32(vdigits, 4, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vdigits, __riscv_vmv_v_x_i32m1(1, vl), m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

        j += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
