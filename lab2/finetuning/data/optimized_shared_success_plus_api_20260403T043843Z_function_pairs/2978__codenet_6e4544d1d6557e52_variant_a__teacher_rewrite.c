/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2978
 * Dataset record id: teacher::codenet_6e4544d1d6557e52_variant_a::grounded_direct_v1
 * sample_id: codenet_6e4544d1d6557e52_variant_a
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
long long reduce_stride_gcd(const int *data, int length, int stride) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int index = 0;
    long long running = 0;

    while (index < length) {
        long long value = (long long)*(data + index);
        if (value < 0) {
            value = -value;
        }

        if (value != 0) {
            if (running == 0) {
                running = value;
            } else {
                long long x = running;
                long long y = value;
                while (y != 0) {
                    long long rem = x % y;
                    x = y;
                    y = rem;
                }
                running = x;
            }

            if (running == 1) {
                break;
            }
        }

        index += stride;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_gcd(const int *data, int length, int stride)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
        vuint32m1_t vval = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vuint32m1_t a = vacc;
        vuint32m1_t b = vval;

        while (1) {
            vbool32_t mnz = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
            if (__riscv_vcpop_m_b32(mnz, vl) == 0) {
                break;
            }

            vbool32_t mz = __riscv_vmseq_vx_u32m1_b32(b, 0, vl);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);
            vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(b, vone, mz, vl);
            vuint32m1_t rem = __riscv_vremu_vv_u32m1(a, b_safe, vl);

            a = __riscv_vmerge_vvm_u32m1(a, b, mnz, vl);
            b = __riscv_vmerge_vvm_u32m1(b, rem, mnz, vl);
        }

        vacc = a;
        i += (int)vl;
    }

    vuint32m1_t acc = vacc;
    size_t vl = vlmax;

    while (vl > 1) {
        size_t half = (vl + 1) >> 1;
        vuint32m1_t upper = __riscv_vslidedown_vx_u32m1(acc, (size_t)half, vl);

        size_t vl2 = __riscv_vsetvl_e32m1(half);
        vuint32m1_t a = acc;
        vuint32m1_t b = upper;

        while (1) {
            vbool32_t mnz = __riscv_vmsne_vx_u32m1_b32(b, 0, vl2);
            if (__riscv_vcpop_m_b32(mnz, vl2) == 0) {
                break;
            }

            vbool32_t mz = __riscv_vmseq_vx_u32m1_b32(b, 0, vl2);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl2);
            vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(b, vone, mz, vl2);
            vuint32m1_t rem = __riscv_vremu_vv_u32m1(a, b_safe, vl2);

            a = __riscv_vmerge_vvm_u32m1(a, b, mnz, vl2);
            b = __riscv_vmerge_vvm_u32m1(b, rem, mnz, vl2);
        }

        acc = a;
        vl = half;
    }

    unsigned int out = __riscv_vmv_x_s_u32m1_u32(acc);
    return (long long)out;
}
