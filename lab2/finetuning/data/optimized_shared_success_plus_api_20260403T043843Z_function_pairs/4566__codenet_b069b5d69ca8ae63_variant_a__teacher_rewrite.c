/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4566
 * Dataset record id: teacher::codenet_b069b5d69ca8ae63_variant_a::grounded_direct_v1
 * sample_id: codenet_b069b5d69ca8ae63_variant_a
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
int strided_gcd_reduce_if_positive(const int *data, int count, int stride, int threshold)
{
    if (data == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int acc = 0;

    while (idx < count) {
        int x = *(data + idx * stride);
        if (x < 0) {
            x = -x;
        }

        if (x > threshold) {
            if (acc == 0) {
                acc = x;
            } else {
                int a = acc;
                int b = x;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                acc = a;
                if (acc == 1) {
                    return 1;
                }
            }
        }

        idx++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_gcd_reduce_if_positive(const int *data, int count, int stride, int threshold)
{
    if (data == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vx, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vx, vneg, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vabs, threshold, vl);
        vint32m1_t vval = __riscv_vmerge_vvm_i32m1(vzero, vabs, m_gt, vl);

        vint32m1_t a = vacc;
        vint32m1_t b = vval;
        vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
        while (__riscv_vcpop_m_b32(active, vl) != 0) {
            vint32m1_t r = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
            a = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
            b = __riscv_vmerge_vvm_i32m1(b, r, active, vl);
            active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
        }
        vacc = a;

        idx += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    int32_t lane_gcd[vlmax];
    __riscv_vse32_v_i32m1(lane_gcd, vacc, vlmax);

    int acc = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        int x = (int)lane_gcd[i];
        if (x == 0) {
            continue;
        }
        if (acc == 0) {
            acc = x;
            continue;
        }
        int a = acc;
        int b = x;
        while (b != 0) {
            int r = a % b;
            a = b;
            b = r;
        }
        acc = a;
        if (acc == 1) {
            break;
        }
    }

    return acc;
}
