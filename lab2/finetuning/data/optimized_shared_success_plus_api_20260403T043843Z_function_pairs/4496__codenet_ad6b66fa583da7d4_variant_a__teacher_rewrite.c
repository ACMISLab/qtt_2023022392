/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4496
 * Dataset record id: teacher::codenet_ad6b66fa583da7d4_variant_a::grounded_direct_v1
 * sample_id: codenet_ad6b66fa583da7d4_variant_a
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
int fuse_order_trend(const int *b, const int *c, int n, int stride, int *trend) {
    if (n <= 0 || stride <= 0) return 0;

    int violations = 0;
    int acc = 0;
    int out = 0;

    for (int i = stride; i < n; i += stride) {
        int prev_b = b[i - stride];
        int curr_b = b[i];
        int prev_c = c[i - stride];
        int curr_c = c[i];

        int step = 0;
        if (curr_b >= prev_b) {
            step += curr_b - prev_b;
        } else {
            step -= (prev_b - curr_b);
            violations++;
        }

        if (curr_c >= prev_c) {
            step += curr_c - prev_c;
        } else {
            step -= (prev_c - curr_c);
            violations++;
        }

        acc += step;
        trend[out++] = acc;
    }

    for (int i = 1; i < out; ++i) {
        if (trend[i] < trend[i - 1]) {
            trend[i] = trend[i - 1];
        }
    }

    return violations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_order_trend(const int *b, const int *c, int n, int stride, int *trend)
{
    if (n <= 0 || stride <= 0) return 0;

    int count = (n - 1) / stride;
    if (count <= 0) return 0;

    int violations = 0;
    int acc = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int out = 0;
    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));

        const int *prev_b_ptr = b + (ptrdiff_t)idx * (ptrdiff_t)stride;
        const int *curr_b_ptr = prev_b_ptr + stride;
        const int *prev_c_ptr = c + (ptrdiff_t)idx * (ptrdiff_t)stride;
        const int *curr_c_ptr = prev_c_ptr + stride;

        vint32m1_t vprev_b = __riscv_vlse32_v_i32m1((const int32_t *)prev_b_ptr, byte_stride, vl);
        vint32m1_t vcurr_b = __riscv_vlse32_v_i32m1((const int32_t *)curr_b_ptr, byte_stride, vl);
        vint32m1_t vprev_c = __riscv_vlse32_v_i32m1((const int32_t *)prev_c_ptr, byte_stride, vl);
        vint32m1_t vcurr_c = __riscv_vlse32_v_i32m1((const int32_t *)curr_c_ptr, byte_stride, vl);

        vint32m1_t vdb = __riscv_vsub_vv_i32m1(vcurr_b, vprev_b, vl);
        vint32m1_t vdc = __riscv_vsub_vv_i32m1(vcurr_c, vprev_c, vl);
        vint32m1_t vstep = __riscv_vadd_vv_i32m1(vdb, vdc, vl);

        vbool32_t mdb = __riscv_vmslt_vx_i32m1_b32(vdb, 0, vl);
        vbool32_t mdc = __riscv_vmslt_vx_i32m1_b32(vdc, 0, vl);
        violations += (int)__riscv_vcpop_m_b32(mdb, vl);
        violations += (int)__riscv_vcpop_m_b32(mdc, vl);

        vint32m1_t vscan = vstep;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, offset, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
        }

        vscan = __riscv_vadd_vx_i32m1(vscan, acc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(trend + out), vscan, vl);
        out += (int)vl;
        acc = trend[out - 1];

        idx += (int)vl;
    }

    if (out > 1) {
        int prev = trend[0];
        int i = 1;

        while (i < out) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(trend + i), vl);

            v = __riscv_vmax_vx_i32m1(v, prev, vl);

            vint32m1_t vscan = v;
            vint32m1_t vminfill = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vminfill, vscan, offset, vl);
                vscan = __riscv_vmax_vv_i32m1(vscan, vshift, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(trend + i), vscan, vl);
            i += (int)vl;
            prev = trend[i - 1];
        }
    }

    return violations;
}
