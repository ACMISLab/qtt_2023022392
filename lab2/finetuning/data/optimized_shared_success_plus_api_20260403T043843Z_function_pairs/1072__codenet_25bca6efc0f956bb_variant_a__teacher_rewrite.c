/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1072
 * Dataset record id: teacher::codenet_25bca6efc0f956bb_variant_a::grounded_direct_v1
 * sample_id: codenet_25bca6efc0f956bb_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int rebalance_strided_segments(int *arr, int n, int stride, int threshold, int max_passes)
{
    if (arr == 0 || n <= 1 || stride <= 0 || threshold < 0 || max_passes <= 0) {
        return 0;
    }

    int pass = 0;
    int changed = 1;

    while (changed && pass < max_passes) {
        changed = 0;
        for (int i = 0; i + stride < n; ++i) {
            int left = arr[i];
            int right = arr[i + stride];
            int diff = left - right;

            if (diff > threshold) {
                int shift = (diff - threshold + 1) / 2;
                arr[i] -= shift;
                arr[i + stride] += shift;
                changed = 1;
            } else if (diff < -threshold) {
                int shift = ((-diff) - threshold + 1) / 2;
                arr[i] += shift;
                arr[i + stride] -= shift;
                changed = 1;
            }
        }
        pass++;
    }

    long long reduction = 0;
    for (int i = 0; i < n; i += stride) {
        reduction += (arr[i] >= 0) ? arr[i] : -arr[i];
    }

    return (int)(reduction % 2147483647LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_segments(int *arr, int n, int stride, int threshold, int max_passes)
{
    if (arr == 0 || n <= 1 || stride <= 0 || threshold < 0 || max_passes <= 0) {
        return 0;
    }

    for (int pass = 0; pass < max_passes; ++pass) {
        const int count = n - stride;
        if (count <= 0) {
            break;
        }

        for (int base = 0; base < count; base += stride) {
            int valid = count - base;
            if (valid > stride) {
                valid = stride;
            }

            for (int off = 0; off < valid; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(valid - off));
                int *leftp = arr + base + off;
                int *rightp = leftp + stride;

                vint32m1_t vleft = __riscv_vle32_v_i32m1(leftp, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(rightp, vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vl);

                vbool32_t mneg0 = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg0, vl);
                vint32m1_t vexcess = __riscv_vsub_vx_i32m1(vabs, threshold, vl);
                vexcess = __riscv_vmax_vx_i32m1(vexcess, 0, vl);
                vint32m1_t vshift = __riscv_vadd_vx_i32m1(vexcess, 1, vl);
                vshift = __riscv_vsra_vx_i32m1(vshift, 1, vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, -threshold, vl);
                vint32m1_t vneg_shift = __riscv_vneg_v_i32m1(vshift, vl);
                vint32m1_t vshift_signed = __riscv_vmerge_vvm_i32m1(vshift, vneg_shift, mneg, vl);

                vint32m1_t vleft_out = __riscv_vsub_vv_i32m1(vleft, vshift_signed, vl);
                vint32m1_t vright_out = __riscv_vadd_vv_i32m1(vright, vshift_signed, vl);

                __riscv_vse32_v_i32m1(leftp, vleft_out, vl);
                __riscv_vse32_v_i32m1(rightp, vright_out, vl);

                off += (int)vl;
            }
        }
    }

    const int steps = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < steps; t += (int)vlmax) {
        const int base = t * stride;
        const int remaining = steps - t;

        vint32m1_t v;
        if (remaining >= (int)vlmax) {
            v = __riscv_vlse32_v_i32m1(arr + base, byte_stride, vlmax);
        } else {
            const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
            v = __riscv_vlse32_v_i32m1_m(mask, arr + base, byte_stride, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero32, v, mask, vlmax);
        }

        vbool32_t mneg0 = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vlmax), mneg0, vlmax);
        const vint64m2_t wadd = __riscv_vwadd_vv_i64m2(vabs, vzero32, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, wadd, vlmax);
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t reduction = 0;
    __riscv_vse64_v_i64m1(&reduction, vred, 1);

    return (int)(((long long)reduction) % 2147483647LL);
}
