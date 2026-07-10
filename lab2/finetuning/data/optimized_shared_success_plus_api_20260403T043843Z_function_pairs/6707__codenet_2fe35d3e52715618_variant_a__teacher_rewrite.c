/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6707
 * Dataset record id: teacher::codenet_2fe35d3e52715618_variant_a::grounded_direct_v1
 * sample_id: codenet_2fe35d3e52715618_variant_a
 * split: val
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
int clipped_stride_reduce(const int *input, int n, int stride, int lower, int upper, int *prefix_sum) {
    if (input == 0 || prefix_sum == 0 || n <= 0 || stride <= 0 || lower > upper) {
        return 0;
    }

    int running = 0;
    int prev = 0;
    int has_prev = 0;
    int monotonic_penalty = 0;

    for (int i = 0; i < n; ++i) {
        int x = input[i * stride];

        if (x < lower) {
            x = lower;
        } else if (x > upper) {
            x = upper;
        }

        if (has_prev && x < prev) {
            monotonic_penalty += (prev - x);
        }

        running += x;
        prefix_sum[i] = running;
        prev = x;
        has_prev = 1;
    }

    return running - monotonic_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clipped_stride_reduce(const int *input, int n, int stride, int lower, int upper, int *prefix_sum)
{
    if (input == 0 || prefix_sum == 0 || n <= 0 || stride <= 0 || lower > upper) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int x0 = input[0];
    if (x0 < lower) {
        x0 = lower;
    } else if (x0 > upper) {
        x0 = upper;
    }

    int running = x0;
    prefix_sum[0] = running;
    int prev = x0;

    if (n == 1) {
        return running;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - 1));
    vint32m1_t vpen_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base = (const int32_t *)input + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t gt_high = __riscv_vmsgt_vx_i32m1_b32(vx, (int32_t)upper, vl);
        vx = __riscv_vmerge_vxm_i32m1(vx, (int32_t)upper, gt_high, vl);
        vbool32_t lt_low = __riscv_vmslt_vx_i32m1_b32(vx, (int32_t)lower, vl);
        vx = __riscv_vmerge_vxm_i32m1(vx, (int32_t)lower, lt_low, vl);

        vint32m1_t vprevs = __riscv_vslide1up_vx_i32m1(vx, (int32_t)prev, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprevs, vx, vl);
        vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, (int32_t)0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vpen = __riscv_vmerge_vvm_i32m1(vzero, vdiff, pos, vl);
        vpen_acc = __riscv_vadd_vv_i32m1(vpen_acc, vpen, vl);

        vint32m1_t vscan = vx;
        for (size_t step = 1; step < vl; step <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, step, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
        }

        vint32m1_t vbase = __riscv_vmv_v_x_i32m1(running, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vbase, vscan, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix_sum + i), vout, vl);

        vint32m1_t vlast_out = __riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl);
        running = __riscv_vmv_x_s_i32m1_i32(vlast_out);

        vint32m1_t vlast_x = __riscv_vslidedown_vx_i32m1(vx, (size_t)(vl - 1), vl);
        prev = __riscv_vmv_x_s_i32m1_i32(vlast_x);

        i += (int)vl;
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vpen_sum = __riscv_vredsum_vs_i32m1_i32m1(vpen_acc, vzero2, vlmax);
    int monotonic_penalty = __riscv_vmv_x_s_i32m1_i32(vpen_sum);
    return running - monotonic_penalty;
}
