/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5405
 * Dataset record id: teacher::codenet_d714458b9249b34e_variant_a::grounded_direct_v1
 * sample_id: codenet_d714458b9249b34e_variant_a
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
int dominant_stride_average(const int *arr, int n, int stride, int tolerance)
{
    if (arr == 0 || n <= 0)
        return 0;
    if (stride <= 0)
        stride = 1;
    if (tolerance < 0)
        tolerance = -tolerance;

    int candidate = arr[0];
    int score = 0;

    for (int i = 0; i < n; i += stride)
    {
        int v = arr[i];
        int diff = v - candidate;
        if (diff < 0)
            diff = -diff;

        if (score <= 0)
        {
            candidate = v;
            score = 1;
        }
        else if (diff <= tolerance)
        {
            score += 2;
        }
        else
        {
            score -= 1;
        }
    }

    long long sum = 0;
    int hits = 0;
    for (int i = 0; i < n; i += stride)
    {
        int v = arr[i];
        int diff = v - candidate;
        if (diff < 0)
            diff = -diff;

        if (diff <= tolerance)
        {
            sum += v;
            hits++;
        }
    }

    if (hits == 0)
        return candidate;
    return (int)(sum / hits);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dominant_stride_average(const int *arr, int n, int stride, int tolerance)
{
    if (arr == 0 || n <= 0)
        return 0;
    if (stride <= 0)
        stride = 1;
    if (tolerance < 0)
        tolerance = -tolerance;

    int candidate = arr[0];
    int score = 0;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        int diff = v - candidate;
        if (diff < 0) {
            diff = -diff;
        }

        if (score <= 0) {
            candidate = v;
            score = 1;
        } else if (diff <= tolerance) {
            score += 2;
        } else {
            score -= 1;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int count = (n - 1) / stride + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vhits_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int idx = 0; idx < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vvals, candidate, vl);
        vbool32_t vneg_mask = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vdiff_neg, vneg_mask, vl);

        vbool32_t vhit_mask = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);

        vint64m2_t vvals64 = __riscv_vwadd_vx_i64m2(vvals, 0, vl);
        vint64m2_t vsel64 = __riscv_vmerge_vvm_i64m2(vzero64, vvals64, vhit_mask, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vsel64, vl);

        vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero32, vone32, vhit_mask, vl);
        vhits_acc = __riscv_vadd_vv_i32m1(vhits_acc, vhit, vl);

        idx += (int)vl;
    }

    vint64m1_t vsum0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vsum0, vlmax);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

    vint32m1_t vhits_red = __riscv_vredsum_vs_i32m1_i32m1(vhits_acc, vzero32, vlmax);
    int hits = (int)__riscv_vmv_x_s_i32m1_i32(vhits_red);

    if (hits == 0) {
        return candidate;
    }
    return (int)(sum / hits);
}
