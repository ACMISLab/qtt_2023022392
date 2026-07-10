/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5349
 * Dataset record id: teacher::codenet_d4e9608139c7e14e_variant_a::grounded_direct_v1
 * sample_id: codenet_d4e9608139c7e14e_variant_a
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
int refine_strided_residual(const int *x, const int *y, int n, int x_stride, int y_stride, int clamp, int *residual, int *prefix)
{
    int i;
    int running;
    int step_limit;

    if (!x || !y || !residual || !prefix || n <= 0 || x_stride <= 0 || y_stride <= 0 || clamp < 0)
        return 0;

    step_limit = clamp / 2;
    if (step_limit < 1)
        step_limit = 1;

    i = 0;
    while (i < n) {
        int d = x[i * x_stride] - y[i * y_stride];

        if (d > clamp)
            d = clamp;
        else if (d < -clamp)
            d = -clamp;

        if (i > 0) {
            int prev = residual[i - 1];
            if (d > prev + step_limit)
                d = prev + step_limit;
            else if (d < prev - step_limit)
                d = prev - step_limit;
        }

        residual[i] = d;
        i++;
    }

    running = 0;
    i = 0;
    while (i < n) {
        int v = residual[i];

        if (i >= 2) {
            int trend = residual[i - 1] - residual[i - 2];
            if (trend > 0 && v < residual[i - 1])
                v = residual[i - 1];
            else if (trend < 0 && v > residual[i - 1])
                v = residual[i - 1];
        }

        residual[i] = v;
        running += v;
        prefix[i] = running;
        i++;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_strided_residual(const int *x, const int *y, int n, int x_stride, int y_stride, int clamp, int *residual, int *prefix)
{
    int i;
    int running;
    int step_limit;

    if (!x || !y || !residual || !prefix || n <= 0 || x_stride <= 0 || y_stride <= 0 || clamp < 0)
        return 0;

    step_limit = clamp / 2;
    if (step_limit < 1)
        step_limit = 1;

    {
        ptrdiff_t x_byte_stride = (ptrdiff_t)x_stride * (ptrdiff_t)sizeof(int);
        ptrdiff_t y_byte_stride = (ptrdiff_t)y_stride * (ptrdiff_t)sizeof(int);
        int low = -clamp;

        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vx = __riscv_vlse32_v_i32m1(x + i * x_stride, x_byte_stride, vl);
            vint32m1_t vy = __riscv_vlse32_v_i32m1(y + i * y_stride, y_byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vx, vy, vl);

            vbool32_t gt_high = __riscv_vmsgt_vx_i32m1_b32(vdiff, clamp, vl);
            vint32m1_t vclamped = __riscv_vmerge_vxm_i32m1(vdiff, clamp, gt_high, vl);

            vbool32_t lt_low = __riscv_vmslt_vx_i32m1_b32(vclamped, low, vl);
            vclamped = __riscv_vmerge_vxm_i32m1(vclamped, low, lt_low, vl);

            __riscv_vse32_v_i32m1(residual + i, vclamped, vl);
            i += (int)vl;
        }
    }

    i = 0;
    while (i < n) {
        int d = residual[i];

        if (i > 0) {
            int prev = residual[i - 1];
            if (d > prev + step_limit)
                d = prev + step_limit;
            else if (d < prev - step_limit)
                d = prev - step_limit;
        }

        residual[i] = d;
        i++;
    }

    running = 0;
    i = 0;
    while (i < n) {
        int v = residual[i];

        if (i >= 2) {
            int trend = residual[i - 1] - residual[i - 2];
            if (trend > 0 && v < residual[i - 1])
                v = residual[i - 1];
            else if (trend < 0 && v > residual[i - 1])
                v = residual[i - 1];
        }

        residual[i] = v;
        running += v;
        prefix[i] = running;
        i++;
    }

    return running;
}
