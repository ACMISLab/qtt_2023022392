/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4766
 * Dataset record id: teacher::codenet_b95d2ee6477ab9d3_variant_a::grounded_direct_v1
 * sample_id: codenet_b95d2ee6477ab9d3_variant_a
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
long long lane_bubble_clip_reduce(int *a, int n, int stride, int clip_lo, int clip_hi) {
    if (a == 0 || n <= 0 || stride <= 0 || clip_lo > clip_hi) {
        return 0;
    }

    long long acc = 0;
    int lane, idx;

    for (lane = 0; lane < stride && lane < n; ++lane) {
        int end = n - 1 - ((n - 1 - lane) % stride);
        for (idx = end; idx - stride >= lane; idx -= stride) {
            int *left = a + idx - stride;
            int *right = a + idx;
            if (*left > *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
            }
        }
    }

    for (idx = 0; idx < n; idx += stride) {
        int v = a[idx];
        if (v < clip_lo) {
            v = clip_lo;
            a[idx] = v;
        } else if (v > clip_hi) {
            v = clip_hi;
            a[idx] = v;
        }
        acc += (long long)v;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long lane_bubble_clip_reduce(int *a, int n, int stride, int clip_lo, int clip_hi)
{
    if (a == 0 || n <= 0 || stride <= 0 || clip_lo > clip_hi) {
        return 0;
    }

    int lane, idx;

    for (lane = 0; lane < stride && lane < n; ++lane) {
        int end = n - 1 - ((n - 1 - lane) % stride);
        for (idx = end; idx - stride >= lane; idx -= stride) {
            int *left = a + idx - stride;
            int *right = a + idx;
            if (*left > *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
            }
        }
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        int *base = a + t * stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        v = __riscv_vmax_vx_i32m1(v, clip_lo, vl);
        v = __riscv_vmin_vx_i32m1(v, clip_hi, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);

        vint64m2_t w = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);

        t += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vres, 1);
    return (long long)out[0];
}
