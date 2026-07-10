/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5264
 * Dataset record id: teacher::codenet_d152c08517b56f58_variant_a::grounded_direct_v1
 * sample_id: codenet_d152c08517b56f58_variant_a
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
long long stabilize_stride_series(int *arr, int n, int stride, int max_rise)
{
    long long weighted_sum = 0;
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int phase = 0; phase < 2; ++phase) {
        for (int i = phase; i + 1 < n; i += 2) {
            int *left = arr + i * stride;
            int *right = arr + (i + 1) * stride;

            if (*left > *right) {
                int t = *left;
                *left = *right;
                *right = t;
            }

            if (*right - *left > max_rise) {
                *right = *left + max_rise;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        weighted_sum += (long long)(i + 1) * v;
    }

    return weighted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stabilize_stride_series(int *arr, int n, int stride, int max_rise)
{
    long long weighted_sum = 0;
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t pair_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int) * 2;
    for (int phase = 0; phase < 2; ++phase) {
        int pair_count = (n - phase) / 2;
        for (int p = 0; p < pair_count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - p));
            int start_i = phase + p * 2;
            int *left_base = arr + (ptrdiff_t)start_i * (ptrdiff_t)stride;
            int *right_base = left_base + stride;

            vint32m1_t vleft = __riscv_vlse32_v_i32m1((const int32_t *)left_base, pair_byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1((const int32_t *)right_base, pair_byte_stride, vl);

            vint32m1_t vlo = __riscv_vmin_vv_i32m1(vleft, vright, vl);
            vint32m1_t vhi = __riscv_vmax_vv_i32m1(vleft, vright, vl);
            vleft = vlo;
            vright = vhi;

            vint32m1_t vlimit = __riscv_vadd_vx_i32m1(vleft, max_rise, vl);
            vright = __riscv_vmin_vv_i32m1(vright, vlimit, vl);
            __riscv_vsse32_v_i32m1((int32_t *)left_base, pair_byte_stride, vleft, vl);
            __riscv_vsse32_v_i32m1((int32_t *)right_base, pair_byte_stride, vright, vl);

            p += (int)vl;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vval =
            __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)(i + 1), vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vval, vidx, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t sum = 0;
    __riscv_vse64_v_i64m1(&sum, vred, 1);
    weighted_sum = (long long)sum;

    return weighted_sum;
}
