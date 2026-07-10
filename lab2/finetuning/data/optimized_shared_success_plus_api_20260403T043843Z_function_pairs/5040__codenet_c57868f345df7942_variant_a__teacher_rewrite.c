/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5040
 * Dataset record id: teacher::codenet_c57868f345df7942_variant_a::grounded_direct_v1
 * sample_id: codenet_c57868f345df7942_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int smooth_threshold_stride(const int *src, int n, int stride, int threshold, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out_idx = 0;
    int total = 0;
    int limit = threshold * 3;

    for (int i = 0; i < n; i += stride) {
        int left = (i - stride >= 0) ? src[i - stride] : src[i];
        int mid = src[i];
        int right = (i + stride < n) ? src[i + stride] : src[i];
        int smoothed = left + mid + right;

        if (smoothed > limit) {
            dst[out_idx] = smoothed - limit;
        } else {
            dst[out_idx] = limit - smoothed;
        }

        total += dst[out_idx];
        out_idx++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_threshold_stride(const int *src, int n, int stride, int threshold, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    const int limit = threshold * 3;
    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    {
        const int mid = src[0];
        const int right = (count > 1) ? src[stride] : mid;
        const int smoothed = mid + mid + right;
        const int out = (smoothed > limit) ? (smoothed - limit) : (limit - smoothed);
        dst[0] = out;
        total += out;
    }

    int j = 1;
    const int interior_end = count - 1;
    if (j < interior_end) {
        const int interior_len = interior_end - j;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)interior_len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        const int vec_end = interior_end - (int)((size_t)interior_len % vl);
        for (; j < vec_end; j += (int)vl) {
            const vint32m1_t vleft = __riscv_vlse32_v_i32m1(src + (j - 1) * stride, byte_stride, vl);
            const vint32m1_t vmid = __riscv_vlse32_v_i32m1(src + j * stride, byte_stride, vl);
            const vint32m1_t vright = __riscv_vlse32_v_i32m1(src + (j + 1) * stride, byte_stride, vl);

            const vint32m1_t vsmoothed = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vmid, vl), vright, vl);
            const vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsmoothed, limit, vl);
            const vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
            const vint32m1_t vout = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vdiff, vsign, vl), vsign, vl);

            __riscv_vse32_v_i32m1(dst + j, vout, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
        }

        for (; j < interior_end; ++j) {
            const int left = src[(j - 1) * stride];
            const int mid = src[j * stride];
            const int right = src[(j + 1) * stride];
            const int smoothed = left + mid + right;
            const int out = (smoothed > limit) ? (smoothed - limit) : (limit - smoothed);
            dst[j] = out;
            total += out;
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    if (count > 1) {
        const int i_last = (count - 1) * stride;
        const int left = src[i_last - stride];
        const int mid = src[i_last];
        const int smoothed = left + mid + mid;
        const int out = (smoothed > limit) ? (smoothed - limit) : (limit - smoothed);
        dst[count - 1] = out;
        total += out;
    }

    return total;
}
