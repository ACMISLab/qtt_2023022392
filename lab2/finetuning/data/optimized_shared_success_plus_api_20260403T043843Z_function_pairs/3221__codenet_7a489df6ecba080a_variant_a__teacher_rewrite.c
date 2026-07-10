/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3221
 * Dataset record id: teacher::codenet_7a489df6ecba080a_variant_a::grounded_direct_v1
 * sample_id: codenet_7a489df6ecba080a_variant_a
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
long long smooth_prefix_before_nth_peak(int *arr, int len, int n, int peak_threshold, int stride)
{
    if (arr == 0 || len <= 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int peak_count = 0;
    for (int i = 0; i < len; ++i) {
        if (arr[i] >= peak_threshold) {
            peak_count++;
        }
    }
    if (n > peak_count) {
        return 0;
    }

    int target = peak_count - n;
    int seen = 0;
    int split = len;
    for (int i = 0; i < len; ++i) {
        if (arr[i] >= peak_threshold) {
            if (seen == target) {
                split = i;
                break;
            }
            seen++;
        }
    }

    long long acc = 0;
    for (int i = 0; i < split; i += stride) {
        int *p = arr + i;
        if (*p < peak_threshold) {
            *p += (peak_threshold - *p) / 2;
        } else {
            *p -= *p / 8;
        }
        if (*p > 0) {
            acc += *p;
        }
    }

    for (int i = split; i < len; ++i) {
        if (arr[i] > peak_threshold) {
            acc += (long long)(arr[i] - peak_threshold);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_prefix_before_nth_peak(int *arr, int len, int n, int peak_threshold, int stride)
{
    if (arr == 0 || len <= 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int peak_count = 0;
    for (int i = 0; i < len; ++i) {
        if (arr[i] >= peak_threshold) {
            peak_count++;
        }
    }
    if (n > peak_count) {
        return 0;
    }

    int target = peak_count - n;
    int seen = 0;
    int split = len;
    for (int i = 0; i < len; ++i) {
        if (arr[i] >= peak_threshold) {
            if (seen == target) {
                split = i;
                break;
            }
            seen++;
        }
    }

    long long acc = 0;

    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int strided_count = (split + stride - 1) / stride;
    if (strided_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)strided_count);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        int base = 0;
        while (base < strided_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(strided_count - base));
            int32_t *pbase = (int32_t *)(arr + (ptrdiff_t)base * (ptrdiff_t)stride);

            vint32m1_t vp = __riscv_vlse32_v_i32m1(pbase, stride_bytes, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vp, peak_threshold, vl);

            vint32m1_t vth = __riscv_vmv_v_x_i32m1(peak_threshold, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vth, vp, vl);
            vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vdiff, 2, vl);
            vint32m1_t vp_lt = __riscv_vadd_vv_i32m1(vp, vhalf, vl);

            vint32m1_t vdiv8 = __riscv_vdiv_vx_i32m1(vp, 8, vl);
            vint32m1_t vp_ge = __riscv_vsub_vv_i32m1(vp, vdiv8, vl);

            vint32m1_t vp_new = __riscv_vmerge_vvm_i32m1(vp_ge, vp_lt, m_lt, vl);
            __riscv_vsse32_v_i32m1(pbase, stride_bytes, vp_new, vl);

            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vp_new, 0, vl);
            vint64m2_t vpos64 = __riscv_vwadd_vx_i64m2(vpos, 0, vl);
            vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vpos64, vl);

            base += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
        int64_t sum_part = 0;
        __riscv_vse64_v_i64m1(&sum_part, vred, 1);
        acc += (long long)sum_part;
    }

    if (split < len) {
        int count = len - split;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = split;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(va, peak_threshold, vl);
            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdiff, 0, vl);
            vint64m2_t vpos64 = __riscv_vwadd_vx_i64m2(vpos, 0, vl);
            vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vpos64, vl);

            i += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
        int64_t sum_part = 0;
        __riscv_vse64_v_i64m1(&sum_part, vred, 1);
        acc += (long long)sum_part;
    }

    return acc;
}
