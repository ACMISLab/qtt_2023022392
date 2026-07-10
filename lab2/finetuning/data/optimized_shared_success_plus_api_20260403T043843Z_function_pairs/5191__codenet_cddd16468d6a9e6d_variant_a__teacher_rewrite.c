/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5191
 * Dataset record id: teacher::codenet_cddd16468d6a9e6d_variant_a::grounded_direct_v1
 * sample_id: codenet_cddd16468d6a9e6d_variant_a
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
int reduce_strided_peaks(const int *src, int n, int stride, int threshold, int *dst, int dst_cap) {
    if (!src || !dst || n <= 1 || stride <= 0 || dst_cap <= 0) {
        return 0;
    }

    if (threshold < 0) {
        threshold = -threshold;
    }

    int write = 0;
    long long abs_delta_sum = 0;

    for (int i = 0; i + stride < n; i += stride) {
        int left = *(src + i);
        int right = *(src + i + stride);
        int delta = right - left;
        if (delta < 0) {
            delta = -delta;
        }
        abs_delta_sum += delta;

        if (delta >= threshold) {
            if (write < dst_cap) {
                dst[write] = (left >= right) ? left : right;
            }
            write++;
        } else if (write > 0 && write <= dst_cap) {
            dst[write - 1] = (dst[write - 1] + left + right) / 3;
        }
    }

    int limit = (write < dst_cap) ? write : dst_cap;
    long long weighted_sum = 0;
    for (int j = 0; j < limit; ++j) {
        weighted_sum += (long long)dst[j] * (j + 1);
    }

    return (int)(weighted_sum + abs_delta_sum);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_peaks(const int *src, int n, int stride, int threshold, int *dst, int dst_cap)
{
    if (!src || !dst || n <= 1 || stride <= 0 || dst_cap <= 0) {
        return 0;
    }

    if (threshold < 0) {
        threshold = -threshold;
    }

    int write = 0;
    for (int i = 0; i + stride < n; i += stride) {
        int left = *(src + i);
        int right = *(src + i + stride);
        int delta = right - left;
        if (delta < 0) {
            delta = -delta;
        }

        if (delta >= threshold) {
            if (write < dst_cap) {
                dst[write] = (left >= right) ? left : right;
            }
            write++;
        } else if (write > 0 && write <= dst_cap) {
            dst[write - 1] = (dst[write - 1] + left + right) / 3;
        }
    }

    int pair_count = (n - 1) / stride;
    long long abs_delta_sum = 0;
    if (pair_count > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        (void)__riscv_vsetvl_e32m1(vlmax);

        for (int k = 0; k < pair_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - k));
            const int *base = src + (ptrdiff_t)k * (ptrdiff_t)stride;
            vint32m1_t vleft = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(base + stride, byte_stride, vl);
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vright, vleft, vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero32, vdelta, vl);
            vint32m1_t vabsd = __riscv_vmerge_vvm_i32m1(vdelta, vneg, mneg, vl);
            vacc = __riscv_vwmacc_vx_i64m2(vacc, 1, vabsd, vl);
            k += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e64m1(1);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl1);
        size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);
        abs_delta_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    int limit = (write < dst_cap) ? write : dst_cap;
    long long weighted_sum = 0;
    for (int j = 0; j < limit; ++j) {
        weighted_sum += (long long)dst[j] * (long long)(j + 1);
    }

    return (int)(weighted_sum + abs_delta_sum);
}
