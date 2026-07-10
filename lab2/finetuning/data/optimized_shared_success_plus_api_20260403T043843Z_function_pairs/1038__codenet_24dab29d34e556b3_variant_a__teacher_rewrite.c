/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1038
 * Dataset record id: teacher::codenet_24dab29d34e556b3_variant_a::grounded_direct_v1
 * sample_id: codenet_24dab29d34e556b3_variant_a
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
int stride_capped_hist_reduce(const int *values, int length, int stride,
                              int *bins, int bin_count, int cap_per_bin,
                              int *dominant_bin)
{
    if (!values || !bins || length <= 0 || stride <= 0 || bin_count <= 0 || cap_per_bin <= 0) {
        if (dominant_bin) {
            *dominant_bin = -1;
        }
        return 0;
    }

    int max_seen = 0;
    for (int i = 0; i < length; i += stride) {
        int v = *(values + i);
        if (v > max_seen) {
            max_seen = v;
        }
    }

    int upper = max_seen;
    if (upper >= bin_count) {
        upper = bin_count - 1;
    }

    for (int i = 0; i <= upper; ++i) {
        bins[i] = 0;
    }

    for (int i = 0; i < length; i += stride) {
        int v = values[i];
        if (v < 0 || v > upper) {
            continue;
        }
        if (bins[v] < cap_per_bin) {
            bins[v] += 1;
        }
    }

    int best_idx = 0;
    int best_cnt = bins[0];
    int weighted_sum = 0;
    for (int i = 0; i <= upper; ++i) {
        int cnt = bins[i];
        weighted_sum += cnt * i;
        if (cnt > best_cnt || (cnt == best_cnt && i < best_idx)) {
            best_cnt = cnt;
            best_idx = i;
        }
    }

    if (dominant_bin) {
        *dominant_bin = best_idx;
    }
    return weighted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_capped_hist_reduce(const int *values, int length, int stride, int *bins, int bin_count, int cap_per_bin, int *dominant_bin)
{
    if (!values || !bins || length <= 0 || stride <= 0 || bin_count <= 0 || cap_per_bin <= 0) {
        if (dominant_bin) {
            *dominant_bin = -1;
        }
        return 0;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vmax = vzero;
    int remaining = count;
    const int *p = values;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vs, vl);
        p += (ptrdiff_t)vl * (ptrdiff_t)stride;
        remaining -= (int)vl;
    }

    vint32m1_t redmax = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vlmax);
    int max_seen = __riscv_vmv_x_s_i32m1_i32(redmax);

    int upper = max_seen;
    if (upper >= bin_count) {
        upper = bin_count - 1;
    }

    for (int i = 0; i <= upper; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(upper + 1 - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(bins + i, zeros, vl);
        i += (int)vl;
    }

    p = values;
    for (int i = 0; i < count; ++i) {
        int v = *p;
        if ((unsigned)v <= (unsigned)upper) {
            int b = bins[v];
            if (b < cap_per_bin) {
                bins[v] = b + 1;
            }
        }
        p += stride;
    }

    int best_idx = 0;
    int best_cnt = bins[0];
    int weighted_sum = 0;
    for (int i = 0; i <= upper; ++i) {
        int cnt = bins[i];
        weighted_sum += cnt * i;
        if (cnt > best_cnt || (cnt == best_cnt && i < best_idx)) {
            best_cnt = cnt;
            best_idx = i;
        }
    }

    if (dominant_bin) {
        *dominant_bin = best_idx;
    }
    return weighted_sum;
}
