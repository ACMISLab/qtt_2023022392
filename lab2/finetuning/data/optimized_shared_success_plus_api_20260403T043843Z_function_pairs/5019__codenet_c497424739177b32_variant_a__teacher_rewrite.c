/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5019
 * Dataset record id: teacher::codenet_c497424739177b32_variant_a::grounded_direct_v1
 * sample_id: codenet_c497424739177b32_variant_a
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
int find_stride_balance_anchor(const int *arr, int n, int stride, int cap) {
    if (arr == 0 || n <= 0) return -1;
    if (stride <= 0) stride = 1;
    if (cap < 0) cap = -cap;

    long long total_clipped = 0;
    long long total_stride = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        if (v > cap) v = cap;
        else if (v < -cap) v = -cap;
        total_clipped += v;
        if (i % stride == 0) total_stride += arr[i];
    }

    long long prefix_clipped = 0;
    long long prefix_stride = 0;
    long long best_score = 9223372036854775807LL;
    int best_index = 0;

    for (int i = 0; i < n; ++i) {
        int clipped = arr[i];
        if (clipped > cap) clipped = cap;
        else if (clipped < -cap) clipped = -cap;

        prefix_clipped += clipped;
        if (i % stride == 0) prefix_stride += arr[i];

        long long left_score = prefix_clipped * 2 + prefix_stride;
        long long right_score = (total_clipped - prefix_clipped) * 2 + (total_stride - prefix_stride);

        if (i + stride < n) {
            int forward = *(arr + i + stride);
            if (forward > arr[i]) left_score += (long long)(forward - arr[i]);
        }
        if (i - stride >= 0) {
            int backward = *(arr + i - stride);
            if (backward < arr[i]) right_score += (long long)(arr[i] - backward);
        }

        long long diff = left_score - right_score;
        if (diff < 0) diff = -diff;

        if (diff < best_score) {
            best_score = diff;
            best_index = i;
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_stride_balance_anchor(const int *arr, int n, int stride, int cap)
{
    if (arr == 0 || n <= 0) return -1;
    if (stride <= 0) stride = 1;
    if (cap < 0) cap = -cap;

    long long total_clipped = 0;
    long long total_stride = 0;

    {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
        int neg_cap = -cap;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
            v = __riscv_vmax_vx_i32m1(v, neg_cap, vl);
            v = __riscv_vmin_vx_i32m1(v, cap, vl);
            vsum = __riscv_vwmacc_vx_i64m2(vsum, (int64_t)1, v, vl);
            i += (int)vl;
        }

        vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, zero, vlmax);
        total_clipped = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    {
        int count = (n + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int j = 0; j < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(arr + j * stride), byte_stride, vl);
            vsum = __riscv_vwmacc_vx_i64m2(vsum, (int64_t)1, v, vl);
            j += (int)vl;
        }

        vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, zero, vlmax);
        total_stride = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    long long prefix_clipped = 0;
    long long prefix_stride = 0;
    long long best_score = 9223372036854775807LL;
    int best_index = 0;

    int next_stride = 0;
    for (int i = 0; i < n; ++i) {
        int clipped = arr[i];
        if (clipped > cap) clipped = cap;
        else if (clipped < -cap) clipped = -cap;
        prefix_clipped += (long long)clipped;
        if (i == next_stride) {
            prefix_stride += (long long)arr[i];
            next_stride += stride;
        }

        long long left_score = prefix_clipped * 2 + prefix_stride;
        long long right_score = (total_clipped - prefix_clipped) * 2 + (total_stride - prefix_stride);

        if (i + stride < n) {
            int forward = *(arr + i + stride);
            if (forward > arr[i]) left_score += (long long)(forward - arr[i]);
        }
        if (i - stride >= 0) {
            int backward = *(arr + i - stride);
            if (backward < arr[i]) right_score += (long long)(arr[i] - backward);
        }

        long long diff = left_score - right_score;
        if (diff < 0) diff = -diff;

        if (diff < best_score) {
            best_score = diff;
            best_index = i;
        }
    }

    return best_index;
}
