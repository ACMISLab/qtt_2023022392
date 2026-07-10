/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3836
 * Dataset record id: teacher::codenet_930e49fa9c560638_variant_a::grounded_direct_v1
 * sample_id: codenet_930e49fa9c560638_variant_a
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
int smooth_and_clamp_strided(const int *src, int *dst, int n, int stride, int radius, int clamp_low, int clamp_high, long long *sum_out)
{
    long long total = 0;
    int changed = 0;

    for (int i = 0; i < n; ++i) {
        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        long long window_sum = 0;
        int j = left;
        while (j <= right) {
            window_sum += src[j * stride];
            ++j;
        }

        int count = right - left + 1;
        int value = (int)(window_sum / count);

        if (value < clamp_low) {
            value = clamp_low;
        } else if (value > clamp_high) {
            value = clamp_high;
        }

        int idx = i * stride;
        dst[idx] = value;
        if (value != src[idx]) {
            ++changed;
        }
        total += value;
    }

    if (sum_out != 0) {
        *sum_out = total;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_clamp_strided(const int *src, int *dst, int n, int stride, int radius, int clamp_low, int clamp_high, long long *sum_out)
{
    long long total = 0;
    int changed = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < n; ++i) {
        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        int count = right - left + 1;
        const int *window_ptr = src + (ptrdiff_t)left * (ptrdiff_t)stride;
        int remaining = count;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const vint32m1_t v = __riscv_vlse32_v_i32m1(window_ptr, byte_stride, vl);
            const vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            window_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
            remaining -= (int)vl;
        }

        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        int64_t window_sum64 = 0;
        __riscv_vse64_v_i64m1(&window_sum64, vred, 1);

        int value = (int)((long long)window_sum64 / count);

        if (value < clamp_low) {
            value = clamp_low;
        } else if (value > clamp_high) {
            value = clamp_high;
        }

        int idx = i * stride;
        dst[idx] = value;
        if (value != src[idx]) {
            ++changed;
        }
        total += (long long)value;
    }

    if (sum_out != 0) {
        *sum_out = total;
    }

    return changed;
}
