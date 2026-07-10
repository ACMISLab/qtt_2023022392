/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2756
 * Dataset record id: teacher::codenet_65e1887be04e533e_variant_a::grounded_direct_v1
 * sample_id: codenet_65e1887be04e533e_variant_a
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
long long build_stepwise_match_profile(const int *x, int n, int stride, int *prefix, int *trend)
{
    if (x == 0 || prefix == 0 || trend == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int *base = x;
    prefix[0] = 0;
    trend[0] = 0;
    long long score = 0;

    int i = 1;
    while (i < n) {
        int prev = *(base + (i - 1) * stride);
        int cur = *(base + i * stride);
        int j = prefix[i - 1];

        while (j > 0 && cur != *(base + j * stride)) {
            int ref = *(base + j * stride);
            if (cur > prev && ref < prev) {
                j = prefix[j - 1] / 2;
            } else {
                j = prefix[j - 1];
            }
        }

        if (cur == *(base + j * stride)) {
            j++;
        }
        prefix[i] = j;

        int delta = cur - prev;
        if (delta > 0) {
            trend[i] = trend[i - 1] + 1;
        } else if (delta < 0) {
            trend[i] = trend[i - 1] - 1;
        } else {
            trend[i] = trend[i - 1];
        }

        if ((j & 1) == 0 && j > 0 && delta != 0) {
            trend[i] += (delta > 0) ? 1 : -1;
        }

        score += (long long)(j + 1) * (delta >= 0 ? delta : -delta);
        i++;
    }

    for (int k = 0; k < n; k += 2) {
        score += (long long)trend[k] * (prefix[k] + 1);
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_stepwise_match_profile(const int *x, int n, int stride, int *prefix, int *trend)
{
    if (x == 0 || prefix == 0 || trend == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int *base = x;
    prefix[0] = 0;
    trend[0] = 0;
    long long score = 0;

    int xs[n];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(xs + idx, vx, vl);
        idx += (int)vl;
    }

    int i = 1;
    while (i < n) {
        int prev = xs[i - 1];
        int cur = xs[i];
        int j = prefix[i - 1];

        while (j > 0 && cur != xs[j]) {
            int ref = xs[j];
            if (cur > prev && ref < prev) {
                j = prefix[j - 1] / 2;
            } else {
                j = prefix[j - 1];
            }
        }

        if (cur == xs[j]) {
            j++;
        }
        prefix[i] = j;

        int delta = cur - prev;
        if (delta > 0) {
            trend[i] = trend[i - 1] + 1;
        } else if (delta < 0) {
            trend[i] = trend[i - 1] - 1;
        } else {
            trend[i] = trend[i - 1];
        }

        if ((j & 1) == 0 && j > 0 && delta != 0) {
            trend[i] += (delta > 0) ? 1 : -1;
        }

        score += (long long)(j + 1) * (delta >= 0 ? delta : -delta);
        i++;
    }

    {
        const int even_count = (n + 1) / 2;
        const ptrdiff_t even_stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)even_count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int e = 0;
        while (e < even_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(even_count - e));

            const int *tp = trend + 2 * (ptrdiff_t)e;
            const int *pp = prefix + 2 * (ptrdiff_t)e;
            vint32m1_t vt = __riscv_vlse32_v_i32m1(tp, even_stride_bytes, vl);
            vint32m1_t vp = __riscv_vlse32_v_i32m1(pp, even_stride_bytes, vl);
            vp = __riscv_vadd_vx_i32m1(vp, 1, vl);

            size_t vl64 = __riscv_vsetvl_e64m2(vl);
            vint64m2_t vt64 = __riscv_vwadd_vx_i64m2(vt, 0, vl64);
            vint64m2_t vp64 = __riscv_vwadd_vx_i64m2(vp, 0, vl64);
            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vt64, vp64, vl64);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl64);

            e += (int)vl;
        }

        int64_t lanes[vlmax];
        __riscv_vse64_v_i64m2(lanes, vacc, vlmax);

        long long add = 0;
        for (size_t i_lane = 0; i_lane < vlmax; ++i_lane) {
            add += (long long)lanes[i_lane];
        }
        score += add;
    }

    return score;
}
