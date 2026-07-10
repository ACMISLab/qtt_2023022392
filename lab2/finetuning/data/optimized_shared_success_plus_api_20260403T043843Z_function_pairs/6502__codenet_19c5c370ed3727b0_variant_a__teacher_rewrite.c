/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6502
 * Dataset record id: teacher::codenet_19c5c370ed3727b0_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19c5c370ed3727b0_variant_a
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
long long build_stride_border_score(const int *data, int n, int stride, int tolerance, int *border) {
    if (data == 0 || border == 0 || n <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    border[0] = 0;
    long long score = 0;

    for (int i = 1; i < n; ++i) {
        int current = *(data + i * stride);
        int j = border[i - 1];

        while (j > 0) {
            long long diff = (long long)current - (long long)*(data + j * stride);
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= (long long)tolerance) {
                break;
            }
            j = border[j - 1];
        }

        long long final_diff = (long long)current - (long long)*(data + j * stride);
        if (final_diff < 0) {
            final_diff = -final_diff;
        }

        if (final_diff <= (long long)tolerance) {
            ++j;
            score += (long long)tolerance - final_diff;
        } else {
            score -= final_diff - (long long)tolerance;
        }

        border[i] = j;

        if (border[i] > border[i - 1]) {
            score += 1;
        } else if (border[i] < border[i - 1]) {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_stride_border_score(const int *data, int n, int stride, int tolerance, int *border)
{
    if (data == 0 || border == 0 || n <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    int sampled[n];
    int64_t delta[n];
    ptrdiff_t src_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t v = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)idx * (ptrdiff_t)stride, src_byte_stride, vl);
        __riscv_vse32_v_i32m1(sampled + idx, v, vl);
        idx += (int)vl;
    }

    border[0] = 0;
    delta[0] = 0;
    {
        const long long tol64 = (long long)tolerance;

        for (int i = 1; i < n; ++i) {
            int current = sampled[i];
            int j = border[i - 1];

            while (j > 0) {
                long long diff = (long long)current - (long long)sampled[j];
                if (diff < 0) {
                    diff = -diff;
                }
                if (diff <= tol64) {
                    break;
                }
                j = border[j - 1];
            }

            long long final_diff = (long long)current - (long long)sampled[j];
            long long step = 0;
            if (final_diff < 0) {
                final_diff = -final_diff;
            }

            if (final_diff <= tol64) {
                ++j;
                step += tol64 - final_diff;
            } else {
                step -= final_diff - tol64;
            }

            border[i] = j;

            if (border[i] > border[i - 1]) {
                step += 1;
            } else if (border[i] < border[i - 1]) {
                step -= 1;
            }

            delta[i] = (int64_t)step;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int idx = 1; idx < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - idx));
        vint64m1_t v = __riscv_vle64_v_i64m1(delta + idx, vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
        idx += (int)vl;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vsum, v0, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
