/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4553
 * Dataset record id: teacher::codenet_aff40151ffb1b50d_variant_a::grounded_direct_v1
 * sample_id: codenet_aff40151ffb1b50d_variant_a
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
int stabilize_strided_series(int *data, int n, int stride, int max_step, long long *metric)
{
    if (metric) {
        *metric = 0;
    }
    if (!data || n <= 1 || stride <= 0 || max_step < 0) {
        return 0;
    }

    int changed = 1;
    int passes = 0;
    long long total_adjust = 0;

    while (changed && passes < n) {
        changed = 0;

        for (int i = stride; i < n; ++i) {
            int prev = data[i - stride];
            int cur = data[i];
            int upper = prev + max_step;
            int lower = prev - max_step;

            if (cur > upper) {
                total_adjust += (long long)(cur - upper);
                data[i] = upper;
                changed = 1;
            } else if (cur < lower) {
                total_adjust += (long long)(lower - cur);
                data[i] = lower;
                changed = 1;
            }
        }

        for (int i = n - stride - 1; i >= 0; --i) {
            int next = data[i + stride];
            int cur = data[i];
            int upper = next + max_step;
            int lower = next - max_step;

            if (cur > upper) {
                total_adjust += (long long)(cur - upper);
                data[i] = upper;
                changed = 1;
            } else if (cur < lower) {
                total_adjust += (long long)(lower - cur);
                data[i] = lower;
                changed = 1;
            }
        }

        passes++;
    }

    long long strided_sum = 0;
    for (int i = 0; i < n; i += stride) {
        strided_sum += data[i];
    }

    if (metric) {
        *metric = total_adjust + strided_sum;
    }
    return passes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_strided_series(int *data, int n, int stride, int max_step, long long *metric)
{
    if (metric) {
        *metric = 0;
    }
    if (!data || n <= 1 || stride <= 0 || max_step < 0) {
        return 0;
    }

    int changed = 1;
    int passes = 0;
    long long total_adjust = 0;

    while (changed && passes < n) {
        changed = 0;

        for (int i = stride; i < n; ++i) {
            int prev = data[i - stride];
            int cur = data[i];
            int upper = prev + max_step;
            int lower = prev - max_step;

            if (cur > upper) {
                total_adjust += (long long)(cur - upper);
                data[i] = upper;
                changed = 1;
            } else if (cur < lower) {
                total_adjust += (long long)(lower - cur);
                data[i] = lower;
                changed = 1;
            }
        }

        for (int i = n - stride - 1; i >= 0; --i) {
            int next = data[i + stride];
            int cur = data[i];
            int upper = next + max_step;
            int lower = next - max_step;

            if (cur > upper) {
                total_adjust += (long long)(cur - upper);
                data[i] = upper;
                changed = 1;
            } else if (cur < lower) {
                total_adjust += (long long)(lower - cur);
                data[i] = lower;
                changed = 1;
            }
        }

        passes++;
    }

    long long strided_sum = 0;
    int count = (n + stride - 1) / stride;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n;) {
        int remain = (n - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

        vint32m1_t v = __riscv_vlse32_v_i32m1(data + i, byte_stride, vl);
        vint64m2_t vwide = __riscv_vsext_vf2_i64m2(v, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vwide, vl);
        i += (int)(vl * (size_t)stride);
    }

    vint64m1_t vreduce = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    strided_sum = __riscv_vmv_x_s_i64m1_i64(vreduce);

    if (metric) {
        *metric = total_adjust + strided_sum;
    }
    return passes;
}
