/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6292
 * Dataset record id: teacher::codenet_fa0751f274917947_variant_a::whitelist_strict_v1
 * sample_id: codenet_fa0751f274917947_variant_a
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
long long smooth_stride_profile(int *values, int n, int stride, int max_step)
{
    if (values == 0 || n <= 0 || stride <= 0 || max_step < 0) {
        return 0;
    }

    long long adjustment = 0;

    for (int i = stride; i < n; ++i) {
        int base = values[i - stride];
        int cur = values[i];

        if (cur < base) {
            int d = base - cur;
            if (d > max_step) {
                d = max_step;
            }
            cur += d;
            values[i] = cur;
            adjustment += d;
        } else if (cur - base > max_step) {
            int d = cur - base - max_step;
            cur -= d;
            values[i] = cur;
            adjustment += d;
        }
    }

    long long weighted_sum = 0;
    for (int i = 0; i < n; ++i) {
        weighted_sum += (long long)values[i] * (long long)((i % stride) + 1);
    }

    return weighted_sum - adjustment;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_stride_profile(int *values, int n, int stride, int max_step)
{
    if (values == 0 || n <= 0 || stride <= 0 || max_step < 0) {
        return 0;
    }

    long long adjustment = 0;

    for (int i = stride; i < n; ++i) {
        int base = values[i - stride];
        int cur = values[i];

        if (cur < base) {
            int d = base - cur;
            if (d > max_step) {
                d = max_step;
            }
            cur += d;
            values[i] = cur;
            adjustment += (long long)d;
        } else if (cur - base > max_step) {
            int d = cur - base - max_step;
            cur -= d;
            values[i] = cur;
            adjustment += (long long)d;
        }
    }

    long long weighted_sum = 0;
    int s = stride;
    int nn = n;
    for (int r = 0; r < s && r < nn; ++r) {
        int count = (nn - r + s - 1) / s;
        int idx = 0;

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        while (idx < count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(count - idx));
            int64_t buf[vl];
            for (size_t k = 0; k < vl; ++k) {
                int i = r + (idx + (int)k) * s;
                buf[k] = (int64_t)values[i];
            }

            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)buf, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);

            idx += (int)vl;
        }

        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, acc0, vlmax);
        int64_t sum_r = 0;
        __riscv_vse64_v_i64m1(&sum_r, red, 1);
        weighted_sum += sum_r * (long long)(r + 1);
    }

    return weighted_sum - adjustment;
}
