/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6470
 * Dataset record id: teacher::codenet_164429db36e32591_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_164429db36e32591_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int enforce_stride_monotone(int *data, int n, int stride, int max_passes, int step_limit, long long *sum_out) {
    if (data == 0 || n <= 0 || stride <= 0 || max_passes <= 0 || step_limit <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int updates = 0;
    int pass = 0;
    while (pass < max_passes) {
        int changed = 0;
        int i;
        for (i = stride; i < n; i += stride) {
            int *prev = data + (i - stride);
            int *cur = data + i;

            if (*cur > *prev) {
                int diff = *cur - *prev;
                int cut = diff > step_limit ? step_limit : diff;
                *cur -= cut;
                changed = 1;
                updates++;
            } else if ((*prev - *cur) > (step_limit * 2) && (i + stride) < n) {
                int *next = data + (i + stride);
                int lifted = (*prev + *next) / 2;
                if (lifted > *cur) {
                    *cur = lifted;
                    changed = 1;
                    updates++;
                }
            }
        }

        if (!changed) {
            break;
        }
        pass++;
    }

    long long total = 0;
    int k;
    for (k = 0; k < n; ++k) {
        total += data[k];
    }

    if (sum_out) {
        *sum_out = total;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enforce_stride_monotone(int *data, int n, int stride, int max_passes, int step_limit, long long *sum_out)
{
    if (data == 0 || n <= 0 || stride <= 0 || max_passes <= 0 || step_limit <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int updates = 0;
    int pass = 0;
    int step2 = step_limit * 2;

    while (pass < max_passes) {
        int changed = 0;
        for (int i = stride; i < n; i += stride) {
            int *prev = data + (i - stride);
            int *cur = data + i;

            if (*cur > *prev) {
                int diff = *cur - *prev;
                int cut = diff > step_limit ? step_limit : diff;
                *cur -= cut;
                changed = 1;
                updates++;
            } else if ((*prev - *cur) > step2 && (i + stride) < n) {
                int *next = data + (i + stride);
                int lifted = (*prev + *next) / 2;
                if (lifted > *cur) {
                    *cur = lifted;
                    changed = 1;
                    updates++;
                }
            }
        }

        if (!changed) {
            break;
        }
        pass++;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t v = __riscv_vle32_v_i32m1(data + k, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);
        k += (int)vl;
    }

    vint64m1_t init = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, init, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, red, 1);

    if (sum_out) {
        *sum_out = (long long)sum64;
    }
    return updates;
}
