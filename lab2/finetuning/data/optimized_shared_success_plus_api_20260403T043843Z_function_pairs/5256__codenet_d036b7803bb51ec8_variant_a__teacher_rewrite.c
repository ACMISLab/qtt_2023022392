/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5256
 * Dataset record id: teacher::codenet_d036b7803bb51ec8_variant_a::grounded_direct_v1
 * sample_id: codenet_d036b7803bb51ec8_variant_a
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
int choose_strided_turning_point(const int *a, int n, int stride, int min_gain)
{
    if (a == 0 || n <= 2 || stride <= 0) {
        return -1;
    }
    if (stride >= n) {
        stride = 1;
    }

    long long variation_sum = 0;
    int sample_count = 0;
    int i = stride;
    while (i < n) {
        int delta = a[i] - a[i - stride];
        if (delta < 0) {
            delta = -delta;
        }
        variation_sum += delta;
        sample_count++;
        i += stride;
    }

    if (sample_count == 0) {
        return -1;
    }

    int adaptive_gate = (int)(variation_sum / sample_count);
    if (adaptive_gate < min_gain) {
        adaptive_gate = min_gain;
    }

    int best_index = -1;
    int best_score = 0;
    i = stride;
    while (i + stride < n) {
        int rise = a[i] - a[i - stride];
        int fall = a[i] - a[i + stride];
        int score = 0;

        if (rise > 0) {
            score += rise;
        }
        if (fall > 0) {
            score += fall;
        }

        if (score >= adaptive_gate) {
            int j = i - stride;
            int local_variation = 0;
            while (j >= 0 && j >= i - 3 * stride) {
                int d = a[j + stride] - a[j];
                if (d < 0) {
                    d = -d;
                }
                local_variation += d;
                j -= stride;
            }
            score += local_variation / 2;

            if (score > best_score) {
                best_score = score;
                best_index = i;
            }
        }

        i += stride;
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_strided_turning_point(const int *a, int n, int stride, int min_gain)
{
    if (a == 0 || n <= 2 || stride <= 0) {
        return -1;
    }
    if (stride >= n) {
        stride = 1;
    }

    const int sample_count = (n - 1) / stride;
    if (sample_count == 0) {
        return -1;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int processed = 0;
    while (processed < sample_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - processed));
        const int *prev_ptr = a + (ptrdiff_t)processed * (ptrdiff_t)stride;
        const int *curr_ptr = prev_ptr + stride;

        const vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_ptr, byte_stride, vl);
        const vint32m1_t vcurr = __riscv_vlse32_v_i32m1(curr_ptr, byte_stride, vl);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero32, vdiff, vl);
        const vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vabs, 0, vl), vl);

        processed += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    const long long variation_sum =
        __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));

    int adaptive_gate = (int)(variation_sum / sample_count);
    if (adaptive_gate < min_gain) {
        adaptive_gate = min_gain;
    }

    int best_index = -1;
    int best_score = 0;

    int i = stride;
    while (i + stride < n) {
        int rise = a[i] - a[i - stride];
        int fall = a[i] - a[i + stride];
        int score = 0;

        if (rise > 0) {
            score += rise;
        }
        if (fall > 0) {
            score += fall;
        }

        if (score >= adaptive_gate) {
            int j = i - stride;
            int local_variation = 0;
            while (j >= 0 && j >= i - 3 * stride) {
                int d = a[j + stride] - a[j];
                if (d < 0) {
                    d = -d;
                }
                local_variation += d;
                j -= stride;
            }
            score += local_variation / 2;

            if (score > best_score) {
                best_score = score;
                best_index = i;
            }
        }

        i += stride;
    }

    return best_index;
}
