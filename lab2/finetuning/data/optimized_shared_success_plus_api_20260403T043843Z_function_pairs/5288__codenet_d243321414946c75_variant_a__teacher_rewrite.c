/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5288
 * Dataset record id: teacher::codenet_d243321414946c75_variant_a::grounded_direct_v1
 * sample_id: codenet_d243321414946c75_variant_a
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
long long compute_strided_span_score(const int *data, int n, int stride, int *span, int *mono_stack) {
    if (!data || !span || !mono_stack || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int top = -1;
    long long score = 0;

    while (i < n) {
        int cur = data[i * stride];

        while (top >= 0) {
            int prev_idx = mono_stack[top];
            if (data[prev_idx * stride] > cur) {
                break;
            }
            top--;
        }

        int left = (top >= 0) ? mono_stack[top] : -1;
        span[i] = i - left;
        mono_stack[++top] = i;

        if (i > 0 && cur > data[(i - 1) * stride]) {
            score += (long long)(cur - data[(i - 1) * stride]) * span[i];
        } else {
            score += span[i];
        }

        if (score < 0) {
            score = 0;
        }

        i++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compute_strided_span_score(const int *data, int n, int stride, int *span, int *mono_stack)
{
    if (!data || !span || !mono_stack || n <= 0 || stride <= 0) {
        return 0;
    }

    int top = -1;

    for (int i = 0; i < n; ++i) {
        int cur = data[(ptrdiff_t)i * (ptrdiff_t)stride];

        while (top >= 0) {
            int prev_idx = mono_stack[top];
            if (data[(ptrdiff_t)prev_idx * (ptrdiff_t)stride] > cur) {
                break;
            }
            top--;
        }

        int left = (top >= 0) ? mono_stack[top] : -1;
        span[i] = i - left;
        mono_stack[++top] = i;
    }

    long long score = (long long)span[0];
    if (n == 1) {
        return score;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int step = (int)vlmax;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 1;
    if (step > 0) {
        int vec_end = n - ((n - i) % step);
        for (; i < vec_end; i += step) {
            const int *cur_ptr = data + (ptrdiff_t)i * (ptrdiff_t)stride;
            const int *prev_ptr = data + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride;

            vint32m1_t vcur = __riscv_vlse32_v_i32m1(cur_ptr, byte_stride, vlmax);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_ptr, byte_stride, vlmax);
            vint32m1_t vspan32 = __riscv_vle32_v_i32m1(span + i, vlmax);

            vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vcur, vprev, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vlmax);

            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdiff, vspan32, vlmax);
            vint64m2_t vspan64 = __riscv_vwadd_vx_i64m2(vspan32, 0, vlmax);
            vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vspan64, vprod, m, vlmax);

            vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vlmax);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        score += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    for (; i < n; ++i) {
        int cur = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        int prev = data[(ptrdiff_t)(i - 1) * (ptrdiff_t)stride];
        if (cur > prev) {
            score += (long long)(cur - prev) * (long long)span[i];
        } else {
            score += (long long)span[i];
        }
        if (score < 0) {
            score = 0;
        }
    }

    if (score < 0) {
        score = 0;
    }
    return score;
}
