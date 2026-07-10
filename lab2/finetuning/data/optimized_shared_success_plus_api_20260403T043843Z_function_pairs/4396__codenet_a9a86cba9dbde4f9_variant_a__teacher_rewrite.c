/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4396
 * Dataset record id: teacher::codenet_a9a86cba9dbde4f9_variant_a::grounded_direct_v1
 * sample_id: codenet_a9a86cba9dbde4f9_variant_a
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
int collect_strided_topk(const int *input, int n, int stride, int bias, int *top_idx, int *top_score, int k) {
    if (!input || !top_idx || !top_score || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    for (int i = 0; i < k; ++i) {
        top_idx[i] = -1;
        top_score[i] = 0;
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        const int *p = input + i;
        int score = *p - bias;
        total += score;

        if (score <= 0) {
            continue;
        }

        int pos = -1;
        for (int j = 0; j < k; ++j) {
            if (top_idx[j] == -1 || score > top_score[j] || (score == top_score[j] && i < top_idx[j])) {
                pos = j;
                break;
            }
        }

        if (pos >= 0) {
            for (int j = k - 1; j > pos; --j) {
                top_idx[j] = top_idx[j - 1];
                top_score[j] = top_score[j - 1];
            }
            top_idx[pos] = i;
            top_score[pos] = score;
        }
    }

    for (int i = 1; i < k; ++i) {
        if (top_idx[i - 1] >= 0 && top_idx[i] >= 0) {
            int gap = top_idx[i] - top_idx[i - 1];
            if (gap < 2 * stride) {
                top_score[i] -= (2 * stride - gap);
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_topk(const int *input, int n, int stride, int bias, int *top_idx, int *top_score, int k)
{
    if (!input || !top_idx || !top_score || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    for (int i = 0; i < k; ++i) {
        top_idx[i] = -1;
        top_score[i] = 0;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero_all = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero_all;

    for (int base = 0; base < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - base));
        const int32_t *src = (const int32_t *)(input + base * stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src, byte_stride, vl);
        vint32m1_t vscore = __riscv_vsub_vx_i32m1(vs, bias, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vscore, vl);
        base += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_all, vlmax);
    int32_t total32 = 0;
    __riscv_vse32_v_i32m1(&total32, vsum, 1);
    int total = (int)total32;

    for (int i = 0; i < n; i += stride) {
        int score = input[i] - bias;

        if (score <= 0) {
            continue;
        }

        int pos = -1;
        for (int j = 0; j < k; ++j) {
            if (top_idx[j] == -1 || score > top_score[j] || (score == top_score[j] && i < top_idx[j])) {
                pos = j;
                break;
            }
        }

        if (pos >= 0) {
            for (int j = k - 1; j > pos; --j) {
                top_idx[j] = top_idx[j - 1];
                top_score[j] = top_score[j - 1];
            }
            top_idx[pos] = i;
            top_score[pos] = score;
        }
    }

    for (int i = 1; i < k; ++i) {
        if (top_idx[i - 1] >= 0 && top_idx[i] >= 0) {
            int gap = top_idx[i] - top_idx[i - 1];
            if (gap < 2 * stride) {
                top_score[i] -= (2 * stride - gap);
            }
        }
    }

    return total;
}
