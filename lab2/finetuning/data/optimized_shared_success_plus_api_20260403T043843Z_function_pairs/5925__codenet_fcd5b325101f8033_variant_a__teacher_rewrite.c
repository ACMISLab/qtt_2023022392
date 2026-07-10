/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5925
 * Dataset record id: teacher::codenet_fcd5b325101f8033_variant_a::grounded_direct_v1
 * sample_id: codenet_fcd5b325101f8033_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_strided_activation_score(const int *src, int n, int stride, int threshold, int *state)
{
    if (n <= 0 || stride <= 0 || src == 0 || state == 0) {
        return 0;
    }

    int score = 0;
    int hot_run = 0;

    for (int i = 0; i < n; ++i) {
        state[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        int x = *(src + i * stride);
        if (x >= threshold) {
            ++hot_run;
            state[i] += hot_run;
            score += x * state[i];
        } else {
            hot_run = 0;
            if (x >= 0) {
                score += x;
            } else {
                score -= x;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_strided_activation_score(const int *src, int n, int stride, int threshold, int *state)
{
    if (n <= 0 || stride <= 0 || src == 0 || state == 0) {
        return 0;
    }

    int score = 0;
    int hot_run = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), vone, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int x = *(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        if (x >= threshold) {
            ++hot_run;
            state[i] += hot_run;
            score += x * state[i];
        } else {
            hot_run = 0;
            if (x >= 0) {
                score += x;
            } else {
                score -= x;
            }
        }
    }

    return score;
}
