/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6896
 * Dataset record id: teacher::codenet_7c1825940836a996_variant_a::grounded_direct_v1
 * sample_id: codenet_7c1825940836a996_variant_a
 * split: val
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
int stride_guided_reduce(const int *arr, int n, int target, int stride, int *score_trace)
{
    int i = 0;
    int t = 0;
    int score = 0;
    int found = -1;

    if (!arr || !score_trace || n <= 0) {
        return -1;
    }
    if (stride < 1) {
        stride = 1;
    }

    while (i < n && t < n) {
        int v = *(arr + i);

        if (v == target) {
            score += v;
            *(score_trace + t) = score;
            found = i;
            t++;
            break;
        } else if (v < target) {
            score += target - v;
            *(score_trace + t) = score;
            i += stride;
        } else {
            score -= v - target;
            *(score_trace + t) = score;
            i += 1;
        }

        t++;
    }

    while (t < n) {
        *(score_trace + t) = score;
        t++;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_guided_reduce(const int *arr, int n, int target, int stride,
                         int *score_trace)
{
    int i = 0;
    int t = 0;
    int score = 0;
    int found = -1;

    if (!arr || !score_trace || n <= 0) {
        return -1;
    }
    if (stride < 1) {
        stride = 1;
    }

    while (i < n && t < n) {
        int v = arr[i];

        if (v == target) {
            score += v;
            score_trace[t++] = score;
            found = i;
            break;
        } else if (v < target) {
            score += target - v;
            score_trace[t] = score;
            i += stride;
        } else {
            score -= v - target;
            score_trace[t] = score;
            i += 1;
        }

        t++;
    }

    while (t < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - t));
        vint32m8_t v_score = __riscv_vmv_v_x_i32m8(score, vl);
        __riscv_vse32_v_i32m8(score_trace + t, v_score, vl);
        t += (int)vl;
    }

    return found;
}
