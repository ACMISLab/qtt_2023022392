/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7296
 * Dataset record id: teacher::codenet_a5a7eb960ecaac76_variant_a::grounded_direct_v1
 * sample_id: codenet_a5a7eb960ecaac76_variant_a
 * split: test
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
int compute_trimmed_strided_score(const int *samples, int length, int stride, int threshold, int *suffix_score) {
    if (!samples || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int end = length - 1;
    while (end >= 0 && samples[end] == 0) {
        if (suffix_score) {
            suffix_score[end] = 0;
        }
        end--;
    }

    if (end < 0) {
        return 0;
    }

    int score = 0;
    int running_sum = 0;

    for (int i = end; i >= 0; --i) {
        int value = samples[i];
        running_sum += value;

        if (((end - i) % stride) == 0) {
            if (value >= threshold) {
                score += running_sum;
            } else {
                score -= (threshold - value);
            }
        } else if (value > 0) {
            score += value;
        } else {
            score += value / 2;
        }

        if (suffix_score) {
            *(suffix_score + i) = score;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_trimmed_strided_score(const int *samples, int length, int stride, int threshold, int *suffix_score)
{
    if (!samples || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int end = length - 1;
    if (suffix_score) {
        while (end >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end + 1));
            vint32m1_t v = __riscv_vlse32_v_i32m1(samples + end, -(long)sizeof(int), vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            long first = __riscv_vfirst_m_b32(mnz, vl);
            if (first < 0) {
                for (size_t lane = 0; lane < vl; ++lane) {
                    suffix_score[end - (int)lane] = 0;
                }
                end -= (int)vl;
                continue;
            }

            for (long lane = 0; lane < first; ++lane) {
                suffix_score[end - (int)lane] = 0;
            }
            end -= (int)first;
            break;
        }
    } else {
        while (end >= 0 && samples[end] == 0) {
            end--;
        }
    }

    if (end < 0) {
        return 0;
    }

    int score = 0;
    int running_sum = 0;
    int dist = 0;

    for (int i = end; i >= 0; --i) {
        int value = samples[i];
        running_sum += value;

        if ((dist % stride) == 0) {
            if (value >= threshold) {
                score += running_sum;
            } else {
                score -= (threshold - value);
            }
        } else if (value > 0) {
            score += value;
        } else {
            score += value / 2;
        }

        if (suffix_score) {
            suffix_score[i] = score;
        }
        dist++;
    }

    return score;
}
