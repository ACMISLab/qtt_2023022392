/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0577
 * Dataset record id: teacher::codenet_3c96c1b5f8885721_variant_a::whitelist_strict_v1
 * sample_id: codenet_3c96c1b5f8885721_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int build_strided_frontier(
    const int *current_states,
    int cs_count,
    const int *rule_offsets,
    const int *rule_counts,
    const int *rule_conds,
    const int *rule_targets,
    const float *rule_weights,
    int input_symbol,
    int *next_states,
    float *next_scores,
    int max_next_states,
    int reduction_stride,
    float *reduced_score)
{
    int next_count = 0;
    if (reduced_score) {
        *reduced_score = 0.0f;
    }
    if (cs_count <= 0 || max_next_states <= 0) {
        return 0;
    }

    for (int i = cs_count - 1; i >= 0; --i) {
        int state = current_states[i];
        int base = rule_offsets[state];
        int count = rule_counts[state];

        for (int j = 0; j < count; ++j) {
            int ridx = base + j;
            if (rule_conds[ridx] != input_symbol) {
                continue;
            }

            int target = rule_targets[ridx];
            float score = rule_weights ? rule_weights[ridx] : 1.0f;

            int found = -1;
            for (int k = 0; k < next_count; ++k) {
                if (next_states[k] == target) {
                    found = k;
                    break;
                }
            }

            if (found >= 0) {
                if (score > next_scores[found]) {
                    next_scores[found] = score;
                }
            } else if (next_count < max_next_states) {
                next_states[next_count] = target;
                next_scores[next_count] = score;
                ++next_count;
            }
        }
    }

    int step = reduction_stride > 0 ? reduction_stride : 1;
    float acc = 0.0f;
    for (int i = 0; i < next_count; i += step) {
        if (next_scores[i] > 0.0f) {
            acc += next_scores[i];
        }
    }

    if (reduced_score) {
        *reduced_score = acc;
    }
    return next_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_frontier(const int *current_states, int cs_count, const int *rule_offsets, const int *rule_counts, const int *rule_conds, const int *rule_targets, const float *rule_weights, int input_symbol, int *next_states, float *next_scores, int max_next_states, int reduction_stride, float *reduced_score)
{
    int next_count = 0;
    if (reduced_score) {
        *reduced_score = 0.0f;
    }
    if (cs_count <= 0 || max_next_states <= 0) {
        return 0;
    }

    for (int i = cs_count - 1; i >= 0; --i) {
        int state = current_states[i];
        int base = rule_offsets[state];
        int count = rule_counts[state];

        for (int j = 0; j < count; ++j) {
            int ridx = base + j;
            if (rule_conds[ridx] != input_symbol) {
                continue;
            }

            int target = rule_targets[ridx];
            float score = rule_weights ? rule_weights[ridx] : 1.0f;

            int found = -1;
            for (int k = 0; k < next_count; ++k) {
                if (next_states[k] == target) {
                    found = k;
                    break;
                }
            }

            if (found >= 0) {
                if (score > next_scores[found]) {
                    next_scores[found] = score;
                }
            } else if (next_count < max_next_states) {
                next_states[next_count] = target;
                next_scores[next_count] = score;
                ++next_count;
            }
        }
    }

    int step = reduction_stride > 0 ? reduction_stride : 1;
    float acc = 0.0f;

    if (next_count > 0) {
        long byte_stride = (long)step * (long)sizeof(float);
        float zero_init[1] = {0.0f};
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        vfloat32m1_t vzero = __riscv_vle32_v_f32m1(zero_init, vl1);

        int i = 0;
        while (i < next_count) {
            int remaining = ((next_count - 1 - i) / step) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vfloat32m1_t v = (step == 1) ? __riscv_vle32_v_f32m1(next_scores + i, vl)
                                         : __riscv_vlse32_v_f32m1(next_scores + i, byte_stride, vl);
            vfloat32m1_t vpos = __riscv_vfmax_vf_f32m1(v, 0.0f, vl);
            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vpos, vzero, vl);

            float sum_out[1];
            __riscv_vse32_v_f32m1(sum_out, vred, vl1);
            acc += sum_out[0];

            i += (int)(vl * (size_t)step);
        }
    }

    if (reduced_score) {
        *reduced_score = acc;
    }
    return next_count;
}
