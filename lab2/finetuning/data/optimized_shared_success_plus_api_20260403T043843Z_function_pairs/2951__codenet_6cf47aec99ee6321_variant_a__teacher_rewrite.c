/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2951
 * Dataset record id: teacher::codenet_6cf47aec99ee6321_variant_a::grounded_direct_v1
 * sample_id: codenet_6cf47aec99ee6321_variant_a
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
int collect_unique_transitions(
    const int *state_rule_offset,
    const int *state_rule_count,
    const int *rule_cond,
    const int *rule_target,
    const int *rule_cost,
    int state_count,
    int input_symbol,
    int *out_target,
    int *out_best_cost,
    int out_capacity,
    int *out_cost_sum)
{
    if (!state_rule_offset || !state_rule_count || !rule_cond || !rule_target ||
        !rule_cost || !out_target || !out_best_cost || state_count <= 0 || out_capacity <= 0) {
        if (out_cost_sum) {
            *out_cost_sum = 0;
        }
        return 0;
    }

    int out_count = 0;

    for (int s = 0; s < state_count; ++s) {
        int begin = state_rule_offset[s];
        int count = state_rule_count[s];
        if (count <= 0) {
            continue;
        }

        const int *cond_ptr = rule_cond + begin;
        const int *target_ptr = rule_target + begin;
        const int *cost_ptr = rule_cost + begin;

        for (int j = 0; j < count; ++j) {
            if (cond_ptr[j] != input_symbol) {
                continue;
            }

            int t = target_ptr[j];
            int c = cost_ptr[j];
            int pos = -1;

            for (int k = 0; k < out_count; ++k) {
                if (out_target[k] == t) {
                    pos = k;
                    break;
                }
            }

            if (pos >= 0) {
                if (c < out_best_cost[pos]) {
                    out_best_cost[pos] = c;
                }
            } else if (out_count < out_capacity) {
                out_target[out_count] = t;
                out_best_cost[out_count] = c;
                ++out_count;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < out_count; ++i) {
        sum += out_best_cost[i];
    }

    if (out_cost_sum) {
        *out_cost_sum = sum;
    }

    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_unique_transitions(
    const int *state_rule_offset,
    const int *state_rule_count,
    const int *rule_cond,
    const int *rule_target,
    const int *rule_cost,
    int state_count,
    int input_symbol,
    int *out_target,
    int *out_best_cost,
    int out_capacity,
    int *out_cost_sum)
{
    if (!state_rule_offset || !state_rule_count || !rule_cond || !rule_target ||
        !rule_cost || !out_target || !out_best_cost || state_count <= 0 ||
        out_capacity <= 0) {
        if (out_cost_sum) {
            *out_cost_sum = 0;
        }
        return 0;
    }

    int out_count = 0;

    for (int s = 0; s < state_count; ++s) {
        int begin = state_rule_offset[s];
        int count = state_rule_count[s];
        if (count <= 0) {
            continue;
        }

        const int *cond_ptr = rule_cond + begin;
        const int *target_ptr = rule_target + begin;
        const int *cost_ptr = rule_cost + begin;

        for (int j = 0; j < count; ++j) {
            if (cond_ptr[j] != input_symbol) {
                continue;
            }

            int t = target_ptr[j];
            int c = cost_ptr[j];
            int pos = -1;

            for (int k = 0; k < out_count; ++k) {
                if (out_target[k] == t) {
                    pos = k;
                    break;
                }
            }

            if (pos >= 0) {
                if (c < out_best_cost[pos]) {
                    out_best_cost[pos] = c;
                }
            } else if (out_count < out_capacity) {
                out_target[out_count] = t;
                out_best_cost[out_count] = c;
                ++out_count;
            }
        }
    }

    int sum = 0;
    if (out_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)out_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        int out_count_vlmax = (int)vlmax;
        for (; i + out_count_vlmax <= out_count; i += out_count_vlmax) {
            vint32m1_t vcost = __riscv_vle32_v_i32m1(out_best_cost + i, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcost, vlmax);
        }
        if (i < out_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_count - i));
            vint32m1_t vcost = __riscv_vle32_v_i32m1(out_best_cost + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcost, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t tmp[1];
        size_t vl_one = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(tmp, vred, vl_one);
        sum = (int)tmp[0];
    }

    if (out_cost_sum) {
        *out_cost_sum = sum;
    }

    return out_count;
}
