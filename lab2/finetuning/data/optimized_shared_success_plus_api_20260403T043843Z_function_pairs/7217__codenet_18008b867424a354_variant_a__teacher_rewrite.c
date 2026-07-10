/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7217
 * Dataset record id: teacher::codenet_18008b867424a354_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18008b867424a354_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int build_weighted_stride_trail(const int *seq, const float *gain, int length, int stride, int alphabet, int max_nodes, int *next_table, int *hit_count, float *peak_gain, int *node_count)
{
    if (!seq || !next_table || !hit_count || !peak_gain || !node_count || length <= 0 || alphabet <= 0 || max_nodes <= 0) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int node = 0;
    float carry = 0.0f;

    for (int i = 0; i < length; i += stride) {
        int symbol = seq[i];
        if (symbol < 0 || symbol >= alphabet) {
            continue;
        }

        int slot = node * alphabet + symbol;
        int child = next_table[slot];

        if (child < 0) {
            if (*node_count >= max_nodes) {
                break;
            }

            child = *node_count;
            *node_count += 1;
            next_table[slot] = child;
            hit_count[child] = 0;
            peak_gain[child] = 0.0f;

            for (int j = 0; j < alphabet; ++j) {
                next_table[child * alphabet + j] = -1;
            }
        }

        hit_count[child] += 1;

        float w = gain ? gain[i] : 1.0f;
        if (w > peak_gain[child]) {
            peak_gain[child] = w;
        } else {
            carry += 0.5f * w;
        }

        carry += w;
        node = child;
    }

    if (node > 0) {
        peak_gain[node] += 0.01f * carry;
    }

    return node;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_weighted_stride_trail(const int *seq, const float *gain, int length, int stride, int alphabet, int max_nodes, int *next_table, int *hit_count, float *peak_gain, int *node_count)
{
    if (!seq || !next_table || !hit_count || !peak_gain || !node_count || length <= 0 || alphabet <= 0 || max_nodes <= 0) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int node = 0;
    float carry = 0.0f;

    for (int i = 0; i < length; i += stride) {
        int symbol = seq[i];
        if (symbol < 0 || symbol >= alphabet) {
            continue;
        }

        int slot = node * alphabet + symbol;
        int child = next_table[slot];

        if (child < 0) {
            if (*node_count >= max_nodes) {
                break;
            }

            child = *node_count;
            *node_count += 1;
            next_table[slot] = child;
            hit_count[child] = 0;
            peak_gain[child] = 0.0f;

            int *row = next_table + child * alphabet;
            for (int j = 0; j < alphabet; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(alphabet - j));
                vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1(row + j, v, vl);
                j += (int)vl;
            }
        }

        hit_count[child] += 1;

        float w = gain ? gain[i] : 1.0f;
        if (w > peak_gain[child]) {
            peak_gain[child] = w;
        } else {
            carry += 0.5f * w;
        }

        carry += w;
        node = child;
    }

    if (node > 0) {
        peak_gain[node] += 0.01f * carry;
    }

    return node;
}
