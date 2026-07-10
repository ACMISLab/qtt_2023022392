/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4662
 * Dataset record id: teacher::codenet_b48491c14053c43d_variant_a::grounded_direct_v1
 * sample_id: codenet_b48491c14053c43d_variant_a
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
int optimize_strided_assignment(const int *score_table,
                               unsigned int depth_count,
                               unsigned int option_count,
                               int max_jump,
                               int *best_choice)
{
    if (!score_table || !best_choice || depth_count == 0 || option_count == 0 || depth_count > 64) {
        return 0;
    }

    if (max_jump < 0) {
        max_jump = 0;
    }

    int current[64];
    unsigned int next_idx[64];
    int partial_sum[65];
    int layer_max[64];
    int suffix_max[65];

    for (unsigned int d = 0; d < depth_count; ++d) {
        const int *row = score_table + d * option_count;
        int best = row[0];
        for (unsigned int i = 1; i < option_count; ++i) {
            if (row[i] > best) {
                best = row[i];
            }
        }
        layer_max[d] = best;
        next_idx[d] = 0;
    }

    suffix_max[depth_count] = 0;
    for (unsigned int d = depth_count; d > 0; --d) {
        suffix_max[d - 1] = suffix_max[d] + layer_max[d - 1];
    }

    partial_sum[0] = 0;
    int best_total = -2147483647 - 1;
    unsigned int depth = 0;

    while (1) {
        if (depth == depth_count) {
            int total = partial_sum[depth];
            if (total > best_total) {
                best_total = total;
                for (unsigned int k = 0; k < depth_count; ++k) {
                    best_choice[k] = current[k];
                }
            }
            --depth;
            ++next_idx[depth];
            continue;
        }

        if (next_idx[depth] >= option_count) {
            next_idx[depth] = 0;
            if (depth == 0) {
                break;
            }
            --depth;
            ++next_idx[depth];
            continue;
        }

        int candidate = (int)next_idx[depth];
        if (depth > 0) {
            int gap = candidate - current[depth - 1];
            if (gap < 0) {
                gap = -gap;
            }
            if (gap > max_jump) {
                ++next_idx[depth];
                continue;
            }
        }

        const int *row = score_table + depth * option_count;
        int value = row[next_idx[depth]];
        int optimistic = partial_sum[depth] + value + suffix_max[depth + 1];
        if (optimistic <= best_total) {
            ++next_idx[depth];
            continue;
        }

        current[depth] = candidate;
        partial_sum[depth + 1] = partial_sum[depth] + value;
        ++depth;
        if (depth < depth_count) {
            next_idx[depth] = 0;
        }
    }

    return best_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int optimize_strided_assignment(const int *score_table, unsigned int depth_count, unsigned int option_count, int max_jump, int *best_choice)
{
    if (!score_table || !best_choice || depth_count == 0 || option_count == 0 || depth_count > 64) {
        return 0;
    }

    if (max_jump < 0) {
        max_jump = 0;
    }

    int current[64];
    unsigned int next_idx[64];
    int partial_sum[65];
    int layer_max[64];
    int suffix_max[65];

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vneg_inf = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);

    for (unsigned int d = 0; d < depth_count; ++d) {
        const int *row = score_table + d * option_count;

        vint32m1_t vmaxv = vneg_inf;
        unsigned int i = 0;
        while (i < option_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(option_count - i));
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
            vmaxv = __riscv_vmax_vv_i32m1_tu(vmaxv, vmaxv, vrow, vl);
            i += (unsigned int)vl;
        }

        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vneg_inf, vlmax);
        int best = __riscv_vmv_x_s_i32m1_i32(vred);

        layer_max[d] = best;
        next_idx[d] = 0;
    }

    suffix_max[depth_count] = 0;
    for (unsigned int d = depth_count; d > 0; --d) {
        suffix_max[d - 1] = suffix_max[d] + layer_max[d - 1];
    }

    partial_sum[0] = 0;
    int best_total = -2147483647 - 1;
    unsigned int depth = 0;

    while (1) {
        if (depth == depth_count) {
            int total = partial_sum[depth];
            if (total > best_total) {
                best_total = total;
                unsigned int k = 0;
                while (k < depth_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(depth_count - k));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(current + k), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(best_choice + k), vcur, vl);
                    k += (unsigned int)vl;
                }
            }
            --depth;
            ++next_idx[depth];
            continue;
        }

        if (next_idx[depth] >= option_count) {
            next_idx[depth] = 0;
            if (depth == 0) {
                break;
            }
            --depth;
            ++next_idx[depth];
            continue;
        }

        int candidate = (int)next_idx[depth];
        if (depth > 0) {
            int gap = candidate - current[depth - 1];
            if (gap < 0) {
                gap = -gap;
            }
            if (gap > max_jump) {
                ++next_idx[depth];
                continue;
            }
        }

        {
            const int *row = score_table + depth * option_count;
            int value = row[next_idx[depth]];
            int optimistic = partial_sum[depth] + value + suffix_max[depth + 1];
            if (optimistic <= best_total) {
                ++next_idx[depth];
                continue;
            }

            current[depth] = candidate;
            partial_sum[depth + 1] = partial_sum[depth] + value;
            ++depth;
            if (depth < depth_count) {
                next_idx[depth] = 0;
            }
        }
    }

    return best_total;
}
