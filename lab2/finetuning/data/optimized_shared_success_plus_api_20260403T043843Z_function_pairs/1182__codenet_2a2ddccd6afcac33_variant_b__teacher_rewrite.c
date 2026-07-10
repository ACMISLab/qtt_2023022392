/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1182
 * Dataset record id: teacher::codenet_2a2ddccd6afcac33_variant_b::grounded_direct_v1
 * sample_id: codenet_2a2ddccd6afcac33_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int collect_k_sum_combinations(int k, int target, int out[][9], int max_rows) {
    if (k <= 0 || k > 9 || max_rows <= 0) {
        return 0;
    }

    int chosen[9];
    int depth = 0;
    int next_candidate = 1;
    int partial_sum = 0;
    int rows = 0;

    while (1) {
        if (depth == k) {
            if (partial_sum == target) {
                for (int c = 0; c < k; ++c) {
                    out[rows][c] = chosen[c];
                }
                for (int c = k; c < 9; ++c) {
                    out[rows][c] = 0;
                }
                rows++;
                if (rows >= max_rows) {
                    return rows;
                }
            }

            depth--;
            partial_sum -= chosen[depth];
            next_candidate = chosen[depth] + 1;
            continue;
        }

        if (next_candidate > 9) {
            if (depth == 0) {
                break;
            }
            depth--;
            partial_sum -= chosen[depth];
            next_candidate = chosen[depth] + 1;
            continue;
        }

        int remain = k - depth - 1;
        int min_sum = partial_sum + next_candidate;
        int max_sum = partial_sum + next_candidate;

        for (int t = 1; t <= remain; ++t) {
            min_sum += next_candidate + t;
            max_sum += 9 - (t - 1);
        }

        if (min_sum > target) {
            if (depth == 0) {
                break;
            }
            depth--;
            partial_sum -= chosen[depth];
            next_candidate = chosen[depth] + 1;
            continue;
        }

        if (max_sum < target) {
            next_candidate++;
            continue;
        }

        chosen[depth] = next_candidate;
        partial_sum += next_candidate;
        depth++;
        next_candidate = chosen[depth - 1] + 1;
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_k_sum_combinations(int k, int target, int out[][9], int max_rows)
{
    if (k <= 0 || k > 9 || max_rows <= 0) {
        return 0;
    }

    int chosen[9];
    int depth = 0;
    int next_candidate = 1;
    int partial_sum = 0;
    int rows = 0;

    while (1) {
        if (depth == k) {
            if (partial_sum == target) {
                int c = 0;
                while (c < k) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(k - c));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&chosen[c], vl);
                    __riscv_vse32_v_i32m1((int32_t *)&out[rows][c], vsrc, vl);
                    c += (int)vl;
                }
                while (c < 9) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(9 - c));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&out[rows][c], vzero, vl);
                    c += (int)vl;
                }

                rows++;
                if (rows >= max_rows) {
                    return rows;
                }
            }

            depth--;
            partial_sum -= chosen[depth];
            next_candidate = chosen[depth] + 1;
            continue;
        }

        if (next_candidate > 9) {
            if (depth == 0) {
                break;
            }
            depth--;
            partial_sum -= chosen[depth];
            next_candidate = chosen[depth] + 1;
            continue;
        }

        int remain = k - depth - 1;
        int min_sum = partial_sum + next_candidate;
        int max_sum = partial_sum + next_candidate;

        if (remain > 0) {
            int min_extra = remain * next_candidate + (remain * (remain + 1)) / 2;
            int max_extra = remain * 9 - (remain * (remain - 1)) / 2;
            min_sum += min_extra;
            max_sum += max_extra;
        }

        if (min_sum > target) {
            if (depth == 0) {
                break;
            }
            depth--;
            partial_sum -= chosen[depth];
            next_candidate = chosen[depth] + 1;
            continue;
        }

        if (max_sum < target) {
            next_candidate++;
            continue;
        }

        chosen[depth] = next_candidate;
        partial_sum += next_candidate;
        depth++;
        next_candidate = chosen[depth - 1] + 1;
    }

    return rows;
}
