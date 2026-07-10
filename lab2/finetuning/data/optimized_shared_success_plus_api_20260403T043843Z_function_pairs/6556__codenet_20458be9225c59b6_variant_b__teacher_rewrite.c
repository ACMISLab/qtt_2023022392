/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6556
 * Dataset record id: teacher::codenet_20458be9225c59b6_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_20458be9225c59b6_variant_b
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
int count_target_column_assignments(const int matrix[10][10], int depth_limit, int target_sum, int picked_cols[10], int usage_map[10][10]) {
    int used[10] = {0};
    int next_col[11];
    int chosen_col[10];
    int partial_sum[11];
    int depth = 0;
    int matches = 0;

    if (depth_limit < 0) depth_limit = 0;
    if (depth_limit > 10) depth_limit = 10;

    for (int r = 0; r < 10; r++) {
        picked_cols[r] = -1;
        chosen_col[r] = -1;
        for (int c = 0; c < 10; c++) {
            usage_map[r][c] = 0;
        }
    }
    for (int i = 0; i <= 10; i++) {
        next_col[i] = 0;
        partial_sum[i] = 0;
    }

    while (depth >= 0) {
        if (depth == depth_limit) {
            if (partial_sum[depth] == target_sum) {
                matches++;
                for (int r = 0; r < depth_limit; r++) {
                    int c = chosen_col[r];
                    usage_map[r][c] += 1;
                    picked_cols[r] = c;
                }
            }
            if (depth == 0) {
                break;
            }
            depth--;
            used[chosen_col[depth]] = 0;
            continue;
        }

        int advanced = 0;
        for (int c = next_col[depth]; c <= 9; c++) {
            if (used[c]) {
                continue;
            }
            int value = matrix[depth][c];
            int new_sum = partial_sum[depth] + value;

            if (value >= 0 && new_sum > target_sum) {
                continue;
            }

            used[c] = 1;
            chosen_col[depth] = c;
            next_col[depth] = c + 1;
            partial_sum[depth + 1] = new_sum;
            depth++;
            next_col[depth] = 0;
            advanced = 1;
            break;
        }

        if (!advanced) {
            next_col[depth] = 0;
            if (depth == 0) {
                break;
            }
            depth--;
            used[chosen_col[depth]] = 0;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_column_assignments(const int matrix[10][10], int depth_limit, int target_sum, int picked_cols[10], int usage_map[10][10])
{
    int used[10];
    int next_col[11];
    int chosen_col[10];
    int partial_sum[11];
    int depth = 0;
    int matches = 0;

    if (depth_limit < 0)
        depth_limit = 0;
    if (depth_limit > 10)
        depth_limit = 10;

    for (int r = 0; r < 10; r++) {
        used[r] = 0;
        picked_cols[r] = -1;
        chosen_col[r] = -1;
        for (int c = 0; c < 10; c++) {
            usage_map[r][c] = 0;
        }
    }
    for (int i = 0; i <= 10; i++) {
        next_col[i] = 0;
        partial_sum[i] = 0;
    }

    while (depth >= 0) {
        if (depth == depth_limit) {
            if (partial_sum[depth] == target_sum) {
                matches++;
                for (int r = 0; r < depth_limit; r++) {
                    int c = chosen_col[r];
                    usage_map[r][c] += 1;
                    picked_cols[r] = c;
                }
            }
            if (depth == 0) {
                break;
            }
            depth--;
            used[chosen_col[depth]] = 0;
            continue;
        }

        int advanced = 0;
        int c = next_col[depth];
        while (c <= 9) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - c));
            vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)&matrix[depth][c], vl);
            vint32m1_t vused = __riscv_vle32_v_i32m1((const int32_t *)&used[c], vl);
            vbool32_t munused = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);

            vint32m1_t vnewsum = __riscv_vadd_vx_i32m1(vvals, partial_sum[depth], vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vvals, 0, vl);
            vbool32_t msumok = __riscv_vmsle_vx_i32m1_b32(vnewsum, target_sum, vl);
            vbool32_t mok = __riscv_vmor_mm_b32(mneg, msumok, vl);
            vbool32_t mvalid = __riscv_vmand_mm_b32(munused, mok, vl);

            long lane = __riscv_vfirst_m_b32(mvalid, vl);
            if (lane >= 0) {
                int pick = c + (int)lane;
                int value = matrix[depth][pick];
                int new_sum = partial_sum[depth] + value;

                used[pick] = 1;
                chosen_col[depth] = pick;
                next_col[depth] = pick + 1;
                partial_sum[depth + 1] = new_sum;
                depth++;
                next_col[depth] = 0;
                advanced = 1;
                break;
            }

            c += (int)vl;
        }

        if (!advanced) {
            next_col[depth] = 0;
            if (depth == 0) {
                break;
            }
            depth--;
            used[chosen_col[depth]] = 0;
        }
    }

    return matches;
}
