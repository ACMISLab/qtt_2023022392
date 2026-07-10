/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2229
 * Dataset record id: teacher::codenet_50afa6d3ad909eb2_variant_b::grounded_direct_v1
 * sample_id: codenet_50afa6d3ad909eb2_variant_b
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
int score_monotone_column_path(
    int row,
    int rows,
    int cols,
    const int matrix[rows][cols],
    int used_cols[cols],
    int next_col,
    int prev_value,
    int current_score,
    int *best_score)
{
    if (row == rows) {
        if (current_score > *best_score) {
            *best_score = current_score;
        }
        return *best_score;
    }

    if (cols - next_col < rows - row) {
        return *best_score;
    }

    for (int j = next_col; j < cols; ++j) {
        if (used_cols[j] == 0) {
            int center = matrix[row][j];
            int neighborhood_sum = center;
            int neighborhood_count = 1;

            if (j > 0) {
                neighborhood_sum += matrix[row][j - 1];
                neighborhood_count++;
            }
            if (j + 1 < cols) {
                neighborhood_sum += matrix[row][j + 1];
                neighborhood_count++;
            }
            if (row > 0) {
                neighborhood_sum += matrix[row - 1][j];
                neighborhood_count++;
            }

            int neighborhood_avg = neighborhood_sum / neighborhood_count;
            int transition_penalty = 0;
            if (row > 0) {
                int diff = center - prev_value;
                if (diff < 0) {
                    diff = -diff;
                }
                transition_penalty = diff / 2;
            }

            used_cols[j] = 1;
            score_monotone_column_path(
                row + 1,
                rows,
                cols,
                matrix,
                used_cols,
                j + 1,
                center,
                current_score + neighborhood_avg - transition_penalty,
                best_score
            );
            used_cols[j] = 0;
        }
    }

    return *best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_monotone_column_path(int row, int rows, int cols, const int matrix[rows][cols], int used_cols[cols], int next_col, int prev_value, int current_score, int *best_score)
{
    if (row == rows) {
        if (current_score > *best_score) {
            *best_score = current_score;
        }
        return *best_score;
    }

    if (cols - next_col < rows - row) {
        return *best_score;
    }

    const int *row_ptr = matrix[row];
    const int *up_ptr = (row > 0) ? matrix[row - 1] : (const int *)0;

    int j = next_col;
    while (j < cols) {
        if (j > 0 && (j + 1) < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j - 1), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j + 1), vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

            int neighborhood_count = 3;
            if (row > 0) {
                vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(up_ptr + j), vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                neighborhood_count = 4;
            }

            vint32m1_t v_avg = __riscv_vdiv_vx_i32m1(v_sum, neighborhood_count, vl);

            vint32m1_t v_penalty;
            if (row > 0) {
                vint32m1_t v_diff = __riscv_vsub_vx_i32m1(v_center, prev_value, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v_diff, 0, vl);
                vint32m1_t v_neg = __riscv_vneg_v_i32m1(v_diff, vl);
                vint32m1_t v_abs = __riscv_vmerge_vvm_i32m1(v_diff, v_neg, mneg, vl);
                v_penalty = __riscv_vsra_vx_i32m1(v_abs, 1, vl);
            } else {
                v_penalty = __riscv_vmv_v_x_i32m1(0, vl);
            }

            vint32m1_t v_delta = __riscv_vsub_vv_i32m1(v_avg, v_penalty, vl);
            vint32m1_t v_next_score = __riscv_vadd_vx_i32m1(v_delta, current_score, vl);

            vint32m1_t v_used = __riscv_vle32_v_i32m1((const int32_t *)(used_cols + j), vl);
            vbool32_t m_unused = __riscv_vmseq_vx_i32m1_b32(v_used, 0, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            for (;;) {
                long lane = __riscv_vfirst_m_b32(m_unused, vl);
                if (lane < 0) {
                    break;
                }

                size_t off = (size_t)lane;
                int col = j + (int)lane;

                vint32m1_t v_c = __riscv_vslidedown_vx_i32m1(v_center, off, vl);
                int center = (int)__riscv_vmv_x_s_i32m1_i32(v_c);

                vint32m1_t v_s = __riscv_vslidedown_vx_i32m1(v_next_score, off, vl);
                int next_score = (int)__riscv_vmv_x_s_i32m1_i32(v_s);

                used_cols[col] = 1;
                score_monotone_column_path(
                    row + 1,
                    rows,
                    cols,
                    matrix,
                    used_cols,
                    col + 1,
                    center,
                    next_score,
                    best_score);
                used_cols[col] = 0;

                vbool32_t m_lane = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)lane, vl);
                vbool32_t m_keep = __riscv_vmnot_m_b32(m_lane, vl);
                m_unused = __riscv_vmand_mm_b32(m_unused, m_keep, vl);
            }

            j += (int)vl;
            continue;
        }

        if (used_cols[j] == 0) {
            int center = row_ptr[j];
            int neighborhood_sum = center;
            int neighborhood_count = 1;

            if (j > 0) {
                neighborhood_sum += row_ptr[j - 1];
                neighborhood_count++;
            }
            if (j + 1 < cols) {
                neighborhood_sum += row_ptr[j + 1];
                neighborhood_count++;
            }
            if (row > 0) {
                neighborhood_sum += up_ptr[j];
                neighborhood_count++;
            }

            int neighborhood_avg = neighborhood_sum / neighborhood_count;
            int transition_penalty = 0;

            if (row > 0) {
                int diff = center - prev_value;
                if (diff < 0) {
                    diff = -diff;
                }
                transition_penalty = diff / 2;
            }

            used_cols[j] = 1;
            score_monotone_column_path(
                row + 1,
                rows,
                cols,
                matrix,
                used_cols,
                j + 1,
                center,
                current_score + neighborhood_avg - transition_penalty,
                best_score);
            used_cols[j] = 0;
        }

        ++j;
    }

    return *best_score;
}
