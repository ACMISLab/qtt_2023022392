/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2778
 * Dataset record id: teacher::codenet_66559c3603c75495_variant_b::grounded_direct_v1
 * sample_id: codenet_66559c3603c75495_variant_b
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
void compact_frontier_2d(const int *src, int rows, int cols, int *dst)
{
    int last_true_pos = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int best_col = -1;
        int best_score = 0;
        int has_best = 0;

        for (int c = 0; c < cols; ++c) {
            int score = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int rr_base = rr * cols;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                for (int cc = c0; cc <= c1; ++cc) {
                    score += src[rr_base + cc];
                }
            }

            if (!has_best || score > best_score) {
                best_score = score;
                best_col = c;
                has_best = 1;
            }
        }

        for (int c = 0; c < cols; ++c) {
            dst[row_base + c] = 0;
        }

        if (!has_best) {
            last_true_pos = 0;
            continue;
        }

        if (best_col + 1 < cols) {
            dst[row_base + best_col + 1] = 1;
        } else if (best_col < cols) {
            dst[row_base + best_col] = 1;
        }

        if (last_true_pos < cols) {
            for (int c = last_true_pos; c < cols; ++c) {
                dst[row_base + c] = 0;
            }

            for (int k = 0; k < cols - last_true_pos; ++k) {
                int write_col = best_col + 2 + k;
                if (write_col >= cols) {
                    break;
                }
                dst[row_base + write_col] = 1;
            }
        }

        last_true_pos = best_col + 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_frontier_2d(const int *src, int rows, int cols, int *dst)
{
    int last_true_pos = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int best_col = -1;
        int best_score = 0;
        int has_best = 0;

        int score_len = (cols > 0) ? cols : 1;
        int scores[score_len];

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(scores + c, vzero, vl);
            c += (int)vl;
        }

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            int rr_base = rr * cols;
            if (cols <= 0) {
                continue;
            }

            if (cols == 1) {
                scores[0] += src[rr_base];
                continue;
            }

            scores[0] += src[rr_base] + src[rr_base + 1];

            int interior = cols - 2;
            for (int idx = 0; idx < interior; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior - idx));

                vint32m1_t v0 = __riscv_vle32_v_i32m1(src + rr_base + idx, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(src + rr_base + idx + 1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(src + rr_base + idx + 2, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);

                vint32m1_t vcur = __riscv_vle32_v_i32m1(scores + 1 + idx, vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vsum, vl);
                __riscv_vse32_v_i32m1(scores + 1 + idx, vcur, vl);

                idx += (int)vl;
            }

            scores[cols - 1] += src[rr_base + cols - 2] + src[rr_base + cols - 1];
        }

        for (int c = 0; c < cols; ++c) {
            int score = scores[c];
            if (!has_best || score > best_score) {
                best_score = score;
                best_col = c;
                has_best = 1;
            }
        }

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + row_base + c, vzero, vl);
            c += (int)vl;
        }

        if (!has_best) {
            last_true_pos = 0;
            continue;
        }

        int initial_col = best_col + 1;
        if (initial_col >= cols) {
            initial_col = best_col;
        }
        if (!(last_true_pos < cols && initial_col >= last_true_pos)) {
            dst[row_base + initial_col] = 1;
        }

        if (last_true_pos < cols) {
            int start = best_col + 2;
            int run = cols - last_true_pos;
            int avail = cols - start;
            if (avail < run) {
                run = avail;
            }

            for (int c = start; c < start + run; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(start + run - c));
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vse32_v_i32m1(dst + row_base + c, vone, vl);
                c += (int)vl;
            }
        }

        last_true_pos = best_col + 1;
    }
}
