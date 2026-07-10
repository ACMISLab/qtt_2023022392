/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4839
 * Dataset record id: teacher::codenet_bd776c2db18fb3c4_variant_b::grounded_direct_v1
 * sample_id: codenet_bd776c2db18fb3c4_variant_b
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
long long select_block_neighborhood_triplet(const int *matrix, int rows, int cols, int block_rows, int radius, int *used, int selected_cols[3]) {
    if (!matrix || !used || !selected_cols || rows <= 0 || cols < 3 || block_rows <= 0 || radius < 0) {
        return -1;
    }

    for (int c = 0; c < cols; c++) {
        used[c] = 0;
    }

    long long best_score = (-9223372036854775807LL - 1LL);
    int best0 = 0, best1 = 1, best2 = 2;

    for (int c0 = 0; c0 < cols - 2; c0++) {
        used[c0] = 1;
        for (int c1 = c0 + 1; c1 < cols - 1; c1++) {
            if (used[c1]) {
                continue;
            }
            used[c1] = 1;
            for (int c2 = c1 + 1; c2 < cols; c2++) {
                if (used[c2]) {
                    continue;
                }
                used[c2] = 1;

                int chosen[3];
                chosen[0] = c0;
                chosen[1] = c1;
                chosen[2] = c2;

                long long score = 0;
                for (int rb = 0; rb < rows; rb += block_rows) {
                    int re = rb + block_rows;
                    if (re > rows) {
                        re = rows;
                    }

                    for (int k = 0; k < 3; k++) {
                        int center = chosen[k];
                        int left = center - radius;
                        int right = center + radius;

                        if (left < 0) {
                            left = 0;
                        }
                        if (right >= cols) {
                            right = cols - 1;
                        }

                        for (int r = rb; r < re; r++) {
                            const int *row_ptr = matrix + r * cols;
                            for (int c = left; c <= right; c++) {
                                score += row_ptr[c];
                            }
                        }
                    }
                }

                if (score > best_score) {
                    best_score = score;
                    best0 = c0;
                    best1 = c1;
                    best2 = c2;
                }

                used[c2] = 0;
            }
            used[c1] = 0;
        }
        used[c0] = 0;
    }

    selected_cols[0] = best0;
    selected_cols[1] = best1;
    selected_cols[2] = best2;

    for (int c = 0; c < cols; c++) {
        used[c] = 0;
    }
    used[best0] = 1;
    used[best1] = 1;
    used[best2] = 1;

    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long select_block_neighborhood_triplet(const int *matrix, int rows, int cols, int block_rows, int radius, int *used, int selected_cols[3]) {
    if (!matrix || !used || !selected_cols || rows <= 0 || cols < 3 || block_rows <= 0 || radius < 0) {
        return -1;
    }

    long long best_score = (-9223372036854775807LL - 1LL);
    int best0 = 0, best1 = 1, best2 = 2;

    long long col_score[cols];
    long long prefix[cols + 1];

    for (int c = 0; c < cols; c++) {
        used[c] = 0;
        col_score[c] = 0;
    }

    int interior_len = cols - 2 * radius;
    int interior_start = radius;
    int right_start = cols - radius;
    int offset = 2 * radius + 1;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;
        prefix[0] = 0;
        long long run = 0;
        for (int c = 0; c < cols; ++c) {
            run += (long long)row_ptr[c];
            prefix[c + 1] = run;
        }

        if (interior_len > 0) {
            for (int c = 0; c < interior_start; ++c) {
                int right = c + radius;
                if (right >= cols) {
                    right = cols - 1;
                }
                col_score[c] += prefix[right + 1];
            }

            for (int c = right_start; c < cols; ++c) {
                int left = c - radius;
                if (left < 0) {
                    left = 0;
                }
                col_score[c] += prefix[cols] - prefix[left];
            }

            size_t vl = __riscv_vsetvl_e64m1((size_t)interior_len);
            int i = 0;
            int64_t *cs_base = (int64_t *)(col_score + interior_start);
            const int64_t *pl_base = (const int64_t *)(prefix);
            const int64_t *pr_base = (const int64_t *)(prefix + offset);
            for (; i + (int)vl <= interior_len; i += (int)vl) {
                vint64m1_t pl = __riscv_vle64_v_i64m1(pl_base + i, vl);
                vint64m1_t pr = __riscv_vle64_v_i64m1(pr_base + i, vl);
                vint64m1_t vs = __riscv_vsub_vv_i64m1(pr, pl, vl);
                vint64m1_t vcs = __riscv_vle64_v_i64m1(cs_base + i, vl);
                vcs = __riscv_vadd_vv_i64m1(vcs, vs, vl);
                __riscv_vse64_v_i64m1(cs_base + i, vcs, vl);
            }
            for (; i < interior_len; ++i) {
                col_score[interior_start + i] += prefix[i + offset] - prefix[i];
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                int left = c - radius;
                int right = c + radius;
                if (left < 0) {
                    left = 0;
                }
                if (right >= cols) {
                    right = cols - 1;
                }
                col_score[c] += prefix[right + 1] - prefix[left];
            }
        }
    }

    for (int c0 = 0; c0 < cols - 2; c0++) {
        used[c0] = 1;
        for (int c1 = c0 + 1; c1 < cols - 1; c1++) {
            if (used[c1]) {
                continue;
            }
            used[c1] = 1;
            for (int c2 = c1 + 1; c2 < cols; c2++) {
                if (used[c2]) {
                    continue;
                }
                used[c2] = 1;
                long long score = col_score[c0] + col_score[c1] + col_score[c2];

                if (score > best_score) {
                    best_score = score;
                    best0 = c0;
                    best1 = c1;
                    best2 = c2;
                }

                used[c2] = 0;
            }
            used[c1] = 0;
        }
        used[c0] = 0;
    }

    selected_cols[0] = best0;
    selected_cols[1] = best1;
    selected_cols[2] = best2;

    for (int c = 0; c < cols; c++) {
        used[c] = 0;
    }
    used[best0] = 1;
    used[best1] = 1;
    used[best2] = 1;

    return best_score;
}
