/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1109
 * Dataset record id: teacher::codenet_274bf0568b8e71b5_variant_a::grounded_direct_v1
 * sample_id: codenet_274bf0568b8e71b5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int score_grid_frontier(const int *grid, int rows, int cols, int row_stride, int decay, int *frontier)
{
    if (!grid || !frontier || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }

    const int neg_inf = -1000000000;

    for (int j = 0; j < cols; ++j) {
        frontier[j] = neg_inf;
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * row_stride;

        for (int j = 0; j < cols; ++j) {
            int cell = grid[row_base + j];

            if (cell < 0) {
                frontier[j] = neg_inf;
                continue;
            }

            int best_prev = neg_inf;
            if (i == 0 && j == 0) {
                best_prev = 0;
            } else {
                if (frontier[j] > best_prev) {
                    best_prev = frontier[j];
                }
                if (j > 0 && frontier[j - 1] > best_prev) {
                    best_prev = frontier[j - 1];
                }
            }

            if (best_prev <= neg_inf / 2) {
                frontier[j] = neg_inf;
                continue;
            }

            int next = best_prev + cell;
            if ((j & 1) && next > decay) {
                next -= decay;
            } else if ((i % 3 == 2) && next > 0) {
                next -= 1;
            }

            frontier[j] = next;
        }
    }

    int best = neg_inf;
    for (int j = 0; j < cols; j += 2) {
        if (frontier[j] > best) {
            best = frontier[j];
        }
    }
    for (int j = 1; j < cols; j += 2) {
        if (frontier[j] > best) {
            best = frontier[j];
        }
    }

    return best <= neg_inf / 2 ? 0 : best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_grid_frontier(const int *grid, int rows, int cols, int row_stride, int decay, int *frontier)
{
    if (!grid || !frontier || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }

    const int neg_inf = -1000000000;

    int j = 0;
    while (j < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t vneg = __riscv_vmv_v_x_i32m1(neg_inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(frontier + j), vneg, vl);
        j += (int)vl;
    }

    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + i * row_stride;
        int left_value = neg_inf;
        const int row_mod3_is2 = (i % 3 == 2);

        for (int col = 0; col < cols; ++col) {
            const int cell = row_ptr[col];
            int out = neg_inf;

            if (cell >= 0) {
                int best_prev = neg_inf;

                if (i == 0 && col == 0) {
                    best_prev = 0;
                } else {
                    const int up = frontier[col];
                    if (up > best_prev) {
                        best_prev = up;
                    }
                    if (col > 0 && left_value > best_prev) {
                        best_prev = left_value;
                    }
                }

                if (best_prev > neg_inf / 2) {
                    int next = best_prev + cell;

                    if ((col & 1) && next > decay) {
                        next -= decay;
                    } else if (row_mod3_is2 && next > 0) {
                        next -= 1;
                    }

                    out = next;
                }
            }

            frontier[col] = out;
            left_value = out;
        }
    }

    int best = neg_inf;
    for (int c = 0; c < cols; c += 2) {
        if (frontier[c] > best) {
            best = frontier[c];
        }
    }
    for (int c = 1; c < cols; c += 2) {
        if (frontier[c] > best) {
            best = frontier[c];
        }
    }

    return best <= neg_inf / 2 ? 0 : best;
}
