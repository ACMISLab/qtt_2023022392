/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4549
 * Dataset record id: teacher::codenet_afe5374f76b2b373_variant_b::grounded_direct_v1
 * sample_id: codenet_afe5374f76b2b373_variant_b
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
int prune_blocks_by_neighborhood(int rows, int cols, int block_h, int block_w, int grid[rows][cols]) {
    int kept = 0;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int best_r = -1;
            int best_c = -1;
            int best_score = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    if (grid[r][c] <= 0) {
                        continue;
                    }

                    int score = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int *row_ptr = grid[nr];
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            score += row_ptr[nc];
                        }
                    }

                    if (best_r < 0 || score > best_score) {
                        best_r = r;
                        best_c = c;
                        best_score = score;
                    }
                }
            }

            for (int r = br; r < r_end; ++r) {
                int *row_ptr = grid[r];
                for (int c = bc; c < c_end; ++c) {
                    if (r == best_r && c == best_c && row_ptr[c] > 0) {
                        row_ptr[c] = 1;
                        kept++;
                    } else {
                        row_ptr[c] = 0;
                    }
                }
            }
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_blocks_by_neighborhood(int rows, int cols, int block_h, int block_w, int grid[rows][cols])
{
    int kept = 0;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int best_r = -1;
            int best_c = -1;
            int best_score = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    if (grid[r][c] <= 0) {
                        continue;
                    }

                    int score = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int *row_ptr = grid[nr];
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            score += row_ptr[nc];
                        }
                    }

                    if (best_r < 0 || score > best_score) {
                        best_r = r;
                        best_c = c;
                        best_score = score;
                    }
                }
            }

            int keep_best = 0;
            if (best_r >= 0 && best_c >= 0 && grid[best_r][best_c] > 0) {
                keep_best = 1;
            }

            int width = c_end - bc;
            for (int r = br; r < r_end; ++r) {
                int *row_ptr = &grid[r][bc];
                int offset = 0;
                int remain = width;
                while (remain > 0) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)remain);
                    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
                    __riscv_vse32_v_i32m4(row_ptr + offset, vzero, vl);
                    offset += (int)vl;
                    remain -= (int)vl;
                }
            }

            if (keep_best) {
                grid[best_r][best_c] = 1;
                kept++;
            }
        }
    }

    return kept;
}
