/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6992
 * Dataset record id: teacher::codenet_a0594bda3985b14a_variant_b::grounded_direct_v1
 * sample_id: codenet_a0594bda3985b14a_variant_b
 * split: val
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
int count_neighborhood_hotspots(int rows, int cols, const int grid[rows][cols], int score_map[rows][cols], int block_size) {
    int hotspots = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            score_map[r][c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    if (block_size < 1) {
        block_size = 1;
    }

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int center = grid[r][c];
                    int neighbor_sum =
                        grid[r - 1][c - 1] + grid[r - 1][c] + grid[r - 1][c + 1] +
                        grid[r][c - 1] + grid[r][c + 1] +
                        grid[r + 1][c - 1] + grid[r + 1][c] + grid[r + 1][c + 1];

                    int is_peak =
                        center > grid[r - 1][c - 1] &&
                        center > grid[r - 1][c] &&
                        center > grid[r - 1][c + 1] &&
                        center > grid[r][c - 1] &&
                        center > grid[r][c + 1] &&
                        center > grid[r + 1][c - 1] &&
                        center > grid[r + 1][c] &&
                        center > grid[r + 1][c + 1];

                    if (is_peak) {
                        int contrast = center * 8 - neighbor_sum;
                        if (contrast > 0) {
                            score_map[r][c] = contrast;
                            hotspots++;
                        }
                    } else {
                        int stronger_right = 0;
                        for (int k = c + 1; k < c_end; ++k) {
                            if (grid[r][k] > center) {
                                stronger_right++;
                            }
                        }
                        if (stronger_right == 0 && center > grid[r][c - 1]) {
                            score_map[r][c] = 1;
                            hotspots++;
                        }
                    }
                }
            }
        }
    }

    return hotspots;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_hotspots(int rows, int cols, const int grid[rows][cols], int score_map[rows][cols], int block_size)
{
    int hotspots = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&score_map[r][c], vz, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    if (block_size < 1) {
        block_size = 1;
    }

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int center = grid[r][c];
                    int neighbor_sum =
                        grid[r - 1][c - 1] + grid[r - 1][c] + grid[r - 1][c + 1] +
                        grid[r][c - 1] + grid[r][c + 1] +
                        grid[r + 1][c - 1] + grid[r + 1][c] + grid[r + 1][c + 1];

                    int is_peak =
                        center > grid[r - 1][c - 1] &&
                        center > grid[r - 1][c] &&
                        center > grid[r - 1][c + 1] &&
                        center > grid[r][c - 1] &&
                        center > grid[r][c + 1] &&
                        center > grid[r + 1][c - 1] &&
                        center > grid[r + 1][c] &&
                        center > grid[r + 1][c + 1];

                    if (is_peak) {
                        int contrast = center * 8 - neighbor_sum;
                        if (contrast > 0) {
                            score_map[r][c] = contrast;
                            hotspots++;
                        }
                    } else {
                        int stronger_right = 0;
                        for (int k = c + 1; k < c_end; ++k) {
                            if (grid[r][k] > center) {
                                stronger_right++;
                            }
                        }
                        if (stronger_right == 0 && center > grid[r][c - 1]) {
                            score_map[r][c] = 1;
                            hotspots++;
                        }
                    }
                }
            }
        }
    }

    return hotspots;
}
