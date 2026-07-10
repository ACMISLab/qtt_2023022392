/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6627
 * Dataset record id: teacher::codenet_05eef1f84ec71fa6_variant_b::grounded_direct_v1
 * sample_id: codenet_05eef1f84ec71fa6_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int bfs_same_value_region(int rows, int cols,
                          const int grid[rows][cols],
                          int start_r, int start_c,
                          int level[rows][cols],
                          int parent[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            level[r][c] = -1;
            parent[r][c] = -1;
        }
    }

    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return 0;
    }

    int q_r[rows * cols];
    int q_c[rows * cols];
    int head = 0;
    int tail = 0;
    int target = grid[start_r][start_c];

    q_r[tail] = start_r;
    q_c[tail] = start_c;
    tail++;
    level[start_r][start_c] = 0;
    parent[start_r][start_c] = start_r * cols + start_c;

    while (head < tail) {
        int r = q_r[head];
        int c = q_c[head];
        int cur_level = level[r][c];
        head++;

        for (int dir = 0; dir < 4; ++dir) {
            int nr = r;
            int nc = c;

            if (dir == 0) {
                nr = r - 1;
            } else if (dir == 1) {
                nr = r + 1;
            } else if (dir == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (level[nr][nc] != -1) {
                continue;
            }
            if (grid[nr][nc] != target) {
                continue;
            }

            level[nr][nc] = cur_level + 1;
            parent[nr][nc] = r * cols + c;
            q_r[tail] = nr;
            q_c[tail] = nc;
            tail++;
        }
    }

    return tail;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_same_value_region(int rows, int cols, const int grid[rows][cols], int start_r, int start_c, int level[rows][cols], int parent[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        int *level_row = &level[r][0];
        int *parent_row = &parent[r][0];
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(level_row + c, vneg1, vl);
            __riscv_vse32_v_i32m1(parent_row + c, vneg1, vl);
            c += (int)vl;
        }
    }

    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return 0;
    }

    int q_r[rows * cols];
    int q_c[rows * cols];
    int head = 0;
    int tail = 0;
    int target = grid[start_r][start_c];

    q_r[tail] = start_r;
    q_c[tail] = start_c;
    tail++;
    level[start_r][start_c] = 0;
    parent[start_r][start_c] = start_r * cols + start_c;

    while (head < tail) {
        int r = q_r[head];
        int c = q_c[head];
        int cur_level = level[r][c];
        head++;

        for (int dir = 0; dir < 4; ++dir) {
            int nr = r;
            int nc = c;

            if (dir == 0) {
                nr = r - 1;
            } else if (dir == 1) {
                nr = r + 1;
            } else if (dir == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (level[nr][nc] != -1) {
                continue;
            }
            if (grid[nr][nc] != target) {
                continue;
            }

            level[nr][nc] = cur_level + 1;
            parent[nr][nc] = r * cols + c;
            q_r[tail] = nr;
            q_c[tail] = nc;
            tail++;
        }
    }

    return tail;
}
