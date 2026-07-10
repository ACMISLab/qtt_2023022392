/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1643
 * Dataset record id: teacher::codenet_3a9a13e4e957c3b5_variant_b::grounded_direct_v1
 * sample_id: codenet_3a9a13e4e957c3b5_variant_b
 * split: train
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
int bfs_grid_bottleneck_path(
    int rows,
    int cols,
    const int capacity[rows][cols],
    int start_r,
    int start_c,
    int target_r,
    int target_c,
    int parent[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return 0;
    }
    if (target_r < 0 || target_r >= rows || target_c < 0 || target_c >= cols) {
        return 0;
    }
    if (capacity[start_r][start_c] <= 0 || capacity[target_r][target_c] <= 0) {
        return 0;
    }
    if (start_r == target_r && start_c == target_c) {
        return capacity[start_r][start_c];
    }

    int visited[rows][cols];
    int bottleneck[rows][cols];
    int queue_r[rows * cols];
    int queue_c[rows * cols];
    int head = 0;
    int tail = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            visited[r][c] = 0;
            bottleneck[r][c] = 0;
            parent[r][c] = -1;
        }
    }

    visited[start_r][start_c] = 1;
    bottleneck[start_r][start_c] = capacity[start_r][start_c];
    queue_r[tail] = start_r;
    queue_c[tail] = start_c;
    ++tail;

    int dr[4] = {-1, 1, 0, 0};
    int dc[4] = {0, 0, -1, 1};

    while (head < tail) {
        int r = queue_r[head];
        int c = queue_c[head];
        ++head;

        if (r == target_r && c == target_c) {
            break;
        }

        for (int k = 0; k < 4; ++k) {
            int nr = r + dr[k];
            int nc = c + dc[k];

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (visited[nr][nc]) {
                continue;
            }
            if (capacity[nr][nc] <= 0) {
                continue;
            }

            visited[nr][nc] = 1;
            parent[nr][nc] = r * cols + c;

            bottleneck[nr][nc] = bottleneck[r][c];
            if (capacity[nr][nc] < bottleneck[nr][nc]) {
                bottleneck[nr][nc] = capacity[nr][nc];
            }

            queue_r[tail] = nr;
            queue_c[tail] = nc;
            ++tail;
        }
    }

    if (!visited[target_r][target_c]) {
        return 0;
    }
    return bottleneck[target_r][target_c];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_grid_bottleneck_path(int rows, int cols, const int capacity[rows][cols], int start_r, int start_c, int target_r, int target_c, int parent[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return 0;
    }
    if (target_r < 0 || target_r >= rows || target_c < 0 || target_c >= cols) {
        return 0;
    }
    if (capacity[start_r][start_c] <= 0 || capacity[target_r][target_c] <= 0) {
        return 0;
    }
    if (start_r == target_r && start_c == target_c) {
        return capacity[start_r][start_c];
    }

    int visited[rows][cols];
    int bottleneck[rows][cols];
    int queue_r[rows * cols];
    int queue_c[rows * cols];
    int head = 0;
    int tail = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);

            __riscv_vse32_v_i32m1((int32_t *)&visited[r][c], vzero, vl);
            __riscv_vse32_v_i32m1((int32_t *)&bottleneck[r][c], vzero, vl);
            __riscv_vse32_v_i32m1((int32_t *)&parent[r][c], vneg1, vl);

            c += (int)vl;
        }
    }

    visited[start_r][start_c] = 1;
    bottleneck[start_r][start_c] = capacity[start_r][start_c];
    queue_r[tail] = start_r;
    queue_c[tail] = start_c;
    ++tail;

    int dr[4] = {-1, 1, 0, 0};
    int dc[4] = {0, 0, -1, 1};

    while (head < tail) {
        int r = queue_r[head];
        int c = queue_c[head];
        ++head;
        int parent_val = r * cols + c;
        int bn_rc = bottleneck[r][c];

        if (r == target_r && c == target_c) {
            break;
        }

        for (int k = 0; k < 4; ++k) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            int cap;

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (visited[nr][nc]) {
                continue;
            }
            cap = capacity[nr][nc];
            if (cap <= 0) {
                continue;
            }

            visited[nr][nc] = 1;
            parent[nr][nc] = parent_val;

            int bn = bn_rc;
            if (cap < bn) bn = cap;
            bottleneck[nr][nc] = bn;

            queue_r[tail] = nr;
            queue_c[tail] = nc;
            ++tail;
        }
    }

    if (!visited[target_r][target_c]) {
        return 0;
    }
    return bottleneck[target_r][target_c];
}
