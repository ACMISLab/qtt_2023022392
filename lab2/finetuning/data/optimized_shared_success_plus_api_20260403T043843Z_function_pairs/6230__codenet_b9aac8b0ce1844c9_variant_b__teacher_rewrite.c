/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6230
 * Dataset record id: teacher::codenet_b9aac8b0ce1844c9_variant_b::whitelist_strict_v1
 * sample_id: codenet_b9aac8b0ce1844c9_variant_b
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
long long grid_bottleneck_augment(
    int rows,
    int cols,
    int src_r,
    int src_c,
    int dst_r,
    int dst_c,
    long long residual[rows][cols],
    long long path_flow[rows][cols])
{
    if (rows <= 0 || cols <= 0) return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return 0;
    if (dst_r < 0 || dst_r >= rows || dst_c < 0 || dst_c >= cols) return 0;

    int cells = rows * cols;
    int stack_r[cells];
    int stack_c[cells];
    int next_dir[cells];
    int parent[cells];
    unsigned char visited[cells];
    const int dr[4] = {0, 1, 0, -1};
    const int dc[4] = {1, 0, -1, 0};

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            path_flow[i][j] = 0;
        }
    }
    for (int k = 0; k < cells; ++k) {
        visited[k] = 0;
        parent[k] = -1;
    }

    int src = src_r * cols + src_c;
    int dst = dst_r * cols + dst_c;

    int top = 0;
    stack_r[0] = src_r;
    stack_c[0] = src_c;
    next_dir[0] = 0;
    visited[src] = 1;
    parent[src] = src;

    int found = 0;
    while (top >= 0) {
        int r = stack_r[top];
        int c = stack_c[top];
        int idx = r * cols + c;

        if (idx == dst) {
            found = 1;
            break;
        }

        if (next_dir[top] >= 4) {
            --top;
            continue;
        }

        int dir = next_dir[top]++;
        int nr = r + dr[dir];
        int nc = c + dc[dir];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            continue;
        }

        int nidx = nr * cols + nc;
        if (visited[nidx] || residual[nr][nc] <= 0) {
            continue;
        }

        visited[nidx] = 1;
        parent[nidx] = idx;
        ++top;
        stack_r[top] = nr;
        stack_c[top] = nc;
        next_dir[top] = 0;
    }

    if (!found) {
        return 0;
    }

    long long bottleneck = residual[dst_r][dst_c];
    int cur = dst;
    while (cur != src) {
        int r = cur / cols;
        int c = cur % cols;
        if (residual[r][c] < bottleneck) {
            bottleneck = residual[r][c];
        }
        cur = parent[cur];
    }

    if (bottleneck <= 0) {
        return 0;
    }

    cur = dst;
    while (cur != src) {
        int r = cur / cols;
        int c = cur % cols;
        residual[r][c] -= bottleneck;
        path_flow[r][c] += bottleneck;
        cur = parent[cur];
    }

    return bottleneck;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long grid_bottleneck_augment(int rows, int cols, int src_r, int src_c, int dst_r, int dst_c, long long residual[rows][cols], long long path_flow[rows][cols])
{
    if (rows <= 0 || cols <= 0) return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return 0;
    if (dst_r < 0 || dst_r >= rows || dst_c < 0 || dst_c >= cols) return 0;

    int cells = rows * cols;
    int stack_r[cells];
    int stack_c[cells];
    int next_dir[cells];
    int parent[cells];
    unsigned char visited[cells];
    const int dr[4] = {0, 1, 0, -1};
    const int dc[4] = {1, 0, -1, 0};

    {
        int64_t *pf = (int64_t *)&path_flow[0][0];
        size_t total = (size_t)cells;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e64m1(total - idx);
            vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(pf + idx, zero, vl);
            idx += vl;
        }
    }

    {
        size_t total = (size_t)cells;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e8m1(total - idx);
            vuint8m1_t zero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(visited + idx, zero, vl);
            idx += vl;
        }
    }

    {
        size_t total = (size_t)cells;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t minus1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(parent + idx, minus1, vl);
            idx += vl;
        }
    }

    int src = src_r * cols + src_c;
    int dst = dst_r * cols + dst_c;

    int top = 0;
    stack_r[0] = src_r;
    stack_c[0] = src_c;
    next_dir[0] = 0;
    visited[src] = 1;
    parent[src] = src;

    int found = 0;
    while (top >= 0) {
        int r = stack_r[top];
        int c = stack_c[top];
        int idx = r * cols + c;

        if (idx == dst) {
            found = 1;
            break;
        }

        if (next_dir[top] >= 4) {
            --top;
            continue;
        }

        int dir = next_dir[top]++;
        int nr = r + dr[dir];
        int nc = c + dc[dir];
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            continue;
        }

        int nidx = nr * cols + nc;
        if (visited[nidx] || residual[nr][nc] <= 0) {
            continue;
        }

        visited[nidx] = 1;
        parent[nidx] = idx;
        ++top;
        stack_r[top] = nr;
        stack_c[top] = nc;
        next_dir[top] = 0;
    }

    if (!found) {
        return 0;
    }

    long long bottleneck = residual[dst_r][dst_c];
    int cur = dst;
    while (cur != src) {
        int r = cur / cols;
        int c = cur % cols;
        if (residual[r][c] < bottleneck) {
            bottleneck = residual[r][c];
        }
        cur = parent[cur];
    }

    if (bottleneck <= 0) {
        return 0;
    }

    cur = dst;
    while (cur != src) {
        int r = cur / cols;
        int c = cur % cols;
        residual[r][c] -= bottleneck;
        path_flow[r][c] += bottleneck;
        cur = parent[cur];
    }

    return bottleneck;
}
