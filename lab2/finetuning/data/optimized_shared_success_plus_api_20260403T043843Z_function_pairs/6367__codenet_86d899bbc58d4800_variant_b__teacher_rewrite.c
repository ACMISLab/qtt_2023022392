/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6367
 * Dataset record id: teacher::codenet_86d899bbc58d4800_variant_b::skeleton_first_v1
 * sample_id: codenet_86d899bbc58d4800_variant_b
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
long long augment_layered_grid_flow(int rows, int cols,
                                    const int level[rows][cols],
                                    const long long capacity[rows][cols][4],
                                    long long flow[rows][cols][4],
                                    int src_r, int src_c,
                                    int dst_r, int dst_c,
                                    long long limit) {
    if (rows <= 0 || cols <= 0) return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return 0;
    if (dst_r < 0 || dst_r >= rows || dst_c < 0 || dst_c >= cols) return 0;
    if (limit == 0) return 0;
    if (src_r == dst_r && src_c == dst_c) return limit > 0 ? limit : 0;

    int total_nodes = rows * cols;
    int pt[rows][cols];
    int stack_r[rows * cols];
    int stack_c[rows * cols];
    int stack_dir[rows * cols];
    long long path_cap[rows * cols];
    int dr[4] = { -1, 0, 1, 0 };
    int dc[4] = { 0, 1, 0, -1 };

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            pt[r][c] = 0;
        }
    }

    stack_r[0] = src_r;
    stack_c[0] = src_c;
    path_cap[0] = (limit > 0) ? limit : 0x7fffffffffffffffLL;

    int top = 0;
    while (top >= 0) {
        int r = stack_r[top];
        int c = stack_c[top];

        if (r == dst_r && c == dst_c) {
            long long pushed = path_cap[top];
            for (int i = 0; i < top; ++i) {
                int pr = stack_r[i];
                int pc = stack_c[i];
                int dir = stack_dir[i];
                int nr = pr + dr[dir];
                int nc = pc + dc[dir];
                int rev = (dir + 2) & 3;

                flow[pr][pc][dir] += pushed;
                flow[nr][nc][rev] -= pushed;
            }
            return pushed;
        }

        int advanced = 0;
        while (pt[r][c] < 4) {
            int dir = pt[r][c]++;
            int nr = r + dr[dir];
            int nc = c + dc[dir];

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            if (level[nr][nc] != level[r][c] + 1) continue;

            long long residual = capacity[r][c][dir] - flow[r][c][dir];
            if (residual <= 0) continue;

            long long next_cap = (path_cap[top] < residual) ? path_cap[top] : residual;
            if (top + 1 >= total_nodes) return 0;

            stack_dir[top] = dir;
            ++top;
            stack_r[top] = nr;
            stack_c[top] = nc;
            path_cap[top] = next_cap;
            advanced = 1;
            break;
        }

        if (advanced) continue;
        if (top == 0) break;
        --top;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long augment_layered_grid_flow(int rows, int cols, const int level[rows][cols], const long long capacity[rows][cols][4], long long flow[rows][cols][4], int src_r, int src_c, int dst_r, int dst_c, long long limit)
{
    if (rows <= 0 || cols <= 0) return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return 0;
    if (dst_r < 0 || dst_r >= rows || dst_c < 0 || dst_c >= cols) return 0;
    if (limit == 0) return 0;
    if (src_r == dst_r && src_c == dst_c) return limit > 0 ? limit : 0;

    int total_nodes = rows * cols;
    int pt[rows][cols];
    int stack_r[rows * cols];
    int stack_c[rows * cols];
    int stack_dir[rows * cols];
    long long path_cap[rows * cols];
    int dr[4] = { -1, 0, 1, 0 };
    int dc[4] = { 0, 1, 0, -1 };

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&pt[r][c], vz, vl);
            c += (int)vl;
        }
    }

    stack_r[0] = src_r;
    stack_c[0] = src_c;
    path_cap[0] = (limit > 0) ? limit : 0x7fffffffffffffffLL;

    int top = 0;
    while (top >= 0) {
        int r = stack_r[top];
        int c = stack_c[top];

        if (r == dst_r && c == dst_c) {
            long long pushed = path_cap[top];
            long long *flow_flat = &flow[0][0][0];
            for (int i = 0; i < top; ) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(top - i));

                vuint32m1_t vpr = __riscv_vle32_v_u32m1((const uint32_t *)(stack_r + i), vl);
                vuint32m1_t vpc = __riscv_vle32_v_u32m1((const uint32_t *)(stack_c + i), vl);
                vuint32m1_t vdir = __riscv_vle32_v_u32m1((const uint32_t *)(stack_dir + i), vl);

                vuint32m1_t vnode = __riscv_vmul_vx_u32m1(vpr, (uint32_t)cols, vl);
                vnode = __riscv_vadd_vv_u32m1(vnode, vpc, vl);
                vuint32m1_t vidx32 = __riscv_vmul_vx_u32m1(vnode, 4u, vl);
                vidx32 = __riscv_vadd_vv_u32m1(vidx32, vdir, vl);

                vuint64m2_t vidx = __riscv_vwcvtu_x_x_v_u64m2(vidx32, vl);
                vidx = __riscv_vmul_vx_u64m2(vidx, (uint64_t)sizeof(long long), vl);

                vint64m2_t vf = __riscv_vluxei64_v_i64m2((const int64_t *)flow_flat, vidx, vl);
                vf = __riscv_vadd_vx_i64m2(vf, (int64_t)pushed, vl);
                __riscv_vsuxei64_v_i64m2((int64_t *)flow_flat, vidx, vf, vl);

                vuint32m1_t vnr = __riscv_vle32_v_u32m1((const uint32_t *)(stack_r + i + 1), vl);
                vuint32m1_t vnc = __riscv_vle32_v_u32m1((const uint32_t *)(stack_c + i + 1), vl);
                vuint32m1_t vrev = __riscv_vadd_vx_u32m1(vdir, 2u, vl);
                vrev = __riscv_vand_vx_u32m1(vrev, 3u, vl);

                vuint32m1_t vnode_r = __riscv_vmul_vx_u32m1(vnr, (uint32_t)cols, vl);
                vnode_r = __riscv_vadd_vv_u32m1(vnode_r, vnc, vl);
                vuint32m1_t vidx32_r = __riscv_vmul_vx_u32m1(vnode_r, 4u, vl);
                vidx32_r = __riscv_vadd_vv_u32m1(vidx32_r, vrev, vl);

                vuint64m2_t vidx_r = __riscv_vwcvtu_x_x_v_u64m2(vidx32_r, vl);
                vidx_r = __riscv_vmul_vx_u64m2(vidx_r, (uint64_t)sizeof(long long), vl);

                vint64m2_t vr = __riscv_vluxei64_v_i64m2((const int64_t *)flow_flat, vidx_r, vl);
                vr = __riscv_vsub_vx_i64m2(vr, (int64_t)pushed, vl);
                __riscv_vsuxei64_v_i64m2((int64_t *)flow_flat, vidx_r, vr, vl);

                i += (int)vl;
            }
            return pushed;
        }

        int advanced = 0;
        while (pt[r][c] < 4) {
            int dir = pt[r][c]++;
            int nr = r + dr[dir];
            int nc = c + dc[dir];

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            if (level[nr][nc] != level[r][c] + 1) continue;

            long long residual = capacity[r][c][dir] - flow[r][c][dir];
            if (residual <= 0) continue;

            long long next_cap = (path_cap[top] < residual) ? path_cap[top] : residual;
            if (top + 1 >= total_nodes) return 0;

            stack_dir[top] = dir;
            ++top;
            stack_r[top] = nr;
            stack_c[top] = nc;
            path_cap[top] = next_cap;
            advanced = 1;
            break;
        }

        if (advanced) continue;
        if (top == 0) break;
        --top;
    }

    return 0;
}
