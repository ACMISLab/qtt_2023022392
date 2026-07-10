/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5980
 * Dataset record id: teacher::codenet_0fb8c8b3415df14c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0fb8c8b3415df14c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int bfs_goal_depth_simple(int rows, int cols, char *maze, int start, int goal, int *queue)
{
    int head = 0;
    int tail = 0;
    queue[tail++] = start;
    queue[tail++] = 0;
    maze[start] = 'X';
    while (head < tail) {
        int pos = queue[head++];
        int depth = queue[head++];
        int x = pos / cols;
        int y = pos - x * cols;
        for (int k = 0; k < 4; ++k) {
            int nx = x + (k == 0) - (k == 1);
            int ny = y + (k == 2) - (k == 3);
            int npos = nx * cols + ny;
            if ((unsigned)nx < (unsigned)rows && (unsigned)ny < (unsigned)cols && maze[npos] != 'X') {
                if (npos == goal) return depth + 1;
                maze[npos] = 'X';
                queue[tail++] = npos;
                queue[tail++] = depth + 1;
            }
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_goal_depth_simple(int rows, int cols, char *maze, int start, int goal, int *queue)
{
    int head = 0;
    int tail = 0;
    queue[tail++] = start;
    queue[tail++] = 0;
    maze[start] = 'X';

    const int32_t dx4[4] = { 1, -1, 0, 0 };
    const int32_t dy4[4] = { 0, 0, 1, -1 };
    size_t vl4 = __riscv_vsetvl_e32m1(4);
    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx4, vl4);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy4, vl4);

    while (head < tail) {
        int pos = queue[head++];
        int depth = queue[head++];
        int x = pos / cols;
        int y = pos - x * cols;

        vint32m1_t vx = __riscv_vmv_v_x_i32m1((int32_t)x, vl4);
        vint32m1_t vy = __riscv_vmv_v_x_i32m1((int32_t)y, vl4);
        vint32m1_t vnx = __riscv_vadd_vv_i32m1(vx, vdx, vl4);
        vint32m1_t vny = __riscv_vadd_vv_i32m1(vy, vdy, vl4);
        vint32m1_t vnpos = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vnx, (int32_t)cols, vl4), vny, vl4);

        for (int k = 0; k < 4; ++k) {
            int nx = __riscv_vmv_x_s_i32m1_i32(vnx);
            int ny = __riscv_vmv_x_s_i32m1_i32(vny);
            int npos = __riscv_vmv_x_s_i32m1_i32(vnpos);

            vnx = __riscv_vslidedown_vx_i32m1(vnx, 1, vl4);
            vny = __riscv_vslidedown_vx_i32m1(vny, 1, vl4);
            vnpos = __riscv_vslidedown_vx_i32m1(vnpos, 1, vl4);

            if ((unsigned)nx < (unsigned)rows && (unsigned)ny < (unsigned)cols && maze[npos] != 'X') {
                if (npos == goal) {
                    return depth + 1;
                }
                maze[npos] = 'X';
                queue[tail++] = npos;
                queue[tail++] = depth + 1;
            }
        }
    }
    return -1;
}
