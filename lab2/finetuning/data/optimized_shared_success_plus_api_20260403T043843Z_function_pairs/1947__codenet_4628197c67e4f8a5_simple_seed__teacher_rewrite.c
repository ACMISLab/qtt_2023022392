/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1947
 * Dataset record id: teacher::codenet_4628197c67e4f8a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4628197c67e4f8a5_simple_seed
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
int bfs_relax_point(int h, int w, const char *maze, int *dis, int idx) {
    int x = idx / w;
    int y = idx % w;
    int base = dis[idx];
    for (int k = 0; k < 4; ++k) {
        int nx = x;
        int ny = y;
        switch (k) {
            case 0: nx = x - 1; break;
            case 1: nx = x + 1; break;
            case 2: ny = y - 1; break;
            default: ny = y + 1; break;
        }
        if ((unsigned)nx < (unsigned)h && (unsigned)ny < (unsigned)w) {
            int nidx = nx * w + ny;
            if (maze[nidx] != 'X' && dis[nidx] < 0) {
                dis[nidx] = base + 1;
            }
        }
    }
    return dis[idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_relax_point(int h, int w, const char *maze, int *dis, int idx)
{
    int x = idx / w;
    int y = idx % w;
    int base = dis[idx];
    int base1 = base + 1;

    int32_t inb_arr[4];
    int32_t dis_old_arr[4];
    int32_t maze_arr[4];
    uint32_t off_arr[4];

    if (x > 0) {
        int nidx = idx - w;
        inb_arr[0] = 1;
        dis_old_arr[0] = (int32_t)dis[nidx];
        maze_arr[0] = (int32_t)(unsigned char)maze[nidx];
        off_arr[0] = (uint32_t)nidx * (uint32_t)sizeof(int);
    } else {
        inb_arr[0] = 0;
        dis_old_arr[0] = 0;
        maze_arr[0] = 0;
        off_arr[0] = 0;
    }

    if ((unsigned)(x + 1) < (unsigned)h) {
        int nidx = idx + w;
        inb_arr[1] = 1;
        dis_old_arr[1] = (int32_t)dis[nidx];
        maze_arr[1] = (int32_t)(unsigned char)maze[nidx];
        off_arr[1] = (uint32_t)nidx * (uint32_t)sizeof(int);
    } else {
        inb_arr[1] = 0;
        dis_old_arr[1] = 0;
        maze_arr[1] = 0;
        off_arr[1] = 0;
    }

    if (y > 0) {
        int nidx = idx - 1;
        inb_arr[2] = 1;
        dis_old_arr[2] = (int32_t)dis[nidx];
        maze_arr[2] = (int32_t)(unsigned char)maze[nidx];
        off_arr[2] = (uint32_t)nidx * (uint32_t)sizeof(int);
    } else {
        inb_arr[2] = 0;
        dis_old_arr[2] = 0;
        maze_arr[2] = 0;
        off_arr[2] = 0;
    }

    if ((unsigned)(y + 1) < (unsigned)w) {
        int nidx = idx + 1;
        inb_arr[3] = 1;
        dis_old_arr[3] = (int32_t)dis[nidx];
        maze_arr[3] = (int32_t)(unsigned char)maze[nidx];
        off_arr[3] = (uint32_t)nidx * (uint32_t)sizeof(int);
    } else {
        inb_arr[3] = 0;
        dis_old_arr[3] = 0;
        maze_arr[3] = 0;
        off_arr[3] = 0;
    }

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vinb = __riscv_vle32_v_i32m1(inb_arr, vl);
    vbool32_t m_inb = __riscv_vmsne_vx_i32m1_b32(vinb, 0, vl);

    vint32m1_t vdis = __riscv_vle32_v_i32m1(dis_old_arr, vl);
    vint32m1_t vmaze = __riscv_vle32_v_i32m1(maze_arr, vl);

    vbool32_t m_open = __riscv_vmsne_vx_i32m1_b32(vmaze, (int32_t)'X', vl);
    vbool32_t m_unvis = __riscv_vmslt_vx_i32m1_b32(vdis, 0, vl);

    vbool32_t m_upd = __riscv_vmand_mm_b32(m_inb, m_open, vl);
    m_upd = __riscv_vmand_mm_b32(m_upd, m_unvis, vl);

    vuint32m1_t voff = __riscv_vle32_v_u32m1(off_arr, vl);
    vint32m1_t vbase1 = __riscv_vmv_v_x_i32m1((int32_t)base1, vl);
    __riscv_vsoxei32_v_i32m1_m(m_upd, (int32_t *)dis, voff, vbase1, vl);

    return dis[idx];
}
