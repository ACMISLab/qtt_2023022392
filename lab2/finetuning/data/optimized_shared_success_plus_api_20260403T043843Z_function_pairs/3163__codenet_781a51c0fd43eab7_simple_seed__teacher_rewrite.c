/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3163
 * Dataset record id: teacher::codenet_781a51c0fd43eab7_simple_seed::grounded_direct_v1
 * sample_id: codenet_781a51c0fd43eab7_simple_seed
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
int shortest_path_grid(const char *field, int w, int h, int start, int goal, int *work) {
    int cells = w * h;
    int *dis = work;
    int *que = work + cells;
    int head = 0;
    int tail = 0;
    int i;
    for (i = 0; i < cells; ++i) {
        dis[i] = -1;
    }
    dis[start] = 0;
    que[tail++] = start;
    while (head < tail) {
        int p = que[head++];
        int x = p / h;
        int y = p % h;
        int step = dis[p] + 1;
        for (i = 0; i < 4; ++i) {
            int nx = x + (i == 0) - (i == 1);
            int ny = y + (i == 2) - (i == 3);
            int n = nx * h + ny;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h && field[n] != 'X' && dis[n] < 0) {
                dis[n] = step;
                que[tail++] = n;
            }
        }
    }
    return dis[goal];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shortest_path_grid(const char *field, int w, int h, int start, int goal, int *work)
{
    int cells = w * h;
    int *dis = work;
    int *que = work + cells;
    int head = 0;
    int tail = 0;

    int32_t *dis32 = (int32_t *)dis;
    int i = 0;
    while (i < cells) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(dis32 + i, vneg1, vl);
        i += (int)vl;
    }

    dis[start] = 0;
    que[tail++] = start;

    while (head < tail) {
        int p = que[head++];
        int x = p / h;
        int y = p % h;
        int step = dis[p] + 1;

        int nx, ny, n;

        nx = x + 1;
        ny = y;
        n = nx * h + ny;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && field[n] != 'X' && dis[n] < 0) {
            dis[n] = step;
            que[tail++] = n;
        }

        nx = x - 1;
        ny = y;
        n = nx * h + ny;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && field[n] != 'X' && dis[n] < 0) {
            dis[n] = step;
            que[tail++] = n;
        }

        nx = x;
        ny = y + 1;
        n = nx * h + ny;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && field[n] != 'X' && dis[n] < 0) {
            dis[n] = step;
            que[tail++] = n;
        }

        nx = x;
        ny = y - 1;
        n = nx * h + ny;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && field[n] != 'X' && dis[n] < 0) {
            dis[n] = step;
            que[tail++] = n;
        }
    }

    return dis[goal];
}
