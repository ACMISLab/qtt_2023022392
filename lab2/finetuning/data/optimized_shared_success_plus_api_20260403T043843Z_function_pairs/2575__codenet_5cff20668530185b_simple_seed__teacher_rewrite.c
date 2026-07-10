/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2575
 * Dataset record id: teacher::codenet_5cff20668530185b_simple_seed::grounded_direct_v1
 * sample_id: codenet_5cff20668530185b_simple_seed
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
int grid_bfs_distance(const char *grid, int h, int w, const int *pos, int *buf) {
    int n = h * w;
    int st = pos[0], g = pos[1];
    int *d = buf, *q = buf + n;
    int i = 0, head = 0, tail = 0;
    while (i < n) d[i++] = -1;
    d[st] = 0;
    q[tail++] = st;
    while (head < tail) {
        int p = q[head++], y = p / w, x = p % w, np;
        np = p - w;
        if (y > 0 && d[np] < 0 && grid[np] != 'X') { d[np] = d[p] + 1; q[tail++] = np; }
        np = p + w;
        if (y + 1 < h && d[np] < 0 && grid[np] != 'X') { d[np] = d[p] + 1; q[tail++] = np; }
        np = p - 1;
        if (x > 0 && d[np] < 0 && grid[np] != 'X') { d[np] = d[p] + 1; q[tail++] = np; }
        np = p + 1;
        if (x + 1 < w && d[np] < 0 && grid[np] != 'X') { d[np] = d[p] + 1; q[tail++] = np; }
    }
    return d[g];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_bfs_distance(const char *grid, int h, int w, const int *pos, int *buf)
{
    int n = h * w;
    int st = pos[0], g = pos[1];
    int *d = buf, *q = buf + n;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), vneg1, vl);
        i += (int)vl;
    }

    d[st] = 0;
    int head = 0, tail = 0;
    q[tail++] = st;

    while (head < tail) {
        int p = q[head++], y = p / w, x = p % w, np;

        int dp1 = d[p] + 1;

        np = p - w;
        if (y > 0 && d[np] < 0 && grid[np] != 'X') {
            d[np] = dp1;
            q[tail++] = np;
        }

        np = p + w;
        if (y + 1 < h && d[np] < 0 && grid[np] != 'X') {
            d[np] = dp1;
            q[tail++] = np;
        }

        np = p - 1;
        if (x > 0 && d[np] < 0 && grid[np] != 'X') {
            d[np] = dp1;
            q[tail++] = np;
        }

        np = p + 1;
        if (x + 1 < w && d[np] < 0 && grid[np] != 'X') {
            d[np] = dp1;
            q[tail++] = np;
        }
    }

    return d[g];
}
