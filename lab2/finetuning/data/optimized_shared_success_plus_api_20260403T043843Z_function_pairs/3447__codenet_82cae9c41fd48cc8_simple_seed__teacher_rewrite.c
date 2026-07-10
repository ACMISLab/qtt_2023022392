/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3447
 * Dataset record id: teacher::codenet_82cae9c41fd48cc8_simple_seed::grounded_direct_v1
 * sample_id: codenet_82cae9c41fd48cc8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int bfs_simple_count_paths(const int *field, int h, int w, int *queue_xy, int max_q) {
    int head = 0;
    int tail = 0;
    int ans = 0;

    if (h <= 0 || w <= 0 || max_q <= 0 || field[0] != 0) {
        return 0;
    }

    queue_xy[0] = 0;
    queue_xy[1] = 0;
    tail = 1;

    while (head < tail) {
        int x = queue_xy[head * 2];
        int y = queue_xy[head * 2 + 1];
        head++;

        if (x == h - 1 && y == w - 1) {
            ans++;
            continue;
        }

        if (y + 1 < w && field[x * w + (y + 1)] == 0 && tail < max_q) {
            queue_xy[tail * 2] = x;
            queue_xy[tail * 2 + 1] = y + 1;
            tail++;
        }

        if (x + 1 < h && field[(x + 1) * w + y] == 0 && tail < max_q) {
            queue_xy[tail * 2] = x + 1;
            queue_xy[tail * 2 + 1] = y;
            tail++;
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_simple_count_paths(const int *field, int h, int w, int *queue_xy, int max_q)
{
    int head = 0;
    int tail = 0;
    int ans = 0;

    (void)__riscv_vsetvl_e32m1((size_t)-1);

    if (h <= 0 || w <= 0 || max_q <= 0 || field[0] != 0) {
        return 0;
    }

    queue_xy[0] = 0;
    queue_xy[1] = 0;
    tail = 1;

    while (head < tail) {
        int x = queue_xy[head * 2];
        int y = queue_xy[head * 2 + 1];
        head++;

        if (x == h - 1 && y == w - 1) {
            ans++;
            continue;
        }

        if (y + 1 < w && field[x * w + (y + 1)] == 0 && tail < max_q) {
            queue_xy[tail * 2] = x;
            queue_xy[tail * 2 + 1] = y + 1;
            tail++;
        }

        if (x + 1 < h && field[(x + 1) * w + y] == 0 && tail < max_q) {
            queue_xy[tail * 2] = x + 1;
            queue_xy[tail * 2 + 1] = y;
            tail++;
        }
    }

    return ans;
}
