/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3514
 * Dataset record id: teacher::codenet_863409a701f3045a_variant_b::grounded_direct_v1
 * sample_id: codenet_863409a701f3045a_variant_b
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
int propagate_wavefront_height(const int *height, int rows, int cols, int sr, int sc, int tr, int tc, int max_delta, int *dist, int *queue) {
    int total = rows * cols;
    if (rows <= 0 || cols <= 0 || max_delta < 0) return -1;
    if (sr < 0 || sr >= rows || sc < 0 || sc >= cols) return -1;
    if (tr < 0 || tr >= rows || tc < 0 || tc >= cols) return -1;

    int start = sr * cols + sc;
    int target = tr * cols + tc;
    if (height[start] < 0 || height[target] < 0) return -1;

    int unreachable = total + 1;
    for (int i = 0; i < total; ++i) {
        dist[i] = unreachable;
    }

    int head = 0;
    int tail = 0;
    queue[tail++] = start;
    dist[start] = 0;

    while (head < tail) {
        int u = queue[head++];
        if (u == target) break;

        int r = u / cols;
        int c = u - r * cols;
        int base_h = height[u];
        int next_step = dist[u] + 1;

        for (int dir = 0; dir < 4; ++dir) {
            int nr, nc;
            if (dir == 0) {
                nr = r - 1; nc = c;
            } else if (dir == 1) {
                nr = r + 1; nc = c;
            } else if (dir == 2) {
                nr = r; nc = c - 1;
            } else {
                nr = r; nc = c + 1;
            }

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;

            int v = nr * cols + nc;
            if (height[v] < 0) continue;

            int diff = height[v] - base_h;
            if (diff < 0) diff = -diff;
            if (diff > max_delta) continue;

            if (dist[v] > next_step) {
                dist[v] = next_step;
                queue[tail++] = v;
            }
        }
    }

    return (dist[target] == unreachable) ? -1 : dist[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_wavefront_height(const int *height, int rows, int cols, int sr, int sc, int tr, int tc, int max_delta, int *dist, int *queue)
{
    int total = rows * cols;
    if (rows <= 0 || cols <= 0 || max_delta < 0) return -1;
    if (sr < 0 || sr >= rows || sc < 0 || sc >= cols) return -1;
    if (tr < 0 || tr >= rows || tc < 0 || tc >= cols) return -1;

    int start = sr * cols + sc;
    int target = tr * cols + tc;
    if (height[start] < 0 || height[target] < 0) return -1;

    int unreachable = total + 1;
    int i = 0;
    int32_t *dist32 = (int32_t *)dist;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t v_unreachable = __riscv_vmv_v_x_i32m8(unreachable, vl);
        __riscv_vse32_v_i32m8(dist32 + i, v_unreachable, vl);
        i += (int)vl;
    }

    int head = 0;
    int tail = 0;
    queue[tail++] = start;
    dist[start] = 0;

    while (head < tail) {
        int u = queue[head++];
        if (u == target) break;

        int r = u / cols;
        int c = u - r * cols;
        int base_h = height[u];
        int next_step = dist[u] + 1;

        for (int dir = 0; dir < 4; ++dir) {
            int nr, nc;
            if (dir == 0) {
                nr = r - 1;
                nc = c;
            } else if (dir == 1) {
                nr = r + 1;
                nc = c;
            } else if (dir == 2) {
                nr = r;
                nc = c - 1;
            } else {
                nr = r;
                nc = c + 1;
            }

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;

            int v = nr * cols + nc;
            if (height[v] < 0) continue;

            int diff = height[v] - base_h;
            if (diff < 0) diff = -diff;
            if (diff > max_delta) continue;

            if (dist[v] > next_step) {
                dist[v] = next_step;
                queue[tail++] = v;
            }
        }
    }

    return (dist[target] == unreachable) ? -1 : dist[target];
}
