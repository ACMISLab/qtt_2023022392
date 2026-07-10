/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6564
 * Dataset record id: teacher::codenet_214e83bdfbcaccaa_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_214e83bdfbcaccaa_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int climb_reachable_with_parent(int rows, int cols, const int *height,
                                int src_r, int src_c, int dst_r, int dst_c,
                                int *parent)
{
    int r, c, k;
    int src, dst, head, tail;
    int queue[rows * cols];
    int dr[4] = {-1, 1, 0, 0};
    int dc[4] = {0, 0, -1, 1};

    if (rows <= 0 || cols <= 0 || height == 0 || parent == 0)
        return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols)
        return 0;
    if (dst_r < 0 || dst_r >= rows || dst_c < 0 || dst_c >= cols)
        return 0;

    src = src_r * cols + src_c;
    dst = dst_r * cols + dst_c;
    head = 0;
    tail = 0;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            parent[r * cols + c] = -1;
        }
    }

    if (height[src] < 0 || height[dst] < 0)
        return 0;

    parent[src] = src;
    queue[tail++] = src;

    while (head < tail) {
        int cur = queue[head++];
        int cr = cur / cols;
        int cc = cur - cr * cols;

        if (cur == dst)
            return 1;

        for (k = 0; k < 4; ++k) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];
            int next, diff;

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols)
                continue;

            next = nr * cols + nc;
            if (parent[next] != -1 || height[next] < 0)
                continue;

            diff = height[next] - height[cur];
            if (diff < 0)
                diff = -diff;
            if (diff > 2)
                continue;

            parent[next] = cur;
            queue[tail++] = next;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int climb_reachable_with_parent(int rows, int cols, const int *height, int src_r, int src_c, int dst_r, int dst_c, int *parent)
{
    int r, c, k;
    int src, dst, head, tail;
    int queue[rows * cols];
    int dr[4] = {-1, 1, 0, 0};
    int dc[4] = {0, 0, -1, 1};

    if (rows <= 0 || cols <= 0 || height == 0 || parent == 0)
        return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols)
        return 0;
    if (dst_r < 0 || dst_r >= rows || dst_c < 0 || dst_c >= cols)
        return 0;

    src = src_r * cols + src_c;
    dst = dst_r * cols + dst_c;
    head = 0;
    tail = 0;

    {
        size_t total = (size_t)rows * (size_t)cols;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - i);
            vint32m1_t vneg = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(parent + i), vneg, vl);
            i += vl;
        }
    }

    if (height[src] < 0 || height[dst] < 0)
        return 0;

    parent[src] = src;
    queue[tail++] = src;

    while (head < tail) {
        int cur = queue[head++];
        int cr = cur / cols;
        int cc = cur - cr * cols;

        if (cur == dst)
            return 1;

        for (k = 0; k < 4; ++k) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];
            int next, diff;

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols)
                continue;

            next = nr * cols + nc;
            if (parent[next] != -1 || height[next] < 0)
                continue;

            diff = height[next] - height[cur];
            if (diff < 0)
                diff = -diff;
            if (diff > 2)
                continue;

            parent[next] = cur;
            queue[tail++] = next;
        }
    }

    return 0;
}
