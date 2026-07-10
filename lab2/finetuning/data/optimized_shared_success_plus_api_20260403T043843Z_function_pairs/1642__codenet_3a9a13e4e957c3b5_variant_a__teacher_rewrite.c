/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1642
 * Dataset record id: teacher::codenet_3a9a13e4e957c3b5_variant_a::grounded_direct_v1
 * sample_id: codenet_3a9a13e4e957c3b5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int extract_positive_capacity_path(
    int n,
    int source,
    int sink,
    const int *row_ptr,
    const int *col_idx,
    const int *cap_matrix,
    int *parent,
    unsigned char *visited,
    int *queue,
    int queue_cap,
    int *path,
    int path_cap,
    int *bottleneck_out
) {
    int i;
    int head = 0;
    int tail = 0;
    int reached = 0;

    if (n <= 0 || source < 0 || source >= n || sink < 0 || sink >= n) return 0;
    if (queue_cap < n || path_cap < n) return 0;

    for (i = 0; i < n; ++i) {
        parent[i] = -1;
        visited[i] = 0;
    }

    visited[source] = 1;
    parent[source] = source;
    queue[tail++] = source;

    while (head < tail) {
        int u = queue[head++];
        int e;

        if (u == sink) {
            reached = 1;
            break;
        }

        for (e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = col_idx[e];
            int c;

            if (v < 0 || v >= n) continue;
            if (visited[v]) continue;

            c = cap_matrix[u * n + v];
            if (c <= 0) continue;

            visited[v] = 1;
            parent[v] = u;
            queue[tail++] = v;

            if (v == sink) {
                reached = 1;
                head = tail;
                break;
            }
        }
    }

    if (!reached || parent[sink] < 0) {
        if (bottleneck_out) *bottleneck_out = 0;
        return 0;
    }

    {
        int len = 0;
        int cur = sink;
        int bottleneck = 0x7fffffff;

        while (cur != source && len < path_cap) {
            int p = parent[cur];
            int c = cap_matrix[p * n + cur];
            path[len++] = cur;
            if (c < bottleneck) bottleneck = c;
            cur = p;
        }

        if (cur != source || len >= path_cap) {
            if (bottleneck_out) *bottleneck_out = 0;
            return 0;
        }

        path[len++] = source;

        for (i = 0; i < len / 2; ++i) {
            int tmp = path[i];
            path[i] = path[len - 1 - i];
            path[len - 1 - i] = tmp;
        }

        if (bottleneck_out) *bottleneck_out = bottleneck;
        return len;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_positive_capacity_path(int n, int source, int sink, const int *row_ptr, const int *col_idx, const int *cap_matrix, int *parent, unsigned char *visited, int *queue, int queue_cap, int *path, int path_cap, int *bottleneck_out)
{
    int i;
    int head = 0;
    int tail = 0;
    int reached = 0;

    if (n <= 0 || source < 0 || source >= n || sink < 0 || sink >= n) return 0;
    if (queue_cap < n || path_cap < n) return 0;

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(parent + i), vneg1, vl);
        i += (int)vl;
    }
    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(visited + i), vzero, vl);
        i += (int)vl;
    }

    visited[source] = 1;
    parent[source] = source;
    queue[tail++] = source;

    while (head < tail) {
        int u = queue[head++];
        int e;

        if (u == sink) {
            reached = 1;
            break;
        }

        for (e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = col_idx[e];
            int c;

            if (v < 0 || v >= n) continue;
            if (visited[v]) continue;

            c = cap_matrix[u * n + v];
            if (c <= 0) continue;

            visited[v] = 1;
            parent[v] = u;
            queue[tail++] = v;

            if (v == sink) {
                reached = 1;
                head = tail;
                break;
            }
        }
    }

    if (!reached || parent[sink] < 0) {
        if (bottleneck_out) *bottleneck_out = 0;
        return 0;
    }

    {
        int len = 0;
        int cur = sink;
        int bottleneck = 0x7fffffff;

        while (cur != source && len < path_cap) {
            int p = parent[cur];
            int c = cap_matrix[p * n + cur];
            path[len++] = cur;
            if (c < bottleneck) bottleneck = c;
            cur = p;
        }

        if (cur != source || len >= path_cap) {
            if (bottleneck_out) *bottleneck_out = 0;
            return 0;
        }

        path[len++] = source;

        for (i = 0; i < len / 2; ++i) {
            int tmp = path[i];
            path[i] = path[len - 1 - i];
            path[len - 1 - i] = tmp;
        }

        if (bottleneck_out) *bottleneck_out = bottleneck;
        return len;
    }
}
