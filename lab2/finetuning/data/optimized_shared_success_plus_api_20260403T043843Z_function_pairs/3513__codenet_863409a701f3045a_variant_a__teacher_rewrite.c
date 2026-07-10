/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3513
 * Dataset record id: teacher::codenet_863409a701f3045a_variant_a::grounded_direct_v1
 * sample_id: codenet_863409a701f3045a_variant_a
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
int propagate_residual_levels(
    int node_count,
    const int *row_ptr,
    const int *col_idx,
    const int *capacity,
    const int *flow,
    int source,
    int target,
    int *level,
    int *queue_buf
) {
    int i;
    int residual_sum = 0;
    int head = 0;
    int tail = 0;
    int unreachable = node_count + 7;

    for (i = 0; i < node_count; ++i) {
        level[i] = unreachable;
    }

    level[source] = 0;
    queue_buf[tail++] = source;

    while (head < tail) {
        int u = queue_buf[head++];
        int begin = row_ptr[u];
        int end = row_ptr[u + 1];
        int next_level = level[u] + 1;

        for (i = begin; i < end; ++i) {
            int v = col_idx[i];
            int remain = capacity[i] - flow[i];
            if (remain > 0 && next_level < level[v]) {
                level[v] = next_level;
                queue_buf[tail++] = v;
                residual_sum += remain;
            }
        }

        if (level[target] <= next_level) {
            break;
        }
    }

    if (level[target] == unreachable) {
        return -1;
    }
    return residual_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_residual_levels(int node_count, const int *row_ptr, const int *col_idx, const int *capacity, const int *flow, int source, int target, int *level, int *queue_buf)
{
    int residual_sum = 0;
    int head = 0;
    int tail = 0;
    int unreachable = node_count + 7;

    for (int i = 0; i < node_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(node_count - i));
        vint32m1_t vunreachable = __riscv_vmv_v_x_i32m1(unreachable, vl);
        __riscv_vse32_v_i32m1(level + i, vunreachable, vl);
        i += (int)vl;
    }

    level[source] = 0;
    queue_buf[tail++] = source;

    while (head < tail) {
        int u = queue_buf[head++];
        int begin = row_ptr[u];
        int end = row_ptr[u + 1];
        int next_level = level[u] + 1;

        for (int i = begin; i < end; ++i) {
            int v = col_idx[i];
            int remain = capacity[i] - flow[i];
            if (remain > 0 && next_level < level[v]) {
                level[v] = next_level;
                queue_buf[tail++] = v;
                residual_sum += remain;
            }
        }

        if (level[target] <= next_level) {
            break;
        }
    }

    if (level[target] == unreachable) {
        return -1;
    }
    return residual_sum;
}
