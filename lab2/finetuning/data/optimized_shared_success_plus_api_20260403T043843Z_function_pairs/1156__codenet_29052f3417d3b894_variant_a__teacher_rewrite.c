/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1156
 * Dataset record id: teacher::codenet_29052f3417d3b894_variant_a::grounded_direct_v1
 * sample_id: codenet_29052f3417d3b894_variant_a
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
int find_stride_constrained_path(const int *values, int n, int source, int target, int stride, int max_delta, int *distance, int *queue_buf)
{
    int i;
    int head = 0;
    int tail = 0;

    if (values == 0 || distance == 0 || queue_buf == 0) {
        return 0;
    }
    if (n <= 0 || source < 0 || source >= n || target < 0 || target >= n || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        distance[i] = n + 1;
    }

    distance[source] = 0;
    queue_buf[tail++] = source;

    while (head < tail) {
        int u = queue_buf[head++];
        int base = values[u];
        int next_dist = distance[u] + 1;
        int offsets[4] = { -stride, -1, 1, stride };
        int k = 0;

        if (u == target) {
            break;
        }

        while (k < 4) {
            int v = u + offsets[k];
            if (v >= 0 && v < n) {
                int diff = values[v] - base;
                if (diff < 0) {
                    diff = -diff;
                }
                if (diff <= max_delta && next_dist < distance[v]) {
                    distance[v] = next_dist;
                    queue_buf[tail++] = v;
                }
            }
            ++k;
        }
    }

    return distance[target] <= n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_stride_constrained_path(const int *values, int n, int source, int target, int stride, int max_delta, int *distance, int *queue_buf)
{
    int head = 0;
    int tail = 0;

    if (values == 0 || distance == 0 || queue_buf == 0) {
        return 0;
    }
    if (n <= 0 || source < 0 || source >= n || target < 0 || target >= n || stride <= 0) {
        return 0;
    }

    int fill = n + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vfill = __riscv_vmv_v_x_i32m1(fill, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(distance + i, vfill, vl);
        i += (int)vl;
    }

    distance[source] = 0;
    queue_buf[tail++] = source;

    while (head < tail) {
        int u = queue_buf[head++];
        if (u == target) {
            break;
        }

        int base = values[u];
        int next_dist = distance[u] + 1;

        int v = u - stride;
        if ((unsigned)v < (unsigned)n) {
            int diff = values[v] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= max_delta && next_dist < distance[v]) {
                distance[v] = next_dist;
                queue_buf[tail++] = v;
            }
        }
        v = u - 1;
        if ((unsigned)v < (unsigned)n) {
            int diff = values[v] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= max_delta && next_dist < distance[v]) {
                distance[v] = next_dist;
                queue_buf[tail++] = v;
            }
        }
        v = u + 1;
        if ((unsigned)v < (unsigned)n) {
            int diff = values[v] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= max_delta && next_dist < distance[v]) {
                distance[v] = next_dist;
                queue_buf[tail++] = v;
            }
        }
        v = u + stride;
        if ((unsigned)v < (unsigned)n) {
            int diff = values[v] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= max_delta && next_dist < distance[v]) {
                distance[v] = next_dist;
                queue_buf[tail++] = v;
            }
        }
    }

    return distance[target] <= n;
}
