/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3155
 * Dataset record id: teacher::codenet_77c106bcde35ce30_variant_a::grounded_direct_v1
 * sample_id: codenet_77c106bcde35ce30_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int heavy_first_strided_reduce(
    int n,
    int root,
    const int *row_ptr,
    const int *col_idx,
    const int *heavy_child,
    const int *values,
    int stride,
    int *parent,
    int *visit_order,
    int *path_accum,
    int *stack_node,
    int *stack_state,
    int *stack_edge
) {
    if (n <= 0 || root < 0 || root >= n || row_ptr == 0 || col_idx == 0 ||
        heavy_child == 0 || values == 0 || parent == 0 || visit_order == 0 ||
        path_accum == 0 || stack_node == 0 || stack_state == 0 || stack_edge == 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        parent[i] = -2;
        path_accum[i] = 0;
    }

    int top = 0;
    int visited = 0;
    int reduced = 0;

    parent[root] = -1;
    stack_node[0] = root;
    stack_state[0] = 0;
    stack_edge[0] = row_ptr[root];

    while (top >= 0) {
        int u = stack_node[top];

        if (stack_state[top] == 0) {
            visit_order[visited] = u;
            if ((visited % stride) == 0) {
                reduced += values[u];
            }
            visited++;

            int p0 = parent[u];
            if (p0 >= 0 && heavy_child[p0] == u) {
                path_accum[u] = path_accum[p0] + values[u];
            } else {
                path_accum[u] = values[u];
            }

            int hc0 = heavy_child[u];
            if (hc0 >= 0 && hc0 < n && hc0 != p0 && parent[hc0] == -2) {
                stack_state[top] = 1;
                parent[hc0] = u;
                ++top;
                stack_node[top] = hc0;
                stack_state[top] = 0;
                stack_edge[top] = row_ptr[hc0];
                continue;
            }

            stack_state[top] = 1;
        }

        int p = parent[u];
        int hc = heavy_child[u];
        int idx = stack_edge[top];
        int end = row_ptr[u + 1];
        int pushed = 0;

        while (idx < end) {
            int v = col_idx[idx++];
            if (v == p || v == hc || v < 0 || v >= n || parent[v] != -2) {
                continue;
            }
            parent[v] = u;
            stack_edge[top] = idx;
            ++top;
            stack_node[top] = v;
            stack_state[top] = 0;
            stack_edge[top] = row_ptr[v];
            pushed = 1;
            break;
        }

        if (!pushed) {
            --top;
        }
    }

    for (int i = stride - 1; i < visited; i += stride) {
        int u = visit_order[i];
        if (path_accum[u] > values[u]) {
            reduced += path_accum[u] - values[u];
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int heavy_first_strided_reduce(int n, int root, const int *row_ptr, const int *col_idx, const int *heavy_child, const int *values, int stride, int *parent, int *visit_order, int *path_accum, int *stack_node, int *stack_state, int *stack_edge)
{
    if (n <= 0 || root < 0 || root >= n || row_ptr == 0 || col_idx == 0 ||
        heavy_child == 0 || values == 0 || parent == 0 || visit_order == 0 ||
        path_accum == 0 || stack_node == 0 || stack_state == 0 || stack_edge == 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg2 = __riscv_vmv_v_x_i32m1(-2, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(parent + i, vneg2, vl);
        __riscv_vse32_v_i32m1(path_accum + i, vzero, vl);
        i += (int)vl;
    }

    int top = 0;
    int visited = 0;
    int reduced = 0;

    parent[root] = -1;
    stack_node[0] = root;
    stack_state[0] = 0;
    stack_edge[0] = row_ptr[root];

    while (top >= 0) {
        int u = stack_node[top];

        if (stack_state[top] == 0) {
            visit_order[visited] = u;
            visited++;

            int p0 = parent[u];
            if (p0 >= 0 && heavy_child[p0] == u) {
                path_accum[u] = path_accum[p0] + values[u];
            } else {
                path_accum[u] = values[u];
            }

            {
                int hc0 = heavy_child[u];
                if (hc0 >= 0 && hc0 < n && hc0 != p0 && parent[hc0] == -2) {
                    stack_state[top] = 1;
                    parent[hc0] = u;
                    ++top;
                    stack_node[top] = hc0;
                    stack_state[top] = 0;
                    stack_edge[top] = row_ptr[hc0];
                    continue;
                }
            }

            stack_state[top] = 1;
        }

        {
            int p = parent[u];
            int hc = heavy_child[u];
            int idx = stack_edge[top];
            int end = row_ptr[u + 1];
            int pushed = 0;

            while (idx < end) {
                int v = col_idx[idx++];
                if (v == p || v == hc || v < 0 || v >= n || parent[v] != -2) {
                    continue;
                }
                parent[v] = u;
                stack_edge[top] = idx;
                ++top;
                stack_node[top] = v;
                stack_state[top] = 0;
                stack_edge[top] = row_ptr[v];
                pushed = 1;
                break;
            }

            if (!pushed) {
                --top;
            }
        }
    }

    {
        int count = (visited + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vu = __riscv_vlse32_v_i32m1(visit_order + i * stride, byte_stride, vl);

            vuint32m1_t v_u = __riscv_vreinterpret_v_i32m1_u32m1(vu);
            vuint32m1_t v_off = __riscv_vsll_vx_u32m1(v_u, 2, vl);
            vint32m1_t v_val = __riscv_vloxei32_v_i32m1(values, v_off, vl);

            v_sum = __riscv_vadd_vv_i32m1_tu(v_sum, v_sum, v_val, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_sum, v_zero, vlmax);
        reduced += __riscv_vmv_x_s_i32m1_i32(v_red);
    }

    for (int i = stride - 1; i < visited; i += stride) {
        int u = visit_order[i];
        if (path_accum[u] > values[u]) {
            reduced += path_accum[u] - values[u];
        }
    }

    return reduced;
}
