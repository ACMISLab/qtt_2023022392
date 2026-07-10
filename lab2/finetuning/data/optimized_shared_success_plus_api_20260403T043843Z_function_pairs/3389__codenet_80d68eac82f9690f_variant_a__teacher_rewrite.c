/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3389
 * Dataset record id: teacher::codenet_80d68eac82f9690f_variant_a::grounded_direct_v1
 * sample_id: codenet_80d68eac82f9690f_variant_a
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
long long aggregate_tree_signal(int n, const int *row_ptr, const int *edge_data, int edge_stride, const int *node_value, int root, int *parent, int *order, int *stack, long long *subtree_sum) {
    if (n <= 0 || row_ptr == 0 || edge_data == 0 || node_value == 0 || parent == 0 || order == 0 || stack == 0 || subtree_sum == 0) {
        return 0;
    }
    if (root < 0 || root >= n || edge_stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        parent[i] = -2;
        subtree_sum[i] = (long long)node_value[i];
    }

    int top = 0;
    int ord_size = 0;
    stack[top++] = root;
    parent[root] = -1;

    while (top > 0) {
        int u = stack[--top];
        order[ord_size++] = u;

        for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = edge_data[e * edge_stride];
            if (v < 0 || v >= n) {
                continue;
            }
            if (v == parent[u]) {
                continue;
            }
            if (parent[v] != -2) {
                continue;
            }
            parent[v] = u;
            stack[top++] = v;
        }
    }

    long long gain = 0;
    for (int i = ord_size - 1; i >= 0; --i) {
        int u = order[i];
        int p = parent[u];
        if (p >= 0 && subtree_sum[u] > 0) {
            subtree_sum[p] += subtree_sum[u];
            gain += subtree_sum[u];
        }
    }

    return gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long aggregate_tree_signal(int n, const int *row_ptr, const int *edge_data, int edge_stride, const int *node_value, int root, int *parent, int *order, int *stack, long long *subtree_sum)
{
    if (n <= 0 || row_ptr == 0 || edge_data == 0 || node_value == 0 || parent == 0 || order == 0 || stack == 0 || subtree_sum == 0) {
        return 0;
    }
    if (root < 0 || root >= n || edge_stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v_parent = __riscv_vmv_v_x_i32m1(-2, vl);
        __riscv_vse32_v_i32m1((int *)(parent + i), v_parent, vl);

        vint32m1_t v_nv = __riscv_vle32_v_i32m1((const int *)(node_value + i), vl);
        vint64m2_t v_nv64 = __riscv_vwadd_vx_i64m2(v_nv, 0, vl);
        __riscv_vse64_v_i64m2((long *)(subtree_sum + i), v_nv64, vl);
        i += (int)vl;
    }

    int top = 0;
    int ord_size = 0;
    stack[top++] = root;
    parent[root] = -1;

    while (top > 0) {
        int u = stack[--top];
        order[ord_size++] = u;

        for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = edge_data[e * edge_stride];
            if (v < 0 || v >= n) {
                continue;
            }
            if (v == parent[u]) {
                continue;
            }
            if (parent[v] != -2) {
                continue;
            }
            parent[v] = u;
            stack[top++] = v;
        }
    }

    long long gain = 0;
    for (int k = ord_size - 1; k >= 0; --k) {
        int u = order[k];
        int p = parent[u];
        if (p >= 0 && subtree_sum[u] > 0) {
            subtree_sum[p] += subtree_sum[u];
            gain += subtree_sum[u];
        }
    }

    return gain;
}
