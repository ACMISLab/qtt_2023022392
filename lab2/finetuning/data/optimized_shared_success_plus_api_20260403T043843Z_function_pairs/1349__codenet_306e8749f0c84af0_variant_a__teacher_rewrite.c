/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1349
 * Dataset record id: teacher::codenet_306e8749f0c84af0_variant_a::grounded_direct_v1
 * sample_id: codenet_306e8749f0c84af0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int apply_sparse_updates_and_reduce(
    int *tree,
    int tree_nodes,
    int first_leaf,
    int leaf_count,
    const int *indices,
    const int *values,
    int n_updates,
    int stride,
    int upper_bound
) {
    if (!tree || !indices || !values || tree_nodes <= 0 || leaf_count <= 0 || first_leaf < 0 || n_updates < 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int u = 0;
    while (u < n_updates) {
        int p = indices[u];
        if (p >= 0 && p < leaf_count) {
            int node = first_leaf + p;
            if (node < tree_nodes) {
                int cur = tree[node];
                int incoming = values[u];
                tree[node] = (incoming < cur) ? incoming : (cur + (incoming - cur) / 2);

                int child = node;
                while (child > 0) {
                    int parent = (child - 1) / 2;
                    int left = parent * 2 + 1;
                    int right = left + 1;
                    if (right >= tree_nodes) {
                        break;
                    }
                    tree[parent] = (tree[left] < tree[right]) ? tree[left] : tree[right];
                    child = parent;
                }
            }
        }
        u++;
    }

    int reduced = 0;
    int i = 0;
    while (i < leaf_count) {
        int node = first_leaf + i;
        if (node >= tree_nodes) {
            break;
        }

        int v = tree[node];
        if (v > upper_bound) {
            reduced += v - upper_bound;
            tree[node] = upper_bound;

            int child = node;
            while (child > 0) {
                int parent = (child - 1) / 2;
                int left = parent * 2 + 1;
                int right = left + 1;
                if (right >= tree_nodes) {
                    break;
                }
                tree[parent] = (tree[left] < tree[right]) ? tree[left] : tree[right];
                child = parent;
            }
        } else {
            reduced += v;
        }

        i += stride;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_sparse_updates_and_reduce(int *tree, int tree_nodes, int first_leaf, int leaf_count, const int *indices, const int *values, int n_updates, int stride, int upper_bound)
{
    if (!tree || !indices || !values || tree_nodes <= 0 || leaf_count <= 0 || first_leaf < 0 || n_updates < 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int u = 0;
    while (u < n_updates) {
        int p = indices[u];
        if (p >= 0 && p < leaf_count) {
            int node = first_leaf + p;
            if (node < tree_nodes) {
                int cur = tree[node];
                int incoming = values[u];
                tree[node] = (incoming < cur) ? incoming : (cur + (incoming - cur) / 2);

                int child = node;
                while (child > 0) {
                    int parent = (child - 1) / 2;
                    int left = parent * 2 + 1;
                    int right = left + 1;
                    if (right >= tree_nodes) {
                        break;
                    }
                    tree[parent] = (tree[left] < tree[right]) ? tree[left] : tree[right];
                    child = parent;
                }
            }
        }
        u++;
    }

    int reduced = 0;

    int effective_count = leaf_count;
    int max_count = tree_nodes - first_leaf;
    if (max_count < effective_count) {
        effective_count = max_count;
    }
    if (effective_count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int lane_count = (effective_count + stride - 1) / stride;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)lane_count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < effective_count; ) {
        int remaining_lanes = (effective_count - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_lanes);

        const int32_t *base = (const int32_t *)(tree + first_leaf + i);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t gt_ub = __riscv_vmsgt_vx_i32m1_b32(v, upper_bound, vl);
        vint32m1_t v_excess = __riscv_vsub_vx_i32m1(v, upper_bound, vl);
        vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(v, v_excess, gt_ub, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v_contrib, vl);

        for (vbool32_t todo = gt_ub;;) {
            long pos = __riscv_vfirst_m_b32(todo, vl);
            if (pos < 0) {
                break;
            }

            int node = first_leaf + i + (int)pos * stride;
            tree[node] = upper_bound;

            int child = node;
            while (child > 0) {
                int parent = (child - 1) / 2;
                int left = parent * 2 + 1;
                int right = left + 1;
                if (right >= tree_nodes) {
                    break;
                }
                int best = tree[left];
                int rv = tree[right];
                tree[parent] = (rv < best) ? rv : best;
                child = parent;
            }

            vbool32_t first = __riscv_vmsof_m_b32(todo, vl);
            todo = __riscv_vmxor_mm_b32(todo, first, vl);
        }

        i += (int)vl * stride;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero1, vlmax);
    reduced = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return reduced;
}
