/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3390
 * Dataset record id: teacher::codenet_80d68eac82f9690f_variant_b::grounded_direct_v1
 * sample_id: codenet_80d68eac82f9690f_variant_b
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
void accumulate_graph_patch_scores(const int *adj, int n, int root, int *parent, int *depth, int *score) {
    if (!adj || !parent || !depth || !score || n <= 0 || root < 0 || root >= n) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        depth[i] = -1;
        score[i] = 0;
    }

    int stack[n];
    int next_col[n];
    int top = 0;

    stack[0] = root;
    next_col[0] = 0;
    parent[root] = root;
    depth[root] = 0;

    while (top >= 0) {
        int u = stack[top];
        if (next_col[top] < n) {
            int v = next_col[top]++;
            if (adj[u * n + v] != 0 && v != parent[u] && parent[v] == -1) {
                parent[v] = u;
                depth[v] = depth[u] + 1;
                ++top;
                stack[top] = v;
                next_col[top] = 0;
            }
        } else {
            --top;
        }
    }

    for (int u = 0; u < n; ++u) {
        if (depth[u] < 0) {
            continue;
        }

        int r0 = (u > 0) ? (u - 1) : 0;
        int r1 = (u + 1 < n) ? (u + 1) : (n - 1);
        int local = 0;

        for (int r = r0; r <= r1; ++r) {
            const int *row = adj + r * n;
            int c = 0;
            for (; c + 3 < n; c += 4) {
                if (row[c] && depth[c] >= 0) local += depth[c] + 1;
                if (row[c + 1] && depth[c + 1] >= 0) local += depth[c + 1] + 1;
                if (row[c + 2] && depth[c + 2] >= 0) local += depth[c + 2] + 1;
                if (row[c + 3] && depth[c + 3] >= 0) local += depth[c + 3] + 1;
            }
            for (; c < n; ++c) {
                if (row[c] && depth[c] >= 0) {
                    local += depth[c] + 1;
                }
            }
        }

        score[u] = local;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_graph_patch_scores(const int *adj, int n, int root, int *parent, int *depth, int *score)
{
    if (!adj || !parent || !depth || !score || n <= 0 || root < 0 || root >= n) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        depth[i] = -1;
        score[i] = 0;
    }

    int stack[n];
    int next_col[n];
    int top = 0;

    stack[0] = root;
    next_col[0] = 0;
    parent[root] = root;
    depth[root] = 0;

    while (top >= 0) {
        int u = stack[top];
        if (next_col[top] < n) {
            int v = next_col[top]++;
            if (adj[u * n + v] != 0 && v != parent[u] && parent[v] == -1) {
                parent[v] = u;
                depth[v] = depth[u] + 1;
                ++top;
                stack[top] = v;
                next_col[top] = 0;
            }
        } else {
            --top;
        }
    }

    for (int u = 0; u < n; ++u) {
        if (depth[u] < 0) {
            continue;
        }

        int r0 = (u > 0) ? (u - 1) : 0;
        int r1 = (u + 1 < n) ? (u + 1) : (n - 1);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int r = r0; r <= r1; ++r) {
            const int *row = adj + r * n;
            int c = 0;
            while (c < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));

                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                vint32m1_t vdep = __riscv_vle32_v_i32m1((const int32_t *)(depth + c), vl);

                vbool32_t m_row = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);
                vbool32_t m_dep = __riscv_vmsge_vx_i32m1_b32(vdep, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_row, m_dep, vl);

                vint32m1_t vdep1 = __riscv_vadd_vx_i32m1(vdep, 1, vl);
                vbool32_t m_inv = __riscv_vmnot_m_b32(m, vl);
                vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(vdep1, 0, m_inv, vl);

                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vadd, vl);

                c += (int)vl;
            }
        }

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, (size_t)1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero32, vlmax);
        score[u] = __riscv_vmv_x_s_i32m1_i32(vred);
    }
}
