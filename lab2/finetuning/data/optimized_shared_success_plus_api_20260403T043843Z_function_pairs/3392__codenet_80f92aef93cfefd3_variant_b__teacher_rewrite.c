/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3392
 * Dataset record id: teacher::codenet_80f92aef93cfefd3_variant_b::grounded_direct_v1
 * sample_id: codenet_80f92aef93cfefd3_variant_b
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
int augment_path_matrix(int n, int s, int t, int limit,
                        int residual[n][n], unsigned char used[n]) {
    if (n <= 0 || s < 0 || s >= n || t < 0 || t >= n || limit <= 0) {
        return 0;
    }

    int parent[n];
    int next_col[n];
    int path_cap[n];
    int stack[n];

    for (int i = 0; i < n; ++i) {
        used[i] = 0;
        parent[i] = -1;
        next_col[i] = 0;
        path_cap[i] = 0;
    }

    int top = 0;
    stack[top] = s;
    used[s] = 1;
    path_cap[s] = limit;

    while (top >= 0) {
        int v = stack[top];

        if (v == t) {
            int pushed = path_cap[t];
            int cur = t;
            while (parent[cur] != -1) {
                int p = parent[cur];
                residual[p][cur] -= pushed;
                residual[cur][p] += pushed;
                cur = p;
            }
            return pushed;
        }

        int advanced = 0;
        for (int base = next_col[v]; base < n && !advanced; base += 8) {
            int end = base + 8;
            if (end > n) {
                end = n;
            }
            for (int j = base; j < end; ++j) {
                next_col[v] = j + 1;
                int cap = residual[v][j];
                if (!used[j] && cap > 0) {
                    used[j] = 1;
                    parent[j] = v;
                    path_cap[j] = (path_cap[v] < cap) ? path_cap[v] : cap;
                    ++top;
                    stack[top] = j;
                    advanced = 1;
                    break;
                }
            }
        }

        if (!advanced) {
            --top;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int augment_path_matrix(int n, int s, int t, int limit, int residual[n][n], unsigned char used[n])
{
    if (n <= 0 || s < 0 || s >= n || t < 0 || t >= n || limit <= 0) {
        return 0;
    }

    int parent[n];
    int next_col[n];
    int path_cap[n];
    int stack[n];

    for (int i = 0; i < n; ++i) {
        used[i] = 0;
        parent[i] = -1;
        next_col[i] = 0;
        path_cap[i] = 0;
    }

    int top = 0;
    stack[top] = s;
    used[s] = 1;
    path_cap[s] = limit;

    while (top >= 0) {
        int v = stack[top];

        if (v == t) {
            int pushed = path_cap[t];
            int cur = t;
            while (parent[cur] != -1) {
                int p = parent[cur];
                residual[p][cur] -= pushed;
                residual[cur][p] += pushed;
                cur = p;
            }
            return pushed;
        }

        int advanced = 0;
        int base = next_col[v];
        while (base < n && !advanced) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - base));

            vint32m4_t vcap = __riscv_vle32_v_i32m4((const int32_t *)&residual[v][base], vl);
            vbool8_t m_cap = __riscv_vmsgt_vx_i32m4_b8(vcap, 0, vl);

            vuint8m1_t vused = __riscv_vle8_v_u8m1((const unsigned char *)(used + base), vl);
            vbool8_t m_unused = __riscv_vmseq_vx_u8m1_b8(vused, 0, vl);

            vbool8_t m = __riscv_vmand_mm_b8(m_cap, m_unused, vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) {
                int j = base + (int)idx;
                next_col[v] = j + 1;
                int cap = residual[v][j];
                used[j] = 1;
                parent[j] = v;
                path_cap[j] = (path_cap[v] < cap) ? path_cap[v] : cap;
                ++top;
                stack[top] = j;
                advanced = 1;
            } else {
                base += (int)vl;
                next_col[v] = base;
            }
        }

        if (!advanced) {
            --top;
        }
    }

    return 0;
}
