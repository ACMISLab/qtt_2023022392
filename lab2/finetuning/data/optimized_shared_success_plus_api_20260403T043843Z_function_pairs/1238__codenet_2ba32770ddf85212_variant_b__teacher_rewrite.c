/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1238
 * Dataset record id: teacher::codenet_2ba32770ddf85212_variant_b::grounded_direct_v1
 * sample_id: codenet_2ba32770ddf85212_variant_b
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
long long residual_max_flow_scalar(int nodes, int source, int sink, long long capacity[nodes][nodes]) {
    if (nodes <= 0 || source < 0 || sink < 0 || source >= nodes || sink >= nodes || source == sink) {
        return 0LL;
    }

    long long total_flow = 0LL;

    for (;;) {
        int parent[nodes];
        int visited[nodes];
        int queue[nodes];

        for (int i = 0; i < nodes; ++i) {
            parent[i] = -1;
            visited[i] = 0;
        }

        int head = 0;
        int tail = 0;
        queue[tail++] = source;
        visited[source] = 1;

        while (head < tail && !visited[sink]) {
            int u = queue[head++];

            for (int v = 0; v < nodes; ++v) {
                if (!visited[v] && capacity[u][v] > 0LL) {
                    visited[v] = 1;
                    parent[v] = u;
                    queue[tail++] = v;
                    if (v == sink) {
                        break;
                    }
                }
            }
        }

        if (!visited[sink]) {
            break;
        }

        long long path_flow = 0LL;
        int v = sink;
        while (v != source) {
            int u = parent[v];
            if (path_flow == 0LL || capacity[u][v] < path_flow) {
                path_flow = capacity[u][v];
            }
            v = u;
        }

        v = sink;
        while (v != source) {
            int u = parent[v];
            capacity[u][v] -= path_flow;
            capacity[v][u] += path_flow;
            v = u;
        }

        total_flow += path_flow;
    }

    return total_flow;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long residual_max_flow_scalar(int nodes, int source, int sink, long long capacity[nodes][nodes])
{
    if (nodes <= 0 || source < 0 || sink < 0 || source >= nodes || sink >= nodes || source == sink) {
        return 0LL;
    }

    long long total_flow = 0LL;

    for (;;) {
        int64_t parent[nodes];
        int64_t visited[nodes];
        int queue[nodes];

        for (int i = 0; i < nodes;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(nodes - i));
            vint64m1_t p_init = __riscv_vmv_v_x_i64m1(-1LL, vl);
            vint64m1_t v_init = __riscv_vmv_v_x_i64m1(0LL, vl);
            __riscv_vse64_v_i64m1(&parent[i], p_init, vl);
            __riscv_vse64_v_i64m1(&visited[i], v_init, vl);
            i += (int)vl;
        }

        int head = 0;
        int tail = 0;
        queue[tail++] = source;
        visited[source] = 1;

        while (head < tail && visited[sink] == 0) {
            int u = queue[head++];

            for (int vbase = 0; vbase < nodes && visited[sink] == 0;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(nodes - vbase));
                vint64m1_t cap_vec = __riscv_vle64_v_i64m1((const int64_t *)&capacity[u][vbase], vl);
                vint64m1_t vis_vec = __riscv_vle64_v_i64m1(&visited[vbase], vl);
                vbool64_t has_cap = __riscv_vmsgt_vx_i64m1_b64(cap_vec, 0LL, vl);
                vbool64_t unvis = __riscv_vmseq_vx_i64m1_b64(vis_vec, 0LL, vl);
                vbool64_t m = __riscv_vmand_mm_b64(has_cap, unvis, vl);

                while (visited[sink] == 0) {
                    long idx = __riscv_vfirst_m_b64(m, vl);
                    if (idx < 0) {
                        break;
                    }
                    int v = vbase + (int)idx;
                    visited[v] = 1;
                    parent[v] = (int64_t)u;
                    queue[tail++] = v;
                    vbool64_t first = __riscv_vmsof_m_b64(m, vl);
                    m = __riscv_vmxor_mm_b64(m, first, vl);
                }

                vbase += (int)vl;
            }
        }

        if (visited[sink] == 0) {
            break;
        }

        long long path_flow = 0LL;
        int v = sink;
        while (v != source) {
            int u = (int)parent[v];
            long long cap_uv = capacity[u][v];
            if (path_flow == 0LL || cap_uv < path_flow) {
                path_flow = cap_uv;
            }
            v = u;
        }

        v = sink;
        while (v != source) {
            int u = (int)parent[v];
            capacity[u][v] -= path_flow;
            capacity[v][u] += path_flow;
            v = u;
        }

        total_flow += path_flow;
    }

    return total_flow;
}
