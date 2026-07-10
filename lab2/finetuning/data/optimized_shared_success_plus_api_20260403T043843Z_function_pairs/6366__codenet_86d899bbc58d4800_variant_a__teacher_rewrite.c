/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6366
 * Dataset record id: teacher::codenet_86d899bbc58d4800_variant_a::skeleton_first_v1
 * sample_id: codenet_86d899bbc58d4800_variant_a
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
long long augment_chain_reduce(
    int source,
    int sink,
    int node_count,
    int edge_count,
    const int *parent_node,
    const int *parent_edge,
    const int *reverse_edge,
    const long long *capacity,
    long long *flow,
    long long flow_limit
) {
    if (!parent_node || !parent_edge || !reverse_edge || !capacity || !flow) return 0;
    if (source < 0 || source >= node_count || sink < 0 || sink >= node_count) return 0;
    if (source == sink) return (flow_limit > 0) ? flow_limit : 0;

    long long pushed = (flow_limit >= 0) ? flow_limit : 0x7fffffffffffffffLL;
    int v = sink;
    int depth = 0;

    for (; v != source && depth < node_count; ++depth) {
        int e = parent_edge[v];
        if (e < 0 || e >= edge_count) return 0;

        long long residual = capacity[e] - flow[e];
        if (residual <= 0) return 0;
        if (residual < pushed) pushed = residual;

        v = parent_node[v];
        if (v < 0 || v >= node_count) return 0;
    }

    if (v != source || pushed <= 0) return 0;

    v = sink;
    for (int i = 0; i < depth; ++i) {
        int e = parent_edge[v];
        int re = reverse_edge[e];

        flow[e] += pushed;
        if (re >= 0 && re < edge_count) {
            flow[re] -= pushed;
        }

        v = parent_node[v];
    }

    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long augment_chain_reduce(int source, int sink, int node_count, int edge_count, const int *parent_node, const int *parent_edge, const int *reverse_edge, const long long *capacity, long long *flow, long long flow_limit)
{
    if (!parent_node || !parent_edge || !reverse_edge || !capacity || !flow) return 0;
    if (source < 0 || source >= node_count || sink < 0 || sink >= node_count) return 0;
    if (source == sink) return (flow_limit > 0) ? flow_limit : 0;

    long long pushed = (flow_limit >= 0) ? flow_limit : 0x7fffffffffffffffLL;
    int path_edges[node_count];
    int depth = 0;
    int v = sink;

    for (; v != source && depth < node_count; ++depth) {
        int e = parent_edge[v];
        if (e < 0 || e >= edge_count) return 0;
        path_edges[depth] = e;

        long long residual = capacity[e] - flow[e];
        if (residual <= 0) return 0;
        if (residual < pushed) pushed = residual;

        v = parent_node[v];
        if (v < 0 || v >= node_count) return 0;
    }

    if (v != source || pushed <= 0) return 0;

    for (int i = 0; i < depth; ) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(depth - i));
        vuint32m1_t vedge = __riscv_vle32_v_u32m1((const uint32_t *)(path_edges + i), vl);
        vuint64m2_t vidx = __riscv_vwcvtu_x_x_v_u64m2(vedge, vl);
        vidx = __riscv_vmul_vx_u64m2(vidx, (uint64_t)sizeof(long long), vl);

        vint64m2_t vf = __riscv_vluxei64_v_i64m2((const int64_t *)flow, vidx, vl);
        vf = __riscv_vadd_vx_i64m2(vf, (int64_t)pushed, vl);
        __riscv_vsuxei64_v_i64m2((int64_t *)flow, vidx, vf, vl);
        i += (int)vl;
    }

    for (int i = 0; i < depth; ++i) {
        int re = reverse_edge[path_edges[i]];
        if (re >= 0 && re < edge_count) {
            flow[re] -= pushed;
        }
    }

    return pushed;
}
