/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2551
 * Dataset record id: teacher::codenet_5bf0f538e0906872_variant_b::grounded_direct_v1
 * sample_id: codenet_5bf0f538e0906872_variant_b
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
int bfs_capacity_frontier(int n,
                          const int capacities[n][n],
                          int source,
                          int max_hops,
                          int parent[n],
                          int bottleneck[n],
                          int depth[n]) {
    if (n <= 0 || source < 0 || source >= n || max_hops < 0) {
        return 0;
    }

    int visited[n];
    int queue[n];
    int head = 0;
    int tail = 0;

    for (int i = 0; i < n; ++i) {
        visited[i] = 0;
        parent[i] = -1;
        bottleneck[i] = 0;
        depth[i] = -1;
    }

    visited[source] = 1;
    depth[source] = 0;
    bottleneck[source] = 0x7fffffff;
    queue[tail++] = source;

    while (head < tail) {
        int u = queue[head++];

        if (depth[u] >= max_hops) {
            continue;
        }

        for (int v = 0; v < n; ++v) {
            int edge_cap = capacities[u][v];
            if (edge_cap <= 0 || visited[v]) {
                continue;
            }

            visited[v] = 1;
            parent[v] = u;
            depth[v] = depth[u] + 1;
            bottleneck[v] = (bottleneck[u] < edge_cap) ? bottleneck[u] : edge_cap;
            queue[tail++] = v;
        }
    }

    int reached = 0;
    for (int i = 0; i < n; ++i) {
        if (i != source && visited[i]) {
            reached++;
        }
    }

    return reached;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_capacity_frontier(int n, const int capacities[n][n], int source, int max_hops, int parent[n], int bottleneck[n], int depth[n])
{
    if (n <= 0 || source < 0 || source >= n || max_hops < 0) {
        return 0;
    }

    int visited[n];
    int queue[n];
    int head = 0;
    int tail = 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)&visited[i], vzero, vl);
        __riscv_vse32_v_i32m1((int32_t *)&parent[i], vneg1, vl);
        __riscv_vse32_v_i32m1((int32_t *)&bottleneck[i], vzero, vl);
        __riscv_vse32_v_i32m1((int32_t *)&depth[i], vneg1, vl);
        i += (int)vl;
    }

    visited[source] = 1;
    depth[source] = 0;
    bottleneck[source] = 0x7fffffff;
    queue[tail++] = source;

    while (head < tail) {
        int u = queue[head++];

        if (depth[u] >= max_hops) {
            continue;
        }

        const int *row = capacities[u];
        int depth_next = depth[u] + 1;
        int bn_u = bottleneck[u];

        for (int v = 0; v < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));

            vint32m1_t vcap = __riscv_vle32_v_i32m1((const int32_t *)(row + v), vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcap, 0, vl);

            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)&visited[v], vl);
            vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
            vbool32_t maccept = __riscv_vmand_mm_b32(mpos, munvis, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1_m(maccept, (int32_t *)&visited[v], vone, vl);

            vint32m1_t vu = __riscv_vmv_v_x_i32m1(u, vl);
            __riscv_vse32_v_i32m1_m(maccept, (int32_t *)&parent[v], vu, vl);

            vint32m1_t vdepth = __riscv_vmv_v_x_i32m1(depth_next, vl);
            __riscv_vse32_v_i32m1_m(maccept, (int32_t *)&depth[v], vdepth, vl);

            vint32m1_t vbn = __riscv_vmin_vx_i32m1(vcap, bn_u, vl);
            __riscv_vse32_v_i32m1_m(maccept, (int32_t *)&bottleneck[v], vbn, vl);

            size_t cnt = __riscv_vcpop_m_b32(maccept, vl);
            if (cnt != 0) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)v, vl);
                vuint32m1_t vq = __riscv_vcompress_vm_u32m1(vidx, maccept, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(queue + tail), vq, cnt);
                tail += (int)cnt;
            }

            v += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)&visited[j], vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vvis, vl);
        j += (int)vl;
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int total_visited = __riscv_vmv_x_s_i32m1_i32(vred);
    return total_visited - 1;
}
