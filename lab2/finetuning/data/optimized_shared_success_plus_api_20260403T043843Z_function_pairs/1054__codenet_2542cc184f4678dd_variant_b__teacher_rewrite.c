/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1054
 * Dataset record id: teacher::codenet_2542cc184f4678dd_variant_b::grounded_direct_v1
 * sample_id: codenet_2542cc184f4678dd_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_shortest_paths_dense(int n, const int graph[n][n], int source, int dist[n], int parent[n]) {
    const int INF = 0x3f3f3f3f;
    int visited[n];

    if (n <= 0 || source < 0 || source >= n) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = INF;
        parent[i] = -1;
        visited[i] = 0;
    }
    dist[source] = 0;

    for (int step = 0; step < n; ++step) {
        int u = -1;
        int best = INF;

        for (int i = 0; i < n; ++i) {
            if (!visited[i] && dist[i] < best) {
                best = dist[i];
                u = i;
            }
        }

        if (u < 0) {
            break;
        }

        visited[u] = 1;

        for (int v = 0; v < n; ++v) {
            int w = graph[u][v];
            if (visited[v] || w < 0) {
                continue;
            }
            if (dist[u] == INF || w > INF - dist[u]) {
                continue;
            }

            int candidate = dist[u] + w;
            if (candidate < dist[v]) {
                dist[v] = candidate;
                parent[v] = u;
            }
        }
    }

    int reachable = 0;
    for (int i = 0; i < n; ++i) {
        if (dist[i] != INF) {
            ++reachable;
        }
    }
    return reachable;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_shortest_paths_dense(int n, const int graph[n][n], int source, int dist[n], int parent[n])
{
    const int INF = 0x3f3f3f3f;
    int visited[n];

    if (n <= 0 || source < 0 || source >= n) {
        return -1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dist + i), vinf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(parent + i), vneg1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(visited + i), vzero, vl);
        i += (int)vl;
    }
    dist[source] = 0;

    size_t vl_n = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid_n = __riscv_vid_v_u32m1(vl_n);
    vint32m1_t vmax_n = __riscv_vmv_v_x_i32m1((int)INT32_MAX, vl_n);

    for (int step = 0; step < n; ++step) {
        vint32m1_t vmin_acc = vmax_n;

        for (int i = 0; i < n; i += (int)vl_n) {
            int remaining = n - i;
            vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid_n, (uint32_t)remaining, vl_n);
            vint32m1_t vdist = __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(dist + i), vl_n);
            vint32m1_t vvis =
                __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(visited + i), vl_n);

            vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl_n);
            vbool32_t m_fin = __riscv_vmsne_vx_i32m1_b32(vdist, INF, vl_n);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_unvis, m_fin, vl_n);
            m_ok = __riscv_vmand_mm_b32(m_ok, m_in, vl_n);

            vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vmax_n, vdist, m_ok, vl_n);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vcand, vl_n);
        }

        vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vmax_n, vl_n);
        int best_val = __riscv_vmv_x_s_i32m1_i32(red);

        int u = -1;
        for (int i = 0; i < n; i += (int)vl_n) {
            int remaining = n - i;
            vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid_n, (uint32_t)remaining, vl_n);
            vint32m1_t vdist = __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(dist + i), vl_n);
            vint32m1_t vvis =
                __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(visited + i), vl_n);

            vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl_n);
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vdist, best_val, vl_n);
            vbool32_t m_match = __riscv_vmand_mm_b32(m_unvis, m_eq, vl_n);
            m_match = __riscv_vmand_mm_b32(m_match, m_in, vl_n);

            size_t nbytes = (vl_n + 7u) >> 3;
            uint8_t mbuf[nbytes];
            __riscv_vsm_v_b32(mbuf, m_match, vl_n);

            size_t lane = (size_t)-1;
            for (size_t bi = 0; bi < nbytes; ++bi) {
                uint8_t byte = mbuf[bi];
                if (byte) {
                    lane = (bi * 8u) + (size_t)__builtin_ctz((unsigned)byte);
                    break;
                }
            }
            if (lane != (size_t)-1 && lane < (size_t)remaining) {
                u = i + (int)lane;
                break;
            }
        }

        if (u < 0) {
            break;
        }

        visited[u] = 1;
        int du = dist[u];
        int lim = INF - du;

        for (int v = 0; v < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
            vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(&graph[u][v]), vl);
            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(visited + v), vl);
            vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + v), vl);

            vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
            vbool32_t m_w_nn = __riscv_vmsge_vx_i32m1_b32(vw, 0, vl);
            vbool32_t m_w_ok = __riscv_vmsle_vx_i32m1_b32(vw, lim, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_unvis, m_w_nn, vl);
            m_ok = __riscv_vmand_mm_b32(m_ok, m_w_ok, vl);

            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, du, vl);
            vbool32_t m_better = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_ok, m_better, vl);

            vint32m1_t vdist_new = __riscv_vmerge_vvm_i32m1(vdist, vcand, m_upd, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dist + v), vdist_new, vl);

            vint32m1_t vpar = __riscv_vle32_v_i32m1((const int32_t *)(parent + v), vl);
            vint32m1_t vu = __riscv_vmv_v_x_i32m1(u, vl);
            vint32m1_t vpar_new = __riscv_vmerge_vvm_i32m1(vpar, vu, m_upd, vl);
            __riscv_vse32_v_i32m1((int32_t *)(parent + v), vpar_new, vl);

            v += (int)vl;
        }
    }

    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vl_n);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl_n);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl_n);
    for (int i = 0; i < n; i += (int)vl_n) {
        int remaining = n - i;
        vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid_n, (uint32_t)remaining, vl_n);
        vint32m1_t vdist = __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(dist + i), vl_n);
        vbool32_t m_fin = __riscv_vmsne_vx_i32m1_b32(vdist, INF, vl_n);
        vbool32_t m_cnt = __riscv_vmand_mm_b32(m_in, m_fin, vl_n);
        vuint32m1_t vadd = __riscv_vmerge_vvm_u32m1(vzero, vone, m_cnt, vl_n);
        vcnt = __riscv_vadd_vv_u32m1(vcnt, vadd, vl_n);
    }
    vuint32m1_t red_cnt = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vl_n);
    return (int)__riscv_vmv_x_s_u32m1_u32(red_cnt);
}
