/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6432
 * Dataset record id: teacher::codenet_8772b5dcd49553f7_variant_a::minimal_main_loop_v1
 * sample_id: codenet_8772b5dcd49553f7_variant_a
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
int relax_shortest_paths_strided(const int *edge_table, int edge_count, int edge_stride, int node_count, int source, int *dist)
{
    const int INF = 1000000000;
    int i = 0;
    while (i < node_count) {
        dist[i] = INF;
        i++;
    }

    if (source < 0 || source >= node_count || edge_stride < 3) {
        return -1;
    }

    dist[source] = 0;

    int pass = 0;
    int updates = 0;
    while (pass < node_count - 1) {
        int changed = 0;
        int e = 0;

        while (e < edge_count) {
            const int *edge = edge_table + e * edge_stride;
            int u = edge[0];
            int v = edge[1];
            int w = edge[2];

            if ((unsigned)u < (unsigned)node_count && (unsigned)v < (unsigned)node_count) {
                int du = dist[u];
                if (du != INF) {
                    long long cand = (long long)du + (long long)w;
                    if (cand > -2147483648LL && cand < 2147483647LL && cand < (long long)dist[v]) {
                        dist[v] = (int)cand;
                        changed = 1;
                        updates++;
                    }
                }
            }

            e++;
        }

        if (!changed) {
            break;
        }
        pass++;
    }

    i = 0;
    int checksum = 0;
    while (i < node_count) {
        if (dist[i] != INF) {
            checksum += dist[i] & 255;
        }
        i++;
    }

    return updates + checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_shortest_paths_strided(const int *edge_table, int edge_count, int edge_stride, int node_count, int source, int *dist)
{
    const int INF = 1000000000;

    for (int i = 0; i < node_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(node_count - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dist + i), vinf, vl);
        i += (int)vl;
    }

    if (source < 0 || source >= node_count || edge_stride < 3) {
        return -1;
    }

    dist[source] = 0;

    int updates = 0;

    for (int pass = 0; pass < node_count - 1; ++pass) {
        int changed = 0;
        for (int e = 0; e < edge_count; ++e) {
            const int *edge = edge_table + (ptrdiff_t)e * (ptrdiff_t)edge_stride;
            const int u = edge[0];
            const int v = edge[1];
            const int w = edge[2];

            if ((unsigned)u < (unsigned)node_count && (unsigned)v < (unsigned)node_count) {
                const int du = dist[u];
                if (du != INF) {
                    const long long cand = (long long)du + (long long)w;
                    if (cand > -2147483648LL && cand < 2147483647LL &&
                        cand < (long long)dist[v]) {
                        dist[v] = (int)cand;
                        changed = 1;
                        updates++;
                    }
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    int checksum = 0;
    if (node_count > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)node_count);
        vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);

        int i = 0;
        while (i + (int)vlmax <= node_count) {
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(dist + i), vlmax);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vd, INF, vlmax);

            vuint32m1_t vdu = __riscv_vreinterpret_v_i32m1_u32m1(vd);
            vuint32m1_t vlow = __riscv_vand_vx_u32m1(vdu, 255u, vlmax);
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
            vuint32m1_t vsel = __riscv_vmerge_vvm_u32m1(vzero, vlow, m, vlmax);

            vuint64m2_t vw = __riscv_vwaddu_vx_u64m2(vsel, 0u, vlmax);
            vacc = __riscv_vadd_vv_u64m2(vacc, vw, vlmax);
            i += (int)vlmax;
        }

        for (; i < node_count; ++i) {
            int value = dist[i];
            if (value != INF) {
                checksum += value & 255;
            }
        }

        vuint64m1_t vzero1 = __riscv_vmv_v_x_u64m1(0ULL, 1);
        vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero1, vlmax);
        checksum += (int)__riscv_vmv_x_s_u64m1_u64(vred);
    }

    return updates + checksum;
}
