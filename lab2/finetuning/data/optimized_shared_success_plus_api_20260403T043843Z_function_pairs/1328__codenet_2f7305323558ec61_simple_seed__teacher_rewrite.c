/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1328
 * Dataset record id: teacher::codenet_2f7305323558ec61_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f7305323558ec61_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void dijkstra_relax_simple(int V, const int *cost, int *d, int *used) {
    for (int i = 0; i < V; i++) {
        int v = -1;
        for (int j = 0; j < V; j++) {
            if (!used[j] && (v == -1 || d[j] < d[v])) {
                v = j;
            }
        }
        if (v == -1) break;
        used[v] = 1;

        for (int u = 0; u < V; u++) {
            int alt = d[v] + cost[v * V + u];
            if (alt < d[u]) {
                d[u] = alt;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_relax_simple(int V, const int *cost, int *d, int *used)
{
    for (int i = 0; i < V; i++) {
        int v = -1;
        for (int j = 0; j < V; j++) {
            if (!used[j] && (v == -1 || d[j] < d[v])) {
                v = j;
            }
        }
        if (v == -1) break;
        used[v] = 1;

        const int dv = d[v];
        const int *cost_row = cost + v * V;

        for (int u = 0; u < V; ) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(V - u));
            vint32m2_t vcost = __riscv_vle32_v_i32m2(cost_row + u, vl);
            vint32m2_t vdu = __riscv_vle32_v_i32m2(d + u, vl);
            vint32m2_t valt = __riscv_vadd_vx_i32m2(vcost, (int32_t)dv, vl);
            vint32m2_t vnewd = __riscv_vmin_vv_i32m2(vdu, valt, vl);
            __riscv_vse32_v_i32m2(d + u, vnewd, vl);
            u += (int)vl;
        }
    }
}
