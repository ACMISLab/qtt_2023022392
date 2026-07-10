/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7324
 * Dataset record id: teacher::codenet_f79443cae50d0a12_simple_seed::grounded_direct_v1
 * sample_id: codenet_f79443cae50d0a12_simple_seed
 * split: test
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void dijkstra_simple(int V, int s, const int *cost, int *d, int *vis) {
    const int INF = 1000000000;
    for (int i = 0; i <= V; i++) {
        d[i] = INF;
        vis[i] = 0;
    }
    d[s] = 0;
    int v = s;
    while (v >= 0) {
        if (d[v] >= INF) {
            break;
        }
        vis[v] = 1;
        int next = -1;
        for (int u = 0; u <= V; u++) {
            int nd = d[v] + cost[v * (V + 1) + u];
            if (nd < d[u]) {
                d[u] = nd;
            }
            if (!vis[u] && (next < 0 || d[u] < d[next])) {
                next = u;
            }
        }
        v = next;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_simple(int V, int s, const int *cost, int *d, int *vis)
{
    const int INF = 1000000000;
    const int n = V + 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), vinf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(vis + i), vzero, vl);
        i += (int)vl;
    }

    d[s] = 0;
    int v = s;

    while (v >= 0) {
        int dv = d[v];
        if (dv >= INF) {
            break;
        }

        vis[v] = 1;

        const int *cost_row = cost + v * n;

        for (int u = 0; u < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - u));
            vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost_row + u), vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + u), vl);
            vint32m1_t vnd = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv, vl);
            vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vnd, vd, vl);
            vint32m1_t vnewd = __riscv_vmerge_vvm_i32m1(vd, vnd, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(d + u), vnewd, vl);
            u += (int)vl;
        }

        int next = -1;
        for (int u = 0; u < n; ++u) {
            if (!vis[u] && (next < 0 || d[u] < d[next])) {
                next = u;
            }
        }

        v = next;
    }
}
